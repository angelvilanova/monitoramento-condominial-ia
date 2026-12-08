"""
Deteccao em varias cameras ao vivo - prototipo v4.

Cameras:    copie cameras.example.json para cameras.json e edite
Rodar:      py teste_multicamera_v4.py
Calibrar:   py calibrar.py            (uma vez por camera, para medir velocidade)
Sair:       tecla q na janela do mosaico

Novidade da v4: velocidade por homografia.
- Cada camera calibrada tem um retangulo do chao com medidas reais (arquivo calibracao.json).
- A posicao de cada veiculo e convertida de pixels para metros, e a velocidade e a distancia
  percorrida no ultimo segundo, com mediana de varias leituras. Vale para qualquer direcao.
- Camera sem calibracao nao mede velocidade (o chute de 15 m da versao anterior saiu).

Gera a pasta "eventos_v4": uma subpasta por camera (fotos .jpg e clipes .mp4) e um eventos.csv.
"""
import csv
import json
import math
import re
import threading
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------------- CONFIGURACAO ----------------
# As cameras ficam em cameras.json (fora do Git). Copie cameras.example.json e edite.
# "url": stream direto (HLS ou RTSP).  "embed": pagina do player, de onde o script extrai o stream.
# zona: poligono em fracoes (x, y) da imagem, ou null.  ativa: false desliga a camera.
ARQ_CAMERAS = Path("cameras.json")
PADRAO = {"zona": None, "ativa": True}
MODELO = "yolo11n.pt"

# Velocidade
LIMITE_KMH = 30.0
VEL_JANELA_S = 1.0         # a velocidade e medida sobre o deslocamento deste intervalo
VEL_BASE_MIN_S = 0.4       # intervalo minimo aceito enquanto nao ha VEL_JANELA_S de historico
VEL_LEITURAS = 3           # leituras minimas antes de mostrar/registrar (usa a mediana)
VEL_MARGEM = 1.0           # mede ate esta fracao alem do retangulo calibrado (1.0 = 100% para cada lado)
VEL_MAX_M_POR_PX = 0.25    # nao mede onde 1 pixel vale mais que isto em metros (longe demais da camera)
ARQ_CALIBRACAO = Path("calibracao.json")

# Clipes
CLIPE_ANTES_S = 10.0
CLIPE_DEPOIS_S = 8.0
CLIPE_MAX_S = 90.0
CLIPE_TAMANHO = (960, 540)

# Cachorro parado
CAO_PARADO_S = 8.0
CAO_SUMIU_S = 2.0
CAO_REPETIR_S = 300.0

# Mosaico
COLUNAS = 3
TILE = (480, 270)
# ----------------------------------------------

CLASSES = {0: "pessoa", 2: "carro", 3: "moto", 5: "onibus", 7: "caminhao", 16: "cachorro"}
VEICULOS = {2, 3, 5, 7}
PASTA = Path("eventos_v4")
CSV = PASTA / "eventos.csv"
trava_csv = threading.Lock()
quadros = {}
parar = threading.Event()
NAVEGADOR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}


# -------------------------------------------------------------- velocidade
def carregar_calibracao():
    if ARQ_CALIBRACAO.exists():
        return json.loads(ARQ_CALIBRACAO.read_text(encoding="utf-8"))
    return {}


class MedidorVelocidade:
    """Converte pixels em metros pelo retangulo calibrado e mede a velocidade de cada veiculo.

    calib = {"pontos": [[x, y] x4 em fracoes da imagem], "largura_m": L, "comprimento_m": C}
    Os pontos seguem o contorno do retangulo: 1->2 e a largura, 2->3 e o comprimento.
    """

    def __init__(self, calib, w, h, janela_s=VEL_JANELA_S, leituras=VEL_LEITURAS, margem=VEL_MARGEM):
        px = np.float32([[x * w, y * h] for x, y in calib["pontos"]])
        self.L, self.C = float(calib["largura_m"]), float(calib["comprimento_m"])
        metros = np.float32([[0, 0], [self.L, 0], [self.L, self.C], [0, self.C]])
        self.H = cv2.getPerspectiveTransform(px, metros)
        self.contorno = px.astype(np.int32)
        self.janela_s, self.leituras, self.margem = janela_s, leituras, margem
        self.hist = defaultdict(deque)                 # id -> (t, X, Y) em metros
        self.vels = defaultdict(lambda: deque(maxlen=9))

    def metros(self, x, y):
        p = cv2.perspectiveTransform(np.float32([[[x, y]]]), self.H)[0, 0]
        return float(p[0]), float(p[1])

    def dentro(self, X, Y):
        m = self.margem
        return (math.isfinite(X) and math.isfinite(Y)
                and -m * self.L <= X <= (1 + m) * self.L and -m * self.C <= Y <= (1 + m) * self.C)

    def atualizar(self, tid, t, x, y):
        """Recebe o ponto de contato com o chao (pixels) e devolve km/h (mediana) ou None."""
        X, Y = self.metros(x, y)
        X2, Y2 = self.metros(x, y + 1)                 # quanto vale 1 pixel neste ponto da imagem
        longe = not (math.hypot(X2 - X, Y2 - Y) <= VEL_MAX_M_POR_PX)
        if longe or not self.dentro(X, Y):
            # Saiu da area. Se passou rapido demais para juntar as leituras normais,
            # devolve a media do trecho inteiro (e justamente o caso de quem corre).
            h = self.hist.pop(tid, None)
            tinha = len(self.vels.pop(tid, ()))
            if h and tinha < self.leituras and len(h) >= 3 and h[-1][0] - h[0][0] >= 0.3:
                return math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2]) / (h[-1][0] - h[0][0]) * 3.6
            return None
        h = self.hist[tid]
        h.append((t, X, Y))
        while t - h[0][0] > 3.0:
            h.popleft()
        ref = None                                     # amostra mais recente com pelo menos janela_s de idade
        for s in h:
            if t - s[0] >= self.janela_s:
                ref = s
            else:
                break
        if ref is None and t - h[0][0] >= VEL_BASE_MIN_S:
            ref = h[0]                                 # ainda nao ha 1 s de historico: usa o que tem
        if ref is None:
            return None
        v = math.hypot(X - ref[1], Y - ref[2]) / (t - ref[0]) * 3.6
        vs = self.vels[tid]
        vs.append(v)
        if len(vs) < self.leituras:
            return None
        return float(np.median(vs))

    def podar(self, t):
        for tid in [k for k, h in self.hist.items() if not h or t - h[-1][0] > 5.0]:
            self.hist.pop(tid, None)
            self.vels.pop(tid, None)

    def limpar(self):
        self.hist.clear()
        self.vels.clear()


# ------------------------------------------------------------------ clipes
class GravadorClipes:
    """Guarda os ultimos segundos de video e grava um .mp4 quando ha evento."""

    def __init__(self, camera, pasta, antes_s=CLIPE_ANTES_S, depois_s=CLIPE_DEPOIS_S, max_s=CLIPE_MAX_S):
        self.camera = camera
        self.pasta = Path(pasta)
        self.antes_s, self.depois_s, self.max_s = antes_s, depois_s, max_s
        self.buffer = deque()
        self.ativa = None
        self.escritas = []

    def evento(self, t, tipo):
        if self.ativa is None:
            nome = f"{datetime.now():%Y%m%d_%H%M%S}_{tipo}.mp4"
            self.ativa = {"nome": nome, "quadros": list(self.buffer), "inicio": t, "fim": t + self.depois_s}
        else:
            self.ativa["fim"] = max(self.ativa["fim"], t + self.depois_s)
        return self.ativa["nome"]

    def manter(self, t):
        if self.ativa is not None:
            self.ativa["fim"] = max(self.ativa["fim"], t + self.depois_s)

    def quadro(self, t, img):
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        self.buffer.append((t, jpg))
        while self.buffer and t - self.buffer[0][0] > self.antes_s:
            self.buffer.popleft()
        if self.ativa is not None:
            self.ativa["quadros"].append((t, jpg))
            if t >= self.ativa["fim"] or t - self.ativa["inicio"] >= self.max_s:
                self.fechar()

    def fechar(self):
        g, self.ativa = self.ativa, None
        if g is None or len(g["quadros"]) < 2:
            return
        th = threading.Thread(target=self._escrever, args=(g,))
        th.start()
        self.escritas.append(th)

    def _escrever(self, g):
        qs = g["quadros"]
        duracao = max(qs[-1][0] - qs[0][0], 0.1)
        fps = min(max((len(qs) - 1) / duracao, 1.0), 30.0)
        primeiro = cv2.imdecode(qs[0][1], cv2.IMREAD_COLOR)
        h, w = primeiro.shape[:2]
        self.pasta.mkdir(parents=True, exist_ok=True)
        caminho = self.pasta / g["nome"]
        vw = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _, jpg in qs:
            vw.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
        vw.release()
        print(f"[CLIPE] {self.camera}: {g['nome']} ({len(qs)} quadros, {duracao:.0f} s)")


# --------------------------------------------------------- cachorro parado
class MonitorCachorro:
    """Detecta cachorro parado no mesmo ponto, sem depender do numero do rastreador."""

    def __init__(self, parado_s=CAO_PARADO_S, sumiu_s=CAO_SUMIU_S, repetir_s=CAO_REPETIR_S):
        self.parado_s, self.sumiu_s, self.repetir_s = parado_s, sumiu_s, repetir_s
        self.candidatos = []
        self.avisos = []

    def atualizar(self, t, caes, pessoas):
        for x, y, tam in caes:
            for c in self.candidatos:
                if math.hypot(x - c["x"], y - c["y"]) <= c["raio"]:
                    c["ultimo"] = t
                    break
            else:
                self.candidatos.append({"x": x, "y": y, "raio": max(0.6 * tam, 20.0),
                                        "inicio": t, "ultimo": t, "avisado": False})
        self.candidatos = [c for c in self.candidatos if t - c["ultimo"] <= self.sumiu_s]
        self.avisos = [a for a in self.avisos if t - a[3] <= self.repetir_s]

        novos = []
        for c in self.candidatos:
            if c["avisado"] or c["ultimo"] - c["inicio"] < self.parado_s:
                continue
            c["avisado"] = True
            if any(math.hypot(c["x"] - a[0], c["y"] - a[1]) <= a[2] for a in self.avisos):
                continue
            self.avisos.append((c["x"], c["y"], c["raio"], t))
            perto = any(math.hypot(px - c["x"], py - c["y"]) <= 10 * c["raio"] for px, py in pessoas)
            novos.append((c["x"], c["y"], c["raio"], perto))
        ainda_parado = any(c["avisado"] for c in self.candidatos)
        return novos, ainda_parado


# ------------------------------------------------------------- utilidades
def registrar(camera, tipo, detalhe, quadro, clipe):
    agora = datetime.now()
    pasta = PASTA / camera
    pasta.mkdir(parents=True, exist_ok=True)
    foto = f"{agora:%Y%m%d_%H%M%S}_{tipo}.jpg"
    cv2.imwrite(str(pasta / foto), quadro)
    with trava_csv:
        novo = not CSV.exists()
        with open(CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            if novo:
                w.writerow(["data_hora", "camera", "tipo", "detalhe", "foto", "clipe"])
            w.writerow([f"{agora:%Y-%m-%d %H:%M:%S}", camera, tipo, detalhe,
                        f"{camera}/{foto}", f"{camera}/{clipe}"])
    print(f"[EVENTO] {camera} | {tipo}: {detalhe}")


def carimbar(img, camera, aviso=""):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, f"{camera}   {datetime.now():%d/%m/%Y %H:%M:%S}   {aviso}", (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def endereco(cam):
    if "url" in cam:
        return cam["url"]
    req = urllib.request.Request(cam["embed"], headers=NAVEGADOR)
    html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
    m = re.search(r"https?:[^\"'\s<>\\]*m3u8[^\"'\s<>\\]*", html)
    if not m:
        raise RuntimeError("stream nao encontrado na pagina do player")
    return m.group(0).replace("&amp;", "&")


class Leitor(threading.Thread):
    """Le o stream sem parar e guarda so o quadro mais recente."""

    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam = cam
        self.trava = threading.Lock()
        self.quadro = None
        self.indice = 0
        self.geracao = 0
        self.fps = 30.0

    def conectar(self):
        while not parar.is_set():
            try:
                cap = cv2.VideoCapture(endereco(self.cam))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    self.fps = fps if fps and 1 <= fps <= 120 else 30.0
                    self.geracao += 1
                    print(f"{self.cam['nome']}: conectado ({self.fps:.0f} quadros/s)")
                    return cap
                cap.release()
            except Exception as e:
                print(f"{self.cam['nome']}: erro ao conectar ({e})")
            print(f"{self.cam['nome']}: nova tentativa em 10 s...")
            parar.wait(10)
        return None

    def run(self):
        cap = self.conectar()
        while cap is not None and not parar.is_set():
            ok, quadro = cap.read()
            if not ok:
                print(f"{self.cam['nome']}: stream caiu, reconectando...")
                cap.release()
                parar.wait(2)
                cap = self.conectar()
                continue
            with self.trava:
                self.quadro = quadro
                self.indice += 1
        if cap is not None:
            cap.release()

    def mais_recente(self):
        with self.trava:
            return self.quadro, self.indice, self.geracao, self.fps


# ----------------------------------------------------------- processamento
def processar(cam, calib):
    from ultralytics import YOLO

    nome = cam["nome"]
    leitor = Leitor(cam)
    leitor.start()
    modelo = YOLO(MODELO)
    gravador = GravadorClipes(nome, PASTA / nome)
    caes_parados = MonitorCachorro()
    medidor = None                     # criado no primeiro quadro (precisa do tamanho da imagem)
    aviso = "" if calib else "[velocidade sem calibracao]"
    ultimo = -1
    geracao_atual = 0
    ja_avisado = set()

    while not parar.is_set():
        quadro, n, geracao, fps = leitor.mais_recente()
        if quadro is None or n == ultimo:
            time.sleep(0.01)
            continue
        ultimo = n
        h, w = quadro.shape[:2]
        if calib and medidor is None:
            medidor = MedidorVelocidade(calib, w, h)
        if geracao != geracao_atual:   # reconectou: o relogio do video recomeca
            geracao_atual = geracao
            if medidor:
                medidor.limpar()

        agora = time.time()            # relogio real: clipes e cachorro parado
        t_video = n / fps              # relogio do video: velocidade
        zona_px = None
        if cam["zona"]:
            zona_px = np.array([(int(x * w), int(y * h)) for x, y in cam["zona"]], np.int32)

        r = modelo.track(quadro, persist=True, classes=list(CLASSES), conf=0.35,
                         tracker="bytetrack.yaml", verbose=False)[0]

        if medidor:
            cv2.polylines(quadro, [medidor.contorno], True, (255, 255, 0), 2)
            medidor.podar(t_video)
        if zona_px is not None:
            cv2.polylines(quadro, [zona_px], True, (0, 0, 255), 2)

        eventos = []
        caes, pessoas = [], []

        if r.boxes.id is not None:
            for caixa, tid, cls in zip(r.boxes.xyxy.cpu().numpy(),
                                       r.boxes.id.int().cpu().tolist(),
                                       r.boxes.cls.int().cpu().tolist()):
                x1, y1, x2, y2 = map(int, caixa)
                px, py = (x1 + x2) // 2, y2          # ponto de contato com o chao
                rotulo = f"{CLASSES[cls]} #{tid}"
                cor = (0, 255, 0)

                if cls == 0:
                    pessoas.append((px, py))
                elif cls == 16:
                    caes.append((px, py, max(x2 - x1, y2 - y1)))

                if medidor and cls in VEICULOS:
                    kmh = medidor.atualizar(tid, t_video, px, py)
                    if kmh is not None and kmh >= 3:
                        rotulo += f" {kmh:.0f} km/h"
                        if kmh > LIMITE_KMH and ("vel", tid) not in ja_avisado:
                            ja_avisado.add(("vel", tid))
                            cor = (0, 0, 255)
                            eventos.append(("velocidade",
                                            f"{CLASSES[cls]} a {kmh:.0f} km/h (limite {LIMITE_KMH:.0f})"))

                if zona_px is not None and cls == 0 and ("zona", tid) not in ja_avisado:
                    if cv2.pointPolygonTest(zona_px, (float(px), float(py)), False) >= 0:
                        ja_avisado.add(("zona", tid))
                        cor = (0, 0, 255)
                        eventos.append(("zona_restrita", f"pessoa #{tid} na zona"))

                cv2.rectangle(quadro, (x1, y1), (x2, y2), cor, 3 if cor == (0, 0, 255) else 2)
                cv2.putText(quadro, rotulo, (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

        novos, ainda_parado = caes_parados.atualizar(agora, caes, pessoas)
        for x, y, raio, perto in novos:
            cv2.circle(quadro, (int(x), int(y)), int(raio), (0, 0, 255), 3)
            quem = "com pessoa por perto" if perto else "sem pessoa por perto"
            eventos.append(("cachorro_parado", f"parado ha {CAO_PARADO_S:.0f} s, {quem}"))
        if ainda_parado:
            gravador.manter(agora)

        for tipo, detalhe in eventos:
            clipe = gravador.evento(agora, tipo)
            registrar(nome, tipo, detalhe, quadro, clipe)

        reduzido = carimbar(cv2.resize(quadro, CLIPE_TAMANHO), nome, aviso)
        gravador.quadro(agora, reduzido)
        quadros[nome] = cv2.resize(reduzido, TILE)

    gravador.fechar()


def carregar_cameras():
    if not ARQ_CAMERAS.exists():
        raise SystemExit(f"Arquivo {ARQ_CAMERAS} nao encontrado. "
                         "Copie cameras.example.json para cameras.json e edite com as suas cameras.")
    return json.loads(ARQ_CAMERAS.read_text(encoding="utf-8"))


def cameras_ativas():
    ativas = [{**PADRAO, **c} for c in carregar_cameras()]
    return [c for c in ativas if c["ativa"]]


def main():
    PASTA.mkdir(exist_ok=True)
    ativas = cameras_ativas()
    calibracao = carregar_calibracao()
    for c in ativas:
        estado = "velocidade calibrada" if c["nome"] in calibracao else "sem calibracao de velocidade"
        print(f"{c['nome']}: {estado}")
    trabalhos = [threading.Thread(target=processar, args=(cam, calibracao.get(cam["nome"])), daemon=True)
                 for cam in ativas]
    for th in trabalhos:
        th.start()

    vazio = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    while True:
        telas = [quadros.get(c["nome"], vazio) for c in ativas]
        while len(telas) % COLUNAS:
            telas.append(vazio)
        linhas = [np.hstack(telas[i:i + COLUNAS]) for i in range(0, len(telas), COLUNAS)]
        cv2.imshow("cameras", np.vstack(linhas))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    parar.set()
    for th in trabalhos:
        th.join(timeout=5)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
