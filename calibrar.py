"""
Calibracao de velocidade por camera (homografia).

Rodar:  py calibrar.py            -> mostra a lista de cameras para escolher
        py calibrar.py 3          -> calibra direto a camera numero 3

Como funciona:
1. Abre uma imagem da camera.
2. Voce clica os 4 cantos de um RETANGULO NO CHAO cujas medidas reais voce conhece ou estima
   (faixa de pedestre, vaga de estacionamento, trecho de pista). Clique seguindo o contorno:
   do ponto 1 para o 2 e a LARGURA; do 2 para o 3 e o COMPRIMENTO.
3. Digita a largura e o comprimento em metros.
4. Confere a grade de 1 em 1 metro desenhada sobre a imagem e salva.

Quanto maior o retangulo e mais perto da area onde os carros passam, melhor a medida.
Referencias: vaga de carro ~2,5 x 5 m; faixa de rolamento ~3 a 3,5 m de largura.

Teclas na janela de clique:  ENTER confirma | R recomeca | N pega outra imagem | Q sai
Teclas na janela da grade:   S salva | R refaz | Q sai sem salvar
"""
import json
import sys

import cv2
import numpy as np

import teste_multicamera_v4 as m

JANELA = "calibrar"
MAX_TELA = (1280, 720)


def escolher_camera():
    cams = m.cameras_ativas()
    feitas = m.carregar_calibracao()
    if len(sys.argv) > 1:
        i = int(sys.argv[1])
    else:
        print("\nCameras:")
        for k, c in enumerate(cams, 1):
            marca = "(ja calibrada)" if c["nome"] in feitas else ""
            print(f"  {k}. {c['nome']} {marca}")
        i = int(input("\nNumero da camera: "))
    return cams[i - 1]


def pegar_imagem(cap, descartar=15):
    """Le alguns quadros e devolve o ultimo (o inicio do stream costuma vir quebrado)."""
    img = None
    for _ in range(descartar):
        ok, q = cap.read()
        if ok:
            img = q
    return img


def desenhar_pontos(img, pontos, escala):
    tela = cv2.resize(img, None, fx=escala, fy=escala)
    pts = [(int(x * escala), int(y * escala)) for x, y in pontos]
    for k, p in enumerate(pts):
        cv2.circle(tela, p, 6, (0, 0, 255), -1)
        cv2.putText(tela, str(k + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if k:
            cv2.line(tela, pts[k - 1], p, (0, 255, 255), 2)
    if len(pts) == 4:
        cv2.line(tela, pts[3], pts[0], (0, 255, 255), 2)
    msg = "Clique os 4 cantos do retangulo no chao (1-2 largura, 2-3 comprimento)" if len(pts) < 4 \
        else "ENTER confirma | R recomeca"
    cv2.rectangle(tela, (0, 0), (tela.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(tela, msg + "   | N outra imagem | Q sai", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tela


def desenhar_grade(img, calib):
    """Desenha a grade em metros do retangulo calibrado (mais a margem) sobre a imagem."""
    h, w = img.shape[:2]
    med = m.MedidorVelocidade(calib, w, h)
    inv = np.linalg.inv(med.H)
    L, C, mg = med.L, med.C, med.margem
    passo = 1.0 if max(L, C) <= 25 else 5.0
    saida = img.copy()

    sinal = (inv @ np.array([L / 2, C / 2, 1.0]))[2]    # lado "na frente da camera"

    def px(X, Y):
        p = inv @ np.array([X, Y, 1.0])
        if p[2] * sinal <= 1e-9:
            return None                                 # alem do horizonte
        x, y = p[0] / p[2], p[1] / p[2]
        if abs(x) > 20 * w or abs(y) > 20 * h:
            return None
        return int(x), int(y)

    def linha(a, b, cor, esp):
        # desenha em pedacos, para cortar so o trecho que passa do horizonte
        n = max(int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / passo), 1)
        pts = [px(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
        for p, q in zip(pts, pts[1:]):
            if p is not None and q is not None:
                cv2.line(saida, p, q, cor, esp, cv2.LINE_AA)

    x = -mg * L
    while x <= (1 + mg) * L + 1e-6:
        linha((x, -mg * C), (x, (1 + mg) * C), (255, 255, 0), 1)
        x += passo
    y = -mg * C
    while y <= (1 + mg) * C + 1e-6:
        linha((-mg * L, y), ((1 + mg) * L, y), (255, 255, 0), 1)
        y += passo
    cv2.polylines(saida, [med.contorno], True, (0, 0, 255), 2)
    return saida, passo


def clicar_pontos(cap, img):
    escala = min(MAX_TELA[0] / img.shape[1], MAX_TELA[1] / img.shape[0], 1.0)
    pontos = []

    def clique(evento, x, y, flags, _):
        if evento == cv2.EVENT_LBUTTONDOWN and len(pontos) < 4:
            pontos.append((x / escala, y / escala))

    cv2.namedWindow(JANELA)
    cv2.setMouseCallback(JANELA, clique)
    while True:
        cv2.imshow(JANELA, desenhar_pontos(img, pontos, escala))
        tecla = cv2.waitKey(30) & 0xFF
        if tecla in (13, 10) and len(pontos) == 4:
            break
        if tecla in (ord("r"), ord("R")):
            pontos.clear()
        if tecla in (ord("n"), ord("N")):
            nova = pegar_imagem(cap, 30)
            if nova is not None:
                img = nova
                pontos.clear()
        if tecla in (ord("q"), ord("Q")):
            cv2.destroyAllWindows()
            return None, img
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return pontos, img


def ler_metros(pergunta):
    while True:
        try:
            v = float(input(pergunta).replace(",", "."))
            if v > 0:
                return v
        except ValueError:
            pass
        print("  Digite um numero maior que zero, por exemplo 3,5")


def main():
    cam = escolher_camera()
    print(f"\nAbrindo {cam['nome']}...")
    cap = cv2.VideoCapture(m.endereco(cam))
    img = pegar_imagem(cap)
    if img is None:
        print("Nao consegui ler imagem dessa camera.")
        return

    while True:
        pontos, img = clicar_pontos(cap, img)
        if pontos is None:
            print("Saiu sem salvar.")
            break
        largura = ler_metros("Largura real, do ponto 1 ao 2 (metros): ")
        comprimento = ler_metros("Comprimento real, do ponto 2 ao 3 (metros): ")
        h, w = img.shape[:2]
        calib = {"pontos": [[round(x / w, 5), round(y / h, 5)] for x, y in pontos],
                 "largura_m": largura, "comprimento_m": comprimento}

        grade, passo = desenhar_grade(img, calib)
        escala = min(MAX_TELA[0] / w, MAX_TELA[1] / h, 1.0)
        tela = cv2.resize(grade, None, fx=escala, fy=escala)
        cv2.rectangle(tela, (0, 0), (tela.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(tela, f"Cada quadrado = {passo:.0f} m. Confere com a cena?   S salva | R refaz | Q sai",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(JANELA, tela)
        while True:
            tecla = cv2.waitKey(30) & 0xFF
            if tecla in (ord("s"), ord("S"), ord("r"), ord("R"), ord("q"), ord("Q")):
                break
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        if tecla in (ord("s"), ord("S")):
            tudo = m.carregar_calibracao()
            tudo[cam["nome"]] = calib
            m.ARQ_CALIBRACAO.write_text(json.dumps(tudo, indent=2), encoding="utf-8")
            print(f"Calibracao de {cam['nome']} salva em {m.ARQ_CALIBRACAO}.")
            break
        if tecla in (ord("q"), ord("Q")):
            print("Saiu sem salvar.")
            break
    cap.release()


if __name__ == "__main__":
    main()
