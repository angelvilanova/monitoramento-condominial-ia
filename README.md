# Monitoramento condominial com IA (protótipo)

Camada de visão computacional de código aberto que se conecta a câmeras de CFTV já instaladas e registra possíveis infrações às regras de um condomínio: excesso de velocidade nas vias internas, pessoa em área restrita e cachorro parado no mesmo ponto.

> **English summary.** Open-source computer-vision layer for existing CCTV cameras. It reads HLS/RTSP streams, tracks people, vehicles and dogs with YOLO11 + ByteTrack, measures vehicle speed through a ground-plane homography, and logs each event with a snapshot, a short video clip and a CSV row. Early prototype, tested only on public live cameras.

## Estado do projeto

Protótipo iniciado em dezembro de 2026, testado apenas com câmeras públicas ao vivo. Ainda não foi instalado em nenhum condomínio. Não há pacote publicado nem interface gráfica além do mosaico de vídeo.

## O que já funciona

| Recurso | Como funciona |
|---|---|
| Várias câmeras ao mesmo tempo | Uma thread por câmera, com reconexão automática quando o stream cai, e um mosaico na tela |
| Excesso de velocidade | A posição do veículo é convertida de pixels para metros por homografia; a velocidade é a mediana de várias leituras sobre 1 segundo de deslocamento |
| Zona restrita | Polígono por câmera; registra quando uma pessoa entra nele |
| Cachorro parado | Registra quando um cachorro fica 8 segundos no mesmo ponto e informa se havia pessoa por perto |
| Evidência | Foto `.jpg`, clipe `.mp4` (10 s antes e 8 s depois do evento) e uma linha em `eventos.csv` |

## O que ainda não existe

- Detecção de lixo jogado no chão
- Regras da área da piscina
- Confirmação de que o dono recolheu ou não as fezes do cachorro (hoje o sistema só marca o cachorro parado, para revisão humana)
- Painel web, alertas e integração com DVR/NVR de fabricantes

## Instalação

Requer Python 3.10 ou mais recente.

```
pip install -r requirements.txt
```

O modelo `yolo11n.pt` é baixado automaticamente pelo Ultralytics na primeira execução.

## Uso

1. Copie `cameras.example.json` para `cameras.json` e edite com os streams (HLS ou RTSP) das suas câmeras e, se quiser, a zona restrita de cada uma. Esse arquivo fica fora do Git.
2. Calibre a velocidade, uma vez por câmera:

   ```
   py calibrar.py
   ```

   Clique os 4 cantos de um retângulo no chão com medidas conhecidas (uma vaga de carro, por exemplo) e informe largura e comprimento em metros. O resultado fica em `calibracao.json`.
3. Rode a detecção:

   ```
   py teste_multicamera_v4.py
   ```

   A tecla `q` na janela do mosaico encerra. Os eventos ficam na pasta `eventos_v4`.

Câmera sem calibração continua detectando zona restrita e cachorro parado, mas não mede velocidade.

## Arquivos

| Arquivo | Função |
|---|---|
| `teste_multicamera_v4.py` | Leitura dos streams, detecção, rastreamento, regras e gravação dos eventos |
| `calibrar.py` | Calibração da homografia de cada câmera |
| `cameras.example.json` | Modelo do arquivo de câmeras |
| `requirements.txt` | Dependências |

## Limitações conhecidas

- A velocidade depende da qualidade da calibração e perde precisão longe do retângulo calibrado. Não é um equipamento metrológico e não serve como prova de infração de trânsito.
- O modelo usado é o YOLO11 genérico, sem treino específico para o cenário de condomínio.
- Todo evento precisa de revisão humana antes de qualquer advertência ou multa.

## Privacidade e LGPD

O sistema grava imagens de pessoas identificáveis. Quem o instala é o controlador dos dados e responde pela base legal, pela sinalização das áreas filmadas, pelo prazo de retenção e pelo controle de acesso às gravações. As pastas de eventos estão no `.gitignore` e nunca devem ser publicadas.

## Licença

Este projeto usa o [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), distribuído sob AGPL-3.0. Por isso o código deste repositório também é publicado sob AGPL-3.0 (ver `LICENSE`).

## Como contribuir

Relatos de erro e sugestões são bem-vindos nas issues. Para mudanças de código, abra um pull request descrevendo o que foi testado e em que tipo de câmera.
