# Detección de humo de incendios forestales: YOLOv8 vs RT-DETR

Trabajo práctico de **Visión por Computadora II**, Carrera de Especialización en Inteligencia Artificial (CEIA), FIUBA, 2026. Grupo 2.

## Objetivo

Comparar dos detectores pre-entrenados en COCO, **YOLOv8** (CNN de una etapa) y **RT-DETR** (basado en transformers), para detectar humo de incendios forestales en imágenes de cámaras fijas, y medir cuánto cae su rendimiento cuando se los prueba, sin reentrenar, con imágenes de otra fuente.

## Datasets

| Dataset | Uso | Link |
|---|---|---|
| Wildfire Smoke (Roboflow), cámaras HPWREN, clase *smoke* | Entrenamiento, validación y test | https://universe.roboflow.com/brad-dwyer/wildfire-smoke |
| D-Fire (Brasil), *smoke* y *fire*, incluye imágenes sin ninguno | Prueba externa, sin reentrenar | https://github.com/gaiasd/DFireDataset (se descarga de la copia en Kaggle `sayedgamal99/smoke-fire-detection-yolo`) |

Los datasets no se suben al repo: los notebooks los descargan en cada sesión de Colab con las funciones de `src/datos.py`.

**División por cámara.** No se usa el split original de Roboflow: fotos del mismo incendio, tomadas por la misma cámara con minutos de diferencia, quedan repartidas entre train, valid y test, y eso infla las métricas (con ese split, YOLOv8s llega a un mAP50-95 de 0,560 en validación; con la división por cámara, 0,248; notebook 02a, sección 11). Las 737 imágenes se agrupan en 15 cámaras y se reparten cámaras enteras: train 517 imágenes (8 cámaras), valid 147 (4) y test 73 (3). Agrupando las cajas de humo de cada cámara se estiman unos 19 incendios distintos, unos 9 de ellos en train (notebook 02a, sección 13). La asignación está en `results/split_por_camara.csv` y la genera `notebooks/00_division_eventos.ipynb`. Para entrenar o evaluar se usa `division.preparar_wildfire_por_camara(cfg, DATA_DIR)`, que arma `datasets/wildfire_smoke_camara/data.yaml`.

## Estructura

```
├── config.yaml          # configuración común (hiperparámetros, umbral de cada modelo, rutas)
├── requirements.txt     # versiones usadas en Colab
├── notebooks/
│   ├── 00_division_eventos.ipynb    # división por cámara
│   ├── 01_datos_eda.ipynb           # análisis exploratorio
│   ├── 02a_experimentos_yolo.ipynb  # elección de la configuración de YOLOv8 y control de fuga de datos
│   ├── 02_train_yolov8.ipynb        # entrenamiento final de YOLOv8 y su umbral
│   ├── 03_train_rtdetr.ipynb        # entrenamiento de RT-DETR y su umbral
│   └── 04_evaluacion.ipynb          # comparación, prueba en D-Fire, demo y video
├── src/
│   ├── datos.py         # descarga y preparación de datasets y pesos
│   ├── division.py      # división del dataset por cámara (sin fuga entre splits)
│   ├── experimentos.py  # métricas, latencia y control de la curva de error (02a)
│   ├── evaluacion.py    # umbral fijo, barrido de umbrales y recall por tamaño (02, 04)
│   ├── utils.py         # carga de config y semilla
│   └── demo_video.py    # inferencia sobre video para la demo
├── imagenes_argentina/  # fotos de incendios en Argentina (04, sección 12)
├── results/             # tablas y figuras finales
│   ├── split_por_camara.csv   # split asignado a cada imagen
│   ├── division/              # figuras de la división
│   ├── yolov8_*, rtdetr_*     # resultados de cada entrenamiento
│   └── evaluacion_*           # tablas y figuras de la evaluación (04)
├── paper/               # informe en formato IEEE (fuentes LaTeX y PDF)
└── presentacion/        # diapositivas de la presentación final (PDF)
```

## Cómo correrlo

Cada notebook se abre directamente en Google Colab (con GPU T4):

| Notebook | |
|---|---|
| 00 · División por cámara | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/00_division_eventos.ipynb) |
| 01 · Datos y EDA | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/01_datos_eda.ipynb) |
| 02a · Experimentos YOLOv8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/02a_experimentos_yolo.ipynb) |
| 02 · Entrenamiento YOLOv8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/02_train_yolov8.ipynb) |
| 03 · Entrenamiento RT-DETR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/03_train_rtdetr.ipynb) |
| 04 · Evaluación | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elianpinzas/vision_por_computadora_2_tp_final/blob/main/notebooks/04_evaluacion.ipynb) |

**Orden:** 00 → 01 → 02a → 02 y 03 → 04. Cada notebook se corre con *Entorno de ejecución → Ejecutar todas*; al empezar clona el repo e instala `requirements.txt`.

* **Atajo:** para reproducir los resultados finales alcanza con el **04**. Descarga los datos, aplica la división de `results/split_por_camara.csv` y baja los pesos de la Release, sin volver a entrenar.
* El 00 es opcional (la división ya está en el CSV). El 02a también: documenta cómo se eligió la configuración de YOLOv8 (unas 1 h 30 min en una T4).
* Entrenamientos en una T4: 02, unos 10 minutos; 03, unos 36 minutos.
* Semilla 42 y `deterministic=True`: el entrenamiento final del 02 repitió exactamente la corrida equivalente del 02a.

**Secrets de Colab** (ícono de llave): `ROBOFLOW_API_KEY`, la de cada uno (se crea gratis en roboflow.com → Settings → API; el proyecto `brad-dwyer/wildfire-smoke` es público) y, para D-Fire, `KAGGLE_USERNAME` y `KAGGLE_KEY` (kaggle.com → Settings → API).

**Versiones:** `requirements.txt` fija las versiones usadas en Colab (Python 3.13, GPU Tesla T4). La evaluación final (04) se corrió con Ultralytics 8.4.230; los entrenamientos, con 8.4.220. `torch` y `torchvision` ya vienen instalados en Colab con soporte de GPU y no se reinstalan.

## Informe y presentación

- Informe (formato IEEE): [`paper/Trabajo_práctico_final_VpC_2.pdf`](paper/Trabajo_pr%C3%A1ctico_final_VpC_2.pdf)
- Presentación final: [`presentacion/Presentación final VpC2.pdf`](presentacion/Presentaci%C3%B3n%20final%20VpC2.pdf)

## Pesos entrenados

Los pesos (`yolov8_best.pt`, `rtdetr_best.pt`) y sus `results.csv` y `args.yaml` están en las [Releases](https://github.com/elianpinzas/vision_por_computadora_2_tp_final/releases) del repo. El notebook de evaluación y la demo los descargan solos.

## Integrantes

- Carmen María Rodríguez Pastrano
- Francisco Julio Facchini Strohmayer
- Elian Ricardo Pinzas
- Gonzalo Martín Rodríguez
