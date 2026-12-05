# Detección generativa de degradación del terreno forestal con Sentinel-2

Proyecto del curso **Generative Deep Learning** (Universidad de Concepción) — Mario Salgado Orellana.

Modelos generativos (VAE, MemAE, VQ-VAE con prior transformer, difusión y un VAE condicional temporal) se entrenan
**solo con parches de bosque sano** vistos por Sentinel-2. Lo que el modelo no logra reconstruir se usa como **puntaje
de daño**. Se valida con los incendios de febrero de 2023 en el Biobío y, sin reentrenar, en una segunda zona de la
Araucanía. Con esas capas se arma un mapa de degradación al estilo del indicador ODS 15.3.1 y se estima el riesgo de
erosión.

**Tecnologías:** Python, PyTorch, Google Earth Engine, rasterio, scikit-learn, pandas y Matplotlib.

## Resultados

Detección del incendio de 2023 en parches que el modelo no vio al entrenar (AUROC en test; etiqueta dNBR y, entre
paréntesis, MODIS, que es independiente de Sentinel-2):

| Entrega | Modelo | Puntaje | AUROC en test |
|---|---|---|---:|
| Avance 1 | VAE, β = 0,5 (baseline) | error total | 0,806 |
| Avance 1 | VAE, β = 0,1 | error total | 0,834 |
| Avance 2 | VAE, β = 0,1 | error del canal NBR | 0,965 (0,948) |
| Avance 2 | **MemAE sin talas en el train (detector final)** | error del canal NBR | **0,994** (0,976) |
| Final | MemAE, en una **segunda zona sin reentrenar** | error del canal NBR | 0,997 (0,981) |
| — | −NDVI medio del parche, sin modelo | — | 0,986 (0,957) |

- **Avance 1:** un VAE convolucional entrenado solo con bosque sano detecta el quemado (AUROC 0,834); bajar β ayuda.
- **Avance 2:** se encontró por qué detectaba poco (también reconstruye lo quemado) y se probaron soluciones. El
  detector final queda parecido al índice en "¿hay daño?", pero **sin etiquetas separa incendio de tala** (0,987).
- **Final:** se evaluó la parte generativa (Fréchet por época, colapso de modo, prior transformer y difusión), se
  agregó la fecha previa con un VAE condicional sobre 9 fechas (2022–2026) y se pasó de daño a **degradación**: el
  18,5 % de la zona piloto está degradado entre 2022 y 2026, sobre todo en plantaciones (23,8 % contra 1,7 % del bosque
  nativo). Todo se probó en una segunda zona sin reentrenar.

![Mapa de degradación 2022–2026](entregas/final/figuras/70_DEG.jpg)

El detalle de cada entrega (experimentos, resultados, informe y presentación) está en [`entregas/`](entregas/).

## Estructura

```
├── pipeline_vae_pino.ipynb   código actual: GEE → parches → modelos → experimentos → mapas
├── scripts/                  descarga de datos nuevos (GEE) y ejecución de una sección sin Jupyter
├── data/                     GeoTIFF de entrada (no se suben; ver data/README.md)
├── runs/                     salidas al correr el notebook
├── docs/                     propuesta del proyecto
└── entregas/                 lo entregado en cada etapa: enunciado, informe, presentación, resultados
```

El notebook se mantiene en su **última versión**. El código exacto de cada entrega queda guardado con un *tag* de git.

## Entregas

| Entrega | Contenido | Código de esa entrega |
|---|---|---|
| [Avance 1](entregas/avance1/) | Dataset, preprocesamiento, baseline (E1) y experimentos E2–E7 | tag [`avance1`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/tree/avance1) |
| [Avance 2](entregas/avance2/) | Diagnóstico del VAE, desafíos técnicos (E8–E13b), comparación de cuatro arquitecturas y detector final | tag [`avance2`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/tree/avance2) |
| [Final](entregas/final/) | Calidad generativa, difusión, modelo temporal, mapas de daño y causa, degradación (ODS 15.3.1), erosión (RUSLE), segunda zona e informe final | tag [`final`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/tree/final) |

## Cómo correrlo

```bash
pip install -r requirements.txt
```

1. Copia los 6 GeoTIFF en `data/raw/` (ver [`data/README.md`](data/README.md)).
   Para solo probar el pipeline sin datos, pon `USE_SYNTHETIC = True`.
2. Abre `pipeline_vae_pino.ipynb` desde la raíz del repositorio. Las rutas son relativas (`./data/raw`, `./runs`).
3. Las celdas 1a y 1b se conectan a Earth Engine; si no tienes cuenta, sáltalas.
4. Las secciones de E13 en adelante usan capas adicionales (Hansen, fuego MODIS, nueve fechas de Sentinel-2, focos de
   calor, tipo de bosque, capas de erosión y la segunda zona). Se bajan con los scripts de `scripts/` (ver
   [`data/README.md`](data/README.md)).
5. Para correr una sección sin abrir Jupyter: `python scripts/correr_celdas.py <plan>` (por ejemplo `t2`, `deg` o
   `zona2`). Ejecuta solo las celdas que esa sección necesita y guarda sus salidas en el notebook.

Python 3.11 y PyTorch 2.5. En una NVIDIA RTX 3060 (6 GB) cada autoencoder tarda de 2 a 5 minutos y cada modelo de
difusión unas 2 horas. Después de la primera corrida, el notebook reutiliza los modelos guardados en `runs/`. Con
16 GB de RAM la corrida completa en un solo kernel puede quedarse sin memoria: conviene correrlo por secciones con
`correr_celdas.py`.

## Documentos

- [`docs/Propuesta_proyecto.pdf`](docs/Propuesta_proyecto.pdf): propuesta del proyecto (objetivos y plan).
- [`entregas/final/informe/informe_final.pdf`](entregas/final/informe/informe_final.pdf): informe final.
