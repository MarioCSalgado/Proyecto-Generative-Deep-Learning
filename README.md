# Detección generativa de degradación de suelo en monocultivos de pino

Proyecto del curso **Generative Deep Learning** (Universidad de Concepción) — Mario Salgado Orellana.

Un **VAE convolucional** se entrena solo con parches de plantación sana vistos por Sentinel-2. Lo que el modelo no logra
reconstruir se usa como **puntaje de daño**, y se valida con los incendios de 2023 en la región del Biobío, Chile.

## Resultados

El modelo se evalúa con 564 parches sanos y 312 quemados de después del incendio, que no vio al entrenar
(AUROC en test; etiqueta dNBR y, entre paréntesis, MODIS, que es independiente de Sentinel-2).

| Entrega | Modelo | Puntaje | AUROC en test |
|---|---|---|---:|
| Avance 1 | VAE, β = 0,5 (baseline) | error total | 0,806 |
| Avance 1 | VAE, β = 0,1 | error total | 0,834 |
| Avance 2 | VAE, β = 0,1 | error del canal NBR | 0,965 (0,948) |
| Avance 2 | **MemAE sin talas en el train (detector final)** | error del canal NBR | **0,994** (0,976) |
| — | −NDVI medio del parche, sin modelo | — | 0,986 (0,957) |

- **Avance 1:** un VAE convolucional entrenado solo con bosque sano detecta el quemado (AUROC 0,834); bajar β ayuda.
- **Avance 2:** se encontró por qué detectaba poco (también reconstruye lo quemado) y se probaron soluciones: un
  puntaje del canal NBR, cuatro arquitecturas con la misma columna vertebral (VAE, AE espacial, MemAE, VQ-VAE) y
  sacar del train las talas y quemas recientes. El detector final queda parecido al índice en "¿hay daño?", pero
  **sin etiquetas separa incendio de tala** (0,987), algo que el índice no logra.

![Mapa del detector final](entregas/avance2/figuras/mapa_detector_final.jpg)

El detalle de cada entrega (experimentos, desafíos y presentación) está en [`entregas/`](entregas/).

## Estructura

```
├── pipeline_vae_pino.ipynb   código actual: GEE → parches → modelos → experimentos → mapa
├── data/                     GeoTIFF de entrada (no se suben; ver data/README.md)
├── runs/                     salidas al correr el notebook
├── docs/                     propuesta del proyecto
└── entregas/                 lo entregado en cada avance: enunciado, presentación, resultados
```

El notebook se mantiene en su **última versión**. El código exacto de cada entrega queda guardado con un *tag* de git.

## Entregas

| Entrega | Contenido | Código de esa entrega |
|---|---|---|
| [Avance 1](entregas/avance1/) | Dataset, preprocesamiento, baseline (E1) y experimentos E2–E7 | tag [`avance1`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/tree/avance1) |
| [Avance 2](entregas/avance2/) | Diagnóstico del VAE, desafíos técnicos (E8–E13b), comparación de cuatro arquitecturas y detector final | tag [`avance2`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/tree/avance2) |

## Cómo correrlo

```bash
pip install -r requirements.txt
```

1. Copia los 6 GeoTIFF en `data/raw/` (ver [`data/README.md`](data/README.md)).
   Para solo probar el pipeline sin datos, pon `USE_SYNTHETIC = True`.
2. Abre `pipeline_vae_pino.ipynb` desde la raíz del repositorio y córrelo completo. Las rutas son relativas (`./data/raw`, `./runs`).
3. Las celdas 1a y 1b se conectan a Earth Engine; si no tienes cuenta, sáltalas.

4. Las secciones 7i y 7j (E13) usan además Hansen y fuego MODIS 2021–22: si faltan en `data/raw/e13/`, el notebook
   los baja de Earth Engine (ver [`data/README.md`](data/README.md)).

Python 3.11 y PyTorch 2.5. En una NVIDIA RTX 3060 (6 GB) cada modelo tarda de 2 a 5 minutos. La primera corrida
completa entrena 56 modelos (unas 4 horas de GPU); después el notebook reutiliza los modelos guardados en `runs/` y
corre en unos 8 minutos. Con 16 GB de RAM la corrida completa en un solo kernel puede
quedarse sin memoria: cierra otros programas o córrelo por partes, reiniciando el kernel entre una y otra.

## Documentos

- [`docs/Propuesta_proyecto.pdf`](docs/Propuesta_proyecto.pdf): propuesta del proyecto (objetivos y plan).
