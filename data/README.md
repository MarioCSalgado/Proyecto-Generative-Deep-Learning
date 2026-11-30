# Datos

Los GeoTIFF y los parches **no se suben a GitHub** por su tamaño. Esta carpeta guarda solo la estructura.

```
data/
├── raw/            6 GeoTIFF de la zona piloto exportados desde Google Earth Engine (cuadrícula 3×2)
│   ├── e13/        Hansen y fuego MODIS 2021–22 en la misma grilla (avance 2, E13)
│   ├── e14/        6 compuestos de 2024–2026 y fuego MODIS posterior a 2023 (final, A3 y sección 8k)
│   ├── firms/      focos de calor FIRMS (final, FOCOS)
│   ├── tipo_bosque/  MapBiomas Chile 2022 y Natural Forests 2020 (final, TIPO)
│   ├── rusle/      DEM, suelo y lluvia en una grilla de 30 m (final, RUSLE)
│   └── zona2/      todas las capas de la segunda zona (final, ZONA2)
└── processed/      parches y series que genera el notebook
```

## Cómo obtenerlos

1. En `pipeline_vae_pino.ipynb`, cambia `GEE_PROJECT` por tu proyecto de Google Earth Engine y pon `RUN_GEE = True`.
2. Corre la sección 1: lanza la exportación a Google Drive (carpeta `tesis_vae`).
3. Descarga los 6 archivos `piloto_biobio_2023_v2_worldcover-*.tif` y déjalos en `data/raw/`.
4. Corre el resto del notebook: la sección 3 crea `data/processed/parches.npz`.
5. Las capas adicionales se bajan con los scripts de `scripts/` (usan `ee.data.computePixels`, se pueden retomar si se
   cortan y dejan cada capa en la misma grilla de 10 m que los GeoTIFF). En cada script, cambia `GEE_PROJECT`:

| Script | Carpeta | Contenido |
|---|---|---|
| `e14_bajar_gee.py` | `raw/e14/` | Veranos 2023-24 a 2025-26 y otoños 2024 a 2026 (misma máscara y ventanas que preV y post); fuego MODIS por temporada desde abril de 2023 |
| `firms_bajar_gee.py` | `raw/firms/` | Focos de calor FIRMS (MODIS, diarios) por intervalo entre fechas y por mes de 2022-23 |
| `tipo_bosque_bajar_gee.py` | `raw/tipo_bosque/` | MapBiomas Chile colección 2.0, año 2022 (plantación, bosque nativo, matorral) y probabilidad de bosque natural de Natural Forests of the World 2020 |
| `rusle_bajar_gee.py` | `raw/rusle/` | DEM Copernicus GLO-30, SoilGrids 2.0 (arena, limo, arcilla y carbono orgánico, 0–5 cm) y precipitación media CHIRPS 2000–2022, en una grilla de 30 m |
| `zona2_bajar_gee.py` | `raw/zona2/` | Todas las capas anteriores (13 bandas, E13, E14 y MapBiomas) para la Araucanía oeste (lon −73,20 a −72,40; lat −38,45 a −37,65) |

Las capas de E13 (Hansen y fuego MODIS 2021–22) las baja el propio notebook, en la celda "E13 - Datos", si no están en
`data/raw/e13/`.

## Qué tiene cada GeoTIFF de la zona piloto

- EPSG:32718 (UTM 18S), 10 m por píxel, zona lon −73,20 a −72,40 y lat −37,60 a −36,80 (Biobío).
- 13 bandas, `int16`: `preV_NDVI`, `preV_NBR`, `preV_BSI`, `preO_NDVI`, `preO_NBR`, `preO_BSI`,
  `post_NDVI`, `post_NBR`, `post_BSI`, `slope`, `pine`, `burned_dnbr`, `burned_ref`.
- Índices ×10000, pendiente ×100, NODATA = −32768.

| Compuesto | Fechas | Escenas |
|---|---|---|
| preV (antes del incendio, verano) | 2022-12-01 a 2023-01-25 | 51 |
| preO (otoño anterior) | 2022-03-01 a 2022-04-30 | 49 |
| post (después del incendio) | 2023-03-01 a 2023-04-30 | 41 |

Fuentes: Sentinel-2 L2A (máscara de nubes SCL, mediana), Copernicus DEM GLO-30 (pendiente),
ESA WorldCover 2021 (máscara de árboles) y MODIS MCD64A1 (área quemada de referencia).

## Archivos que genera el notebook en `processed/`

| Archivo | Sección | Contenido |
|---|---|---|
| `parches.npz` | 3 | Parches de 64 × 64 px (6.814 lugares, 29.656 muestras) con su división y etiquetas |
| `e13_parches.npz` | 7i | Fracción de cada parche perdida por año (Hansen) y quemada en 2021–22 |
| `temporal_X.npy`, `temporal_meta.npz` | 8k T0 | Serie de 9 fechas (otoño 2022 a otoño 2026) de cada lugar |
| `focos_parche.npz`, `tipo_bosque_parche.npz`, `rusle_parche.npz` | 8k | Focos de calor, tipo de bosque y pérdida de suelo estimada por lugar |
| `zona2/` | 8k ZONA2 | Lugares y serie de 9 fechas de la segunda zona |
