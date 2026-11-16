# Datos

Los GeoTIFF y los parches **no se suben a GitHub** por su tamaño. Esta carpeta guarda solo la estructura.

```
data/
├── raw/         6 GeoTIFF exportados desde Google Earth Engine (cuadrícula 3×2)
│   └── e13/     Hansen y fuego MODIS 2021–22 en la misma grilla (avance 2, E13)
└── processed/   parches.npz (sección 3) y e13_parches.npz (sección 7i), los genera el notebook
```

## Cómo obtenerlos

1. En `pipeline_vae_pino.ipynb`, cambia `GEE_PROJECT` por tu proyecto de Google Earth Engine y pon `RUN_GEE = True`.
2. Corre la sección 1: lanza la exportación a Google Drive (carpeta `tesis_vae`).
3. Descarga los 6 archivos `piloto_biobio_2023_v2_worldcover-*.tif` y déjalos en `data/raw/`.
4. Corre el resto del notebook: la sección 3 crea `data/processed/parches.npz`.

## Qué tiene cada GeoTIFF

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

## Datos de E13 (avance 2)

Para saber qué parches tuvieron talas o quemas recientes, la sección 7i usa dos capas más, llevadas a la grilla de 10 m
de cada GeoTIFF (vecino más cercano):

- `hansen_lossyear-*.tif`: año de pérdida de bosque de Hansen Global Forest Change v1.13 (30 m; 0 = sin pérdida,
  k = pérdida en 2000 + k).
- `modis_fuego_2021_2022-*.tif`: área quemada MODIS MCD64A1 en 2021–2022 (500 m).

Si no están en `data/raw/e13/`, la celda "E13 - Datos" las baja de Earth Engine con `ee.data.computePixels`
(`BAJAR_E13 = True`, necesita cuenta de GEE). Con ellas crea `data/processed/e13_parches.npz`, con la fracción de cada
parche perdida por año y quemada en 2021–22. Es un archivo aparte: no cambia `parches.npz`.
