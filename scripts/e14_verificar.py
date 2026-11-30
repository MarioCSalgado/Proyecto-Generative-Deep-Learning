"""E14 - Control de los compuestos bajados con e14_bajar_gee.py (alineacion, sin dato y señal del incendio).

Para cada tile compara el NDVI y el NBR de cada compuesto nuevo con los del export original (misma grilla), en
pixeles de arboles (mascara `pine`), separando lo sano y lo quemado en 2023 (dNBR y MODIS de ambas etiquetas).
Si la grilla esta bien alineada, en lo sano el NDVI de un verano nuevo se parece mucho al de preV (correlacion
alta); en lo quemado se ve la caida de 2023 y lo que pasa despues.
Uso: python scripts/e14_verificar.py
"""
import glob
import os

import numpy as np
import pandas as pd
import rasterio

NODATA = -32768
CAPAS = ["verV24", "verV25", "verV26", "otoO24", "otoO25", "otoO26"]
filas = []
for t in sorted(glob.glob("data/raw/*.tif")):
    tile = os.path.splitext(os.path.basename(t))[0]
    with rasterio.open(t) as s:
        A = s.read([1, 2, 7, 8, 11, 12, 13])     # preV_NDVI, preV_NBR, post_NDVI, post_NBR, pine, burned_dnbr, burned_ref
    pino = A[4] == 1
    sano = pino & (A[5] == 0) & (A[6] == 0)
    quem = pino & (A[5] == 1) & (A[6] == 1)
    rng = np.random.default_rng(0)
    for capa in CAPAS:
        with rasterio.open(f"data/raw/e14/{capa}-{tile}.tif") as s:
            N = s.read()
        ok = (N[0] != NODATA) & (A[0] != NODATA)
        ref = 0 if capa.startswith("ver") else 2           # verano vs. preV, otono vs. post 2023
        for clase, m in [("sano", sano & ok), ("quemado 2023", quem & ok)]:
            if m.sum() < 1000:
                continue
            i = rng.choice(np.flatnonzero(m), min(200000, int(m.sum())), replace=False)
            filas.append(dict(tile=tile[-21:], capa=capa, clase=clase, n_px=int(m.sum()),
                              sin_dato=float(((N[0] == NODATA) & pino).sum() / pino.sum()),
                              NDVI=N[0].ravel()[i].mean() / 1e4, NBR=N[1].ravel()[i].mean() / 1e4,
                              NDVI_preV=A[0].ravel()[i].mean() / 1e4,
                              corr_NDVI_ref=np.corrcoef(N[0].ravel()[i], A[ref].ravel()[i])[0, 1]))
T = pd.DataFrame(filas)
pd.set_option("display.width", 200)
print(T.groupby(["capa", "clase"]).agg(n_px=("n_px", "sum"), sin_dato=("sin_dato", "mean"), NDVI=("NDVI", "mean"),
                                       NBR=("NBR", "mean"), NDVI_preV=("NDVI_preV", "mean"),
                                       corr_ref=("corr_NDVI_ref", "mean")).round(3).to_string())
