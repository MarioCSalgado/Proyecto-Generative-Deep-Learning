"""FOCOS - Focos de calor activos FIRMS (MODIS, ~1 km, diarios) en la misma grilla de 10 m que data/raw/*.tif.

Fuente independiente de las etiquetas del proyecto (MODIS MCD64A1 es area quemada mensual; Hansen es perdida de
cubierta anual): un incendio deja focos activos en los dias en que arde, una cosecha no. Sirve para decidir la causa
de los cambios no registrados (LIMPIOe). Capas (uint8, un bit por ventana):
  - firms_intervalos: bit j-1 = algun foco entre el inicio de la fecha j-1 y el fin de la fecha j de la serie temporal
    (8 intervalos entre las 9 fechas, de otono 2022 a otono 2026)
  - firms_mensual_2223: bit k = algun foco en el mes k desde sep-2022 (sep-2022 ... abr-2023)
  (el ensanchado de 1 km por la incertidumbre de ubicacion de MODIS se calcula en el notebook: con focalMax a 10 m GEE
  se pasa del tiempo de calculo)
Todas las detecciones, sin filtrar por confianza. Salida: data/raw/firms/<capa>-<tile>.tif (se puede retomar).
Uso:  python scripts/firms_bajar_gee.py
"""
import glob
import os
import sys
import time
import concurrent.futures as cf

import ee
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e14_bajar_gee import AOI_BBOX, BLOQUE, GEE_PROJECT, HILOS, RAW_DIR, bajar_bloque, grilla  # noqa: E402

OUT_DIR = os.path.join(RAW_DIR, "firms")
FECHAS = [("2022-03-01", "2022-04-30"), ("2022-12-01", "2023-01-25"), ("2023-03-01", "2023-04-30"),   # preO22, preV, post
          ("2023-12-01", "2024-01-25"), ("2024-03-01", "2024-04-30"), ("2024-12-01", "2025-01-25"),   # verV24, otoO24, verV25
          ("2025-03-01", "2025-04-30"), ("2025-12-01", "2026-01-25"), ("2026-03-01", "2026-04-30")]   # otoO25, verV26, otoO26
MESES = [f"{y}-{m:02d}-01" for y, m in [(2022, 9), (2022, 10), (2022, 11), (2022, 12), (2023, 1), (2023, 2), (2023, 3),
                                         (2023, 4), (2023, 5)]]


def capas():
    aoi = ee.Geometry.Rectangle(AOI_BBOX)
    col = ee.ImageCollection("FIRMS").filterBounds(aoi).select("T21")
    foco = lambda a, b: col.filterDate(a, b).max().gt(0).unmask(0)          # b exclusivo
    dia_siguiente = lambda d: ee.Date(d).advance(1, "day")
    inter = ee.Image.constant(0)
    for j in range(1, len(FECHAS)):
        f = foco(FECHAS[j - 1][0], dia_siguiente(FECHAS[j][1]))
        inter = inter.add(f.multiply(2 ** (j - 1)))
    mens = ee.Image.constant(0)
    for k in range(len(MESES) - 1):
        mens = mens.add(foco(MESES[k], MESES[k + 1]).multiply(2 ** k))
    return {"firms_intervalos": inter.toUint8(), "firms_mensual_2223": mens.toUint8()}


def main():
    ee.Initialize(project=GEE_PROJECT)
    tifs = sorted(glob.glob(os.path.join(RAW_DIR, "*.tif")))
    assert len(tifs) == 6
    imgs = capas()
    trabajos = []
    for nom in imgs:
        os.makedirs(os.path.join(OUT_DIR, "_bloques", nom), exist_ok=True)
        for t in tifs:
            tile = os.path.splitext(os.path.basename(t))[0]
            with rasterio.open(t) as s:
                H, W, T, crs = s.height, s.width, s.transform, s.crs.to_string()
            for r0 in range(0, H, BLOQUE):
                for c0 in range(0, W, BLOQUE):
                    h, w = min(BLOQUE, H - r0), min(BLOQUE, W - c0)
                    trabajos.append((nom, tile, r0, c0, h, w, grilla(T, crs, r0, c0, h, w),
                                     os.path.join(OUT_DIR, "_bloques", nom, f"{tile}_{r0}_{c0}.npy")))
    print(f"{len(trabajos)} bloques ({len(imgs)} capas x {len(tifs)} tiles)", flush=True)
    t0, hechos = time.time(), 0
    with cf.ThreadPoolExecutor(HILOS) as ex:
        futs = [ex.submit(bajar_bloque, imgs[j[0]], j[7], j[6]) for j in trabajos]
        for f in cf.as_completed(futs):
            f.result(); hechos += 1
            if hechos % 24 == 0 or hechos == len(trabajos):
                print(f"  {hechos}/{len(trabajos)} bloques, {(time.time() - t0) / 60:.1f} min", flush=True)
    for nom in imgs:
        for t in tifs:
            tile = os.path.splitext(os.path.basename(t))[0]
            salida = os.path.join(OUT_DIR, f"{nom}-{tile}.tif")
            if os.path.exists(salida):
                continue
            with rasterio.open(t) as s:
                H, W, T, crs = s.height, s.width, s.transform, s.crs
            L = np.zeros((1, H, W), np.uint8)
            for (n_, t_, r0, c0, h, w, _, ruta) in trabajos:
                if n_ == nom and t_ == tile:
                    L[:, r0:r0 + h, c0:c0 + w] = np.load(ruta)
            with rasterio.open(salida, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs,
                               transform=T, compress="deflate") as d:
                d.write(L)
    print(f"Listo en {(time.time() - t0) / 60:.1f} min. Archivos en {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
