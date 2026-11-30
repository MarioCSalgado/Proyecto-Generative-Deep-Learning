"""TIPO - Tipo de bosque en la misma grilla de 10 m que data/raw/*.tif, para separar resultados por tipo de bosque.

Capas (uint8):
  - mapbiomas_2022: clase de MapBiomas Chile Coleccion 2.0, ano 2022 (antes del incendio de feb-2023; Landsat 30 m,
    vecino mas cercano). Codigos en la zona: 9 silvicultura (plantacion), 59 bosque primario, 60 bosque secundario,
    67 bosque achaparrado (59/60/67 = bosque nativo), 66 matorral, 15 pastizal/pradera, 18 agricultura, 24 urbano,
    33 agua, 11 humedal, 23 arena, 29 roca. 0 = sin dato.
  - natforest_2020: probabilidad de bosque natural 2020 (Natural Forests of the World, Google / Nature Trace,
    Sentinel-2 10 m), 0-250 (= probabilidad x 250). Fuente independiente de MapBiomas, para control.
Salida: data/raw/tipo_bosque/<capa>-<tile>.tif (se puede retomar).
Uso:  python scripts/tipo_bosque_bajar_gee.py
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

OUT_DIR = os.path.join(RAW_DIR, "tipo_bosque")
MAPBIOMAS = ("projects/mapbiomas-chile/assets/LULC/COLLECTION-02/CLASSIFICATIONS/classification-final/"
             "clasificacion-final-2")
NATFOREST = "projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection"


def capas():
    aoi = ee.Geometry.Rectangle(AOI_BBOX)
    mb = ee.Image(MAPBIOMAS).select("classification_2022").unmask(0).toUint8()
    nf = ee.ImageCollection(NATFOREST).filterBounds(aoi).mosaic().select("B0").unmask(0).toUint8()
    return {"mapbiomas_2022": mb, "natforest_2020": nf}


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
