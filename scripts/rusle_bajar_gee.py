"""RUSLE - Capas fijas para la ecuacion de perdida de suelo A = R K LS C P, en una grilla de 30 m que cubre los 6 tif
del proyecto (mismo origen y EPSG:32718; 1 pixel de 30 m = 3 x 3 pixeles de 10 m).

Bandas (float32) de data/raw/rusle/rusle_30m.tif:
  1 dem      Copernicus GLO-30 (COPERNICUS/DEM/GLO30_2024_1), m, bilineal          -> pendiente y LS
  2 sand     SoilGrids 2.0, arena 0-5 cm, g/kg                                       -> K (EPIC)
  3 silt     SoilGrids 2.0, limo 0-5 cm, g/kg
  4 clay     SoilGrids 2.0, arcilla 0-5 cm, g/kg
  5 soc      SoilGrids 2.0, carbono organico 0-5 cm, dg/kg
  6 precip   CHIRPS diario, precipitacion media anual 2000-2022, mm                 -> R (Renard y Freimund, 1994)
El factor C sale del NDVI de cada fecha (10 m) en el notebook; P = 1.
Uso:  python scripts/rusle_bajar_gee.py   (se puede retomar)
"""
import os
import sys
import time
import concurrent.futures as cf

import ee
import numpy as np
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e14_bajar_gee import AOI_BBOX, GEE_PROJECT, HILOS, RAW_DIR, bajar_bloque  # noqa: E402

OUT_DIR = os.path.join(RAW_DIR, "rusle")
X0, Y0, ESC = 658890.0, 5925810.0, 30.0           # origen del tile 0000000000-0000000000
W30, H30 = (4096 + 3212 + 2) // 3, (4096 * 2 + 851 + 2) // 3
BLOQUE30 = 1024
BANDAS = ["dem", "sand", "silt", "clay", "soc", "precip"]


def imagen():
    aoi = ee.Geometry.Rectangle(AOI_BBOX).buffer(5000)
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").filterBounds(aoi).select("DEM").mosaic() \
        .setDefaultProjection("EPSG:4326", None, 30).resample("bilinear").rename("dem")
    sg = [ee.Image(f"projects/soilgrids-isric/{v}_mean").select(f"{v}_0-5cm_mean").resample("bilinear").rename(v)
          for v in ["sand", "silt", "clay", "soc"]]
    p = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate("2000-01-01", "2023-01-01").select("precipitation") \
        .sum().divide(23).setDefaultProjection("EPSG:4326", None, 5566).resample("bilinear").rename("precip")
    return ee.Image.cat([dem] + sg + [p]).toFloat()


def grilla30(r0, c0, h, w):
    return {"dimensions": {"width": w, "height": h}, "crsCode": "EPSG:32718",
            "affineTransform": {"scaleX": ESC, "shearX": 0, "translateX": X0 + c0 * ESC,
                                "shearY": 0, "scaleY": -ESC, "translateY": Y0 - r0 * ESC}}


def main():
    ee.Initialize(project=GEE_PROJECT)
    os.makedirs(os.path.join(OUT_DIR, "_bloques"), exist_ok=True)
    img = imagen()
    trabajos = []
    for r0 in range(0, H30, BLOQUE30):
        for c0 in range(0, W30, BLOQUE30):
            h, w = min(BLOQUE30, H30 - r0), min(BLOQUE30, W30 - c0)
            trabajos.append((r0, c0, h, w, os.path.join(OUT_DIR, "_bloques", f"{r0}_{c0}.npy")))
    print(f"{len(trabajos)} bloques de 30 m ({H30} x {W30} px)", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(HILOS) as ex:
        list(ex.map(lambda j: bajar_bloque(img, j[4], grilla30(*j[:4])), trabajos))
    L = np.full((len(BANDAS), H30, W30), np.nan, np.float32)
    for r0, c0, h, w, ruta in trabajos:
        L[:, r0:r0 + h, c0:c0 + w] = np.load(ruta)
    with rasterio.open(os.path.join(OUT_DIR, "rusle_30m.tif"), "w", driver="GTiff", height=H30, width=W30,
                       count=len(BANDAS), dtype="float32", crs="EPSG:32718",
                       transform=Affine(ESC, 0, X0, 0, -ESC, Y0), compress="deflate") as d:
        d.write(L)
        d.descriptions = tuple(BANDAS)
    print(f"Listo en {(time.time() - t0) / 60:.1f} min:",
          {b: (float(np.nanmin(L[k])), float(np.nanmax(L[k]))) for k, b in enumerate(BANDAS)}, flush=True)


if __name__ == "__main__":
    main()
