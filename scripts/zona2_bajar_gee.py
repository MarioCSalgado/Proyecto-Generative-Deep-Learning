"""ZONA2 - Segunda zona del incendio de feb-2023 (Araucania oeste: Puren, Lumaco, Los Sauces) para probar los modelos
SIN reentrenar. Replica exactamente las capas de la zona piloto, con ee.data.computePixels en bloques:

  data/raw/zona2/zona2_araucania_2023-<fila>-<col>.tif   13 bandas int16 como data/raw/*.tif (celda "extraer_gee"):
      preV / preO / post (NDVI, NBR, BSI x 10000; mediana S2 SR con mascara SCL y nubes < 40 %), slope x 100 (GLO-30),
      pine (WorldCover 2021 arboles), burned_dnbr (dNBR preV - post >= 0,25), burned_ref (MODIS MCD64A1 ene-mar 2023)
  data/raw/zona2/e14/<capa>-<tile>.tif   verV24 ... otoO26 (3 bandas int16) y modis_fuego_post2023 (uint8, bits)
  data/raw/zona2/e13/<capa>-<tile>.tif   hansen_lossyear (GFC v1.13) y modis_fuego_2021_2022 (uint8)
  data/raw/zona2/tipo_bosque/mapbiomas_2022-<tile>.tif   (uint8)

Misma proyeccion (EPSG:32718) y 10 m; tiles de 4096 px con el desfase en el nombre, como el export de la zona piloto.
Los bloques quedan en data/raw/zona2/_bloques (se puede retomar). Uso:  python scripts/zona2_bajar_gee.py
"""
import concurrent.futures as cf
import os
import sys
import time

import ee
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e14_bajar_gee import GEE_PROJECT, NODATA, PERIODOS, TEMPORADAS_FUEGO, bajar_bloque, indices, mascara_scl  # noqa: E402

AOI2 = [-73.20, -38.45, -72.40, -37.65]
Z2_DIR = os.path.join("data", "raw", "zona2")
PREF = "zona2_araucania_2023"
TILE, BLOQUE, HILOS = 4096, 1024, 6
VERANO_PRE, OTONO_PRE, OTONO_POST = ("2022-12-01", "2023-01-25"), ("2022-03-01", "2022-04-30"), ("2023-03-01", "2023-04-30")
FUEGO_MODIS = ("2023-01-01", "2023-03-31")
MAPBIOMAS = ("projects/mapbiomas-chile/assets/LULC/COLLECTION-02/CLASSIFICATIONS/classification-final/"
             "clasificacion-final-2")


def compuesto(aoi, fechas):
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate(*fechas)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).map(mascara_scl))
    return indices(col.select(["B2", "B4", "B8", "B11", "B12"]).median())


def capas():
    aoi = ee.Geometry.Rectangle(AOI2)
    i16 = lambda im: im.round().clip(aoi).unmask(NODATA).toInt16()
    preV, preO, post = (compuesto(aoi, f) for f in (VERANO_PRE, OTONO_PRE, OTONO_POST))
    glo = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    dem = glo.filterBounds(aoi).mosaic().setDefaultProjection(glo.first().projection())
    slope = ee.Terrain.slope(dem)
    pine = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").eq(10)
    burned_dnbr = preV.select(1).subtract(post.select(1)).gte(0.25)
    burned_ref = (ee.ImageCollection("MODIS/061/MCD64A1").filterDate(*FUEGO_MODIS).select("BurnDate").max().gt(0).unmask(0))
    out = {"preV": i16(preV.multiply(10000)), "preO": i16(preO.multiply(10000)), "post": i16(post.multiply(10000)),
           "estaticas": i16(ee.Image.cat([slope.multiply(100), pine, burned_dnbr, burned_ref]))}
    for nom, fechas in PERIODOS.items():
        out[f"e14/{nom}"] = i16(compuesto(aoi, fechas).multiply(10000))
    fuego = ee.Image.constant(0)
    for k, (a, b) in enumerate(TEMPORADAS_FUEGO):
        f = ee.ImageCollection("MODIS/061/MCD64A1").filterDate(a, b).select("BurnDate").max().gt(0).unmask(0)
        fuego = fuego.add(f.multiply(2 ** k))
    out["e14/modis_fuego_post2023"] = fuego.toUint8()
    out["e13/hansen_lossyear"] = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0).toUint8()
    out["e13/modis_fuego_2021_2022"] = (ee.ImageCollection("MODIS/061/MCD64A1").filterDate("2021-01-01", "2023-01-01")
                                        .select("BurnDate").max().gt(0).unmask(0).toUint8())
    out["tipo_bosque/mapbiomas_2022"] = ee.Image(MAPBIOMAS).select("classification_2022").unmask(0).toUint8()
    return out


def grilla_z2():
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:32718", *AOI2)
    X0, Y1 = np.floor(x0 / 10) * 10, np.ceil(y1 / 10) * 10
    W, H = int(np.ceil((x1 - X0) / 10)), int(np.ceil((Y1 - y0) / 10))
    return Affine(10, 0, X0, 0, -10, Y1), H, W


def main():
    ee.Initialize(project=GEE_PROJECT)
    T, H, W = grilla_z2()
    print(f"Zona 2: {H} x {W} px de 10 m, origen ({T.c:.0f}, {T.f:.0f})", flush=True)
    imgs = capas()
    trabajos = []
    for nom in imgs:
        os.makedirs(os.path.join(Z2_DIR, "_bloques", nom), exist_ok=True)
        for r0 in range(0, H, BLOQUE):
            for c0 in range(0, W, BLOQUE):
                h, w = min(BLOQUE, H - r0), min(BLOQUE, W - c0)
                t = T * Affine.translation(c0, r0)
                g = {"dimensions": {"width": w, "height": h}, "crsCode": "EPSG:32718",
                     "affineTransform": {"scaleX": t.a, "shearX": 0, "translateX": t.c, "shearY": 0, "scaleY": t.e, "translateY": t.f}}
                trabajos.append((nom, r0, c0, h, w, g, os.path.join(Z2_DIR, "_bloques", nom, f"{r0}_{c0}.npy")))
    print(f"{len(trabajos)} bloques ({len(imgs)} capas)", flush=True)
    t0, hechos = time.time(), 0
    with cf.ThreadPoolExecutor(HILOS) as ex:
        futs = [ex.submit(bajar_bloque, imgs[j[0]], j[6], j[5]) for j in trabajos]
        for f in cf.as_completed(futs):
            f.result(); hechos += 1
            if hechos % 30 == 0 or hechos == len(trabajos):
                print(f"  {hechos}/{len(trabajos)} bloques, {(time.time() - t0) / 60:.1f} min", flush=True)

    def bloque(nom, r0, c0):
        return np.load(os.path.join(Z2_DIR, "_bloques", nom, f"{r0}_{c0}.npy"))

    for tr in range(0, H, TILE):
        for tc in range(0, W, TILE):
            th, tw = min(TILE, H - tr), min(TILE, W - tc)
            tile = f"{PREF}-{tr:010d}-{tc:010d}"
            Tt = T * Affine.translation(tc, tr)
            grupos = {"": (["preV", "preO", "post", "estaticas"], np.int16)}
            for nom in imgs:
                if "/" in nom:
                    grupos[nom] = ([nom], np.int16 if nom.startswith("e14/") and "fuego" not in nom else np.uint8)
            for sal, (noms, dt) in grupos.items():
                ruta = (os.path.join(Z2_DIR, f"{tile}.tif") if sal == "" else
                        os.path.join(Z2_DIR, os.path.dirname(sal), f"{os.path.basename(sal)}-{tile}.tif"))
                if os.path.exists(ruta):
                    continue
                os.makedirs(os.path.dirname(ruta), exist_ok=True)
                L = []
                for nom in noms:
                    nb = bloque(nom, 0, 0).shape[0]
                    A = np.zeros((nb, th, tw), dt)
                    for r0 in range(tr, tr + th, BLOQUE):
                        for c0 in range(tc, tc + tw, BLOQUE):
                            b = bloque(nom, r0, c0)
                            A[:, r0 - tr:r0 - tr + b.shape[1], c0 - tc:c0 - tc + b.shape[2]] = b
                    L.append(A)
                L = np.concatenate(L)
                with rasterio.open(ruta, "w", driver="GTiff", height=th, width=tw, count=L.shape[0], dtype=L.dtype,
                                   crs="EPSG:32718", transform=Tt, compress="deflate",
                                   nodata=NODATA if L.dtype == np.int16 else None) as d:
                    d.write(L)
    print(f"Listo en {(time.time() - t0) / 60:.1f} min. Archivos en {Z2_DIR}", flush=True)


if __name__ == "__main__":
    main()
