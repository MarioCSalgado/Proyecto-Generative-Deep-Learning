"""E14 - Compuestos Sentinel-2 de 2024 a 2026 en la misma grilla de 10 m que data/raw/*.tif.

Baja, con ee.data.computePixels (sin pasar por Drive), para cada tile de data/raw:
  - 6 compuestos de mediana (NDVI, NBR, BSI x 10000, int16, sin dato = -32768), con la misma mascara SCL,
    el mismo filtro de nubes (< 40 %) y las mismas ventanas de fecha que preV (verano) y post (otono):
      veranos 23-24, 24-25, 25-26 (1-dic a 25-ene)  -> misma estacion que el train del modelo
      otonos 2024, 2025, 2026 (1-mar a 30-abr)      -> misma estacion que la imagen post de 2023
  - fuego MODIS MCD64A1 despues del incendio de 2023, por temporada (uint8 con un bit por temporada):
      bit 0 = abr-2023 a mar-2024, bit 1 = abr-2024 a mar-2025, bit 2 = abr-2025 a mar-2026, bit 3 = abr-2026 a sep-2026

Salida: data/raw/e14/<capa>-<tile>.tif. Los bloques ya bajados quedan en data/raw/e14/_bloques, asi que si se corta
se puede volver a lanzar y sigue donde quedo. Uso (desde la carpeta del proyecto):
    python scripts/e14_bajar_gee.py            # todo
    python scripts/e14_bajar_gee.py --prueba   # un solo bloque, para medir el tiempo
"""
import concurrent.futures as cf
import glob
import os
import sys
import time

import ee
import numpy as np
import rasterio
from rasterio.transform import Affine

GEE_PROJECT = "proyecto-erosion-pino"
AOI_BBOX = [-73.20, -37.60, -72.40, -36.80]
NODATA = -32768
RAW_DIR = "data/raw"
E14_DIR = os.path.join(RAW_DIR, "e14")
BLOQUE = 1024
HILOS = 6
PERIODOS = {
    "verV24": ("2023-12-01", "2024-01-25"),
    "verV25": ("2024-12-01", "2025-01-25"),
    "verV26": ("2025-12-01", "2026-01-25"),
    "otoO24": ("2024-03-01", "2024-04-30"),
    "otoO25": ("2025-03-01", "2025-04-30"),
    "otoO26": ("2026-03-01", "2026-04-30"),
}
TEMPORADAS_FUEGO = [("2023-04-01", "2024-04-01"), ("2024-04-01", "2025-04-01"),
                    ("2025-04-01", "2026-04-01"), ("2026-04-01", "2026-10-01")]


def mascara_scl(img):
    scl = img.select("SCL")   # 1 saturado, 3 sombra, 8-9 nube, 10 cirrus, 11 nieve (igual que el notebook)
    malo = scl.eq(1).Or(scl.eq(3)).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return img.updateMask(malo.Not())


def indices(img):
    r = img.divide(10000)
    b2, b4, b8, b11, b12 = (r.select(b) for b in ["B2", "B4", "B8", "B11", "B12"])
    ndvi = b8.subtract(b4).divide(b8.add(b4))
    nbr = b8.subtract(b12).divide(b8.add(b12))
    bsi = b11.add(b4).subtract(b8.add(b2)).divide(b11.add(b4).add(b8.add(b2)))
    return ee.Image.cat([ndvi, nbr, bsi])


def capas():
    aoi = ee.Geometry.Rectangle(AOI_BBOX)
    out = {}
    for nom, fechas in PERIODOS.items():
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate(*fechas)
               .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).map(mascara_scl))
        idx = indices(col.select(["B2", "B4", "B8", "B11", "B12"]).median())
        out[nom] = idx.multiply(10000).round().clip(aoi).unmask(NODATA).toInt16()
    fuego = ee.Image.constant(0)
    for k, (a, b) in enumerate(TEMPORADAS_FUEGO):
        f = ee.ImageCollection("MODIS/061/MCD64A1").filterDate(a, b).select("BurnDate").max().gt(0).unmask(0)
        fuego = fuego.add(f.multiply(2 ** k))
    out["modis_fuego_post2023"] = fuego.toUint8()
    return out


def grilla(T, crs, r0, c0, h, w):
    t = T * Affine.translation(c0, r0)
    return {"dimensions": {"width": w, "height": h}, "crsCode": crs,
            "affineTransform": {"scaleX": t.a, "shearX": t.b, "translateX": t.c,
                                "shearY": t.d, "scaleY": t.e, "translateY": t.f}}


def bajar_bloque(img, ruta, g, intentos=6):
    if os.path.exists(ruta):
        return "cache"
    for k in range(intentos):
        try:
            a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": g})
            arr = np.stack([a[n] for n in a.dtype.names])          # (bandas, h, w)
            np.save(ruta + ".tmp.npy", arr)
            os.replace(ruta + ".tmp.npy", ruta)
            return "ok"
        except Exception as e:                                       # limite de GEE, timeout, red: reintentar
            espera = 15 * 2 ** k
            print(f"  reintento {k + 1}/{intentos} en {espera} s ({os.path.basename(ruta)}): {str(e)[:150]}", flush=True)
            time.sleep(espera)
    raise RuntimeError(f"No se pudo bajar {ruta}")


def main(prueba=False):
    ee.Initialize(project=GEE_PROJECT)
    tifs = sorted(glob.glob(os.path.join(RAW_DIR, "*.tif")))
    assert len(tifs) == 6, f"se esperaban 6 tif en {RAW_DIR}, hay {len(tifs)}"
    imgs = capas()
    trabajos = []                 # (capa, tile, r0, c0, h, w, grilla, ruta_bloque)
    for nom in imgs:
        os.makedirs(os.path.join(E14_DIR, "_bloques", nom), exist_ok=True)
        for t in tifs:
            tile = os.path.splitext(os.path.basename(t))[0]
            with rasterio.open(t) as s:
                H, W, T, crs = s.height, s.width, s.transform, s.crs.to_string()
            for r0 in range(0, H, BLOQUE):
                for c0 in range(0, W, BLOQUE):
                    h, w = min(BLOQUE, H - r0), min(BLOQUE, W - c0)
                    ruta = os.path.join(E14_DIR, "_bloques", nom, f"{tile}_{r0}_{c0}.npy")
                    trabajos.append((nom, tile, r0, c0, h, w, grilla(T, crs, r0, c0, h, w), ruta))
    if prueba:
        trabajos = [trabajos[5]]
    print(f"{len(trabajos)} bloques de {BLOQUE} px ({len(imgs)} capas x {len(tifs)} tiles), {HILOS} hilos", flush=True)

    t0, hechos = time.time(), 0
    with cf.ThreadPoolExecutor(HILOS) as ex:
        futs = {ex.submit(bajar_bloque, imgs[j[0]], j[7], j[6]): j for j in trabajos}
        for f in cf.as_completed(futs):
            f.result()
            hechos += 1
            if hechos % 12 == 0 or hechos == len(trabajos):
                print(f"  {hechos}/{len(trabajos)} bloques, {(time.time() - t0) / 60:.1f} min", flush=True)
    if prueba:
        a = np.load(trabajos[0][7])
        print("prueba OK:", a.shape, a.dtype, "sin dato:", float((a == NODATA).mean()) if a.dtype == np.int16 else "-",
              f"en {time.time() - t0:.0f} s")
        return

    # Armar un GeoTIFF por capa y tile
    for nom in imgs:
        for t in tifs:
            tile = os.path.splitext(os.path.basename(t))[0]
            salida = os.path.join(E14_DIR, f"{nom}-{tile}.tif")
            if os.path.exists(salida):
                continue
            with rasterio.open(t) as s:
                H, W, T, crs = s.height, s.width, s.transform, s.crs
            partes = [j for j in trabajos if j[0] == nom and j[1] == tile]
            a0 = np.load(partes[0][7])
            L = np.zeros((a0.shape[0], H, W), a0.dtype)
            for (_, _, r0, c0, h, w, _, ruta) in partes:
                L[:, r0:r0 + h, c0:c0 + w] = np.load(ruta)
            extra = {"nodata": NODATA} if L.dtype == np.int16 else {}
            with rasterio.open(salida, "w", driver="GTiff", height=H, width=W, count=L.shape[0], dtype=L.dtype.name,
                               crs=crs, transform=T, compress="deflate", **extra) as d:
                d.write(L)
                if L.shape[0] == 3:
                    d.descriptions = ("NDVI", "NBR", "BSI")
            print(f"  escrito {os.path.basename(salida)}", flush=True)
    print(f"Listo en {(time.time() - t0) / 60:.1f} min. Archivos en {E14_DIR}", flush=True)


if __name__ == "__main__":
    main(prueba="--prueba" in sys.argv)
