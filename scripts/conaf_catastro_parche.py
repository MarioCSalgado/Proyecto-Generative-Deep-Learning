"""Cruza el Catastro de Recursos Vegetacionales 2024 de CONAF (data/raw/conaf/catastro_2024) con los lugares del
proyecto: fracción de cada parche de 64x64 px por cobertura, especie y estructura de la plantación.

Salidas (no pisa nada existente):
  data/processed/conaf_catastro_parche.npz        zona piloto, alineado con temporal_meta.npz["idx"] (6814 lugares)
  data/processed/zona2/conaf_catastro_lugar.npz   zona 2, alineado con zona2/lugares.npz (mismo orden)

Rasteriza los polígonos a la grilla de 10 m de cada tile (EPSG:32718) y cuenta píxeles en la ventana de cada lugar,
igual que la celda "# TIPO -" con MapBiomas. Ojo: la estructura del catastro está actualizada solo en parte después
del incendio de 2023 (en Biobío, 48 % de la plantación en lugares quemados figura "Joven o Recién Cosechada" frente
a 24 % en los sanos); no usarla como estado posterior al fuego.
Uso: python scripts/conaf_catastro_parche.py
"""
import os, glob
import numpy as np
import pandas as pd
import pyogrio, rasterio
from shapely.geometry import box
from rasterio.features import rasterize

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(RAIZ, "data", "raw", "conaf", "catastro_2024")
P = 64

# códigos de clase por píxel
CLASES = ["sin_catastro", "otro_uso", "nativo", "mixto", "matorral",
          "pino_adulta", "pino_joven", "glob_adulta", "glob_joven", "nitens_adulta", "nitens_joven",
          "otra_plant_adulta", "otra_plant_joven", "plant_sin_estructura"]
C = {n: i for i, n in enumerate(CLASES)}


def codigo(subuso, estructura, especie):
    if subuso == "Plantación":
        sp = {"Pinus radiata": "pino", "Eucalyptus globulus": "glob", "Eucalyptus nitens": "nitens"}.get(especie, "otra_plant")
        if estructura == "Adulta":
            return C[f"{sp}_adulta"]
        if estructura == "Joven o Recién Cosechada":
            return C[f"{sp}_joven"]
        return C["plant_sin_estructura"]
    if subuso == "Bosque Nativo":
        return C["nativo"]
    if subuso == "Bosque Mixto":
        return C["mixto"]
    if "Matorral" in subuso:
        return C["matorral"]
    return C["otro_uso"]


def leer_catastro(bbox):
    partes = []
    for shp in sorted(glob.glob(os.path.join(CAT, "cbn_*reg_2024", "*.shp"))):
        g = pyogrio.read_dataframe(shp, columns=["subuso", "estructura", "especi1_ci"], bbox=bbox, encoding="utf-8")  # sin .cpg: GDAL lo lee como latin1
        if len(g):
            assert g.crs.to_epsg() == 32718, g.crs
            partes.append(g)
            print(f"  {os.path.basename(shp)}: {len(g):,} polígonos en la caja")
    g = pd.concat(partes, ignore_index=True)
    assert (g["subuso"] == "Plantación").any(), "codificación mal leída"
    g["cod"] = [codigo(s, e, sp) for s, e, sp in zip(g["subuso"], g["estructura"], g["especi1_ci"])]
    return g


def cruzar(tiles, fila, col, ruta_tif):
    """Devuelve conteo de píxeles por clase para cada lugar (n, n_clases)."""
    n = len(tiles)
    cuenta = np.zeros((n, len(CLASES)), np.int32)
    metas = {}
    for t in np.unique(tiles):
        with rasterio.open(ruta_tif(t)) as s:
            assert s.crs.to_epsg() == 32718, s.crs
            metas[t] = (s.transform, s.height, s.width, s.bounds)
    x0 = min(m[3].left for m in metas.values()); x1 = max(m[3].right for m in metas.values())
    y0 = min(m[3].bottom for m in metas.values()); y1 = max(m[3].top for m in metas.values())
    g = leer_catastro((x0, y0, x1, y1))
    sidx = g.sindex
    for t, (tr, h, w, b) in metas.items():
        sel = np.where(tiles == t)[0]
        cand = sidx.query(box(b.left, b.bottom, b.right, b.top))
        R = rasterize(zip(g.geometry.values[cand], g["cod"].values[cand]), out_shape=(h, w), transform=tr,
                      fill=C["sin_catastro"], dtype="uint8")
        for i in sel:
            win = R[fila[i]:fila[i] + P, col[i]:col[i] + P]
            cuenta[i] = np.bincount(win.ravel(), minlength=len(CLASES))
        print(f"  {t}: {len(sel)} lugares, {len(cand):,} polígonos")
    assert (cuenta.sum(1) == P * P).all()
    return cuenta


def guardar(ruta, cuenta, **extra):
    assert not os.path.exists(ruta), f"ya existe {ruta}"
    fr = cuenta / float(P * P)
    k = lambda *ns: fr[:, [C[x] for x in ns]].sum(1).astype(np.float32)
    plant = [x for x in CLASES if x.endswith(("_adulta", "_joven")) or x == "plant_sin_estructura"]
    out = dict(
        clases=np.array(CLASES), fraccion=fr.astype(np.float32),
        plantacion=k(*plant), nativo=k("nativo"), mixto=k("mixto"), matorral=k("matorral"),
        otro_uso=k("otro_uso"), sin_catastro=k("sin_catastro"),
        pino=k("pino_adulta", "pino_joven"), eucalipto=k("glob_adulta", "glob_joven", "nitens_adulta", "nitens_joven"),
        plant_joven=k(*[x for x in plant if x.endswith("_joven")]), plant_adulta=k(*[x for x in plant if x.endswith("_adulta")]),
        **extra)
    # especie dominante de la plantación (si hay >= 10 % de plantación)
    pe, eu = out["pino"], out["eucalipto"]
    out["especie_dominante"] = np.where(out["plantacion"] < 0.10, "", np.where(pe >= eu, "pino", "eucalipto"))
    for a in ["plantacion", "nativo", "mixto", "matorral", "otro_uso", "sin_catastro"]:
        assert ((out[a] >= 0) & (out[a] <= 1.0001)).all()
    assert np.allclose(out["plantacion"] + out["nativo"] + out["mixto"] + out["matorral"] + out["otro_uso"] + out["sin_catastro"], 1, atol=1e-4)
    np.savez(ruta, **out)
    return out


def resumen(nombre, out, mb_plant, frac_dnbr):
    from scipy.stats import spearmanr
    print(f"\n== {nombre}: {len(frac_dnbr)} lugares")
    print("  composición media:", {a: round(100 * float(out[a].mean()), 1) for a in
                                    ["plantacion", "nativo", "mixto", "matorral", "otro_uso", "sin_catastro", "pino", "eucalipto"]})
    print(f"  Spearman(plantación CONAF, plantación MapBiomas 2022) = {spearmanr(out['plantacion'], mb_plant)[0]:.2f}")
    q, s = frac_dnbr >= 0.5, frac_dnbr < 0.05
    for g, m in [("quemados (frac_dnbr >= 0,5)", q), ("sanos (frac_dnbr < 0,05)", s)]:
        pl = out["plantacion"][m].sum()
        print(f"  {g}: n = {m.sum()}, joven/recién cosechada = {100 * out['plant_joven'][m].sum() / max(pl, 1e-9):.1f} % de la plantación")
    print("  especie dominante:", {k: int(v) for k, v in zip(*np.unique(out["especie_dominante"], return_counts=True))})


if __name__ == "__main__":
    PROC = os.path.join(RAIZ, "data", "processed")
    # zona piloto
    D = np.load(os.path.join(PROC, "parches.npz"))
    idx = np.load(os.path.join(PROC, "temporal_meta.npz"))["idx"]
    tb = np.load(os.path.join(PROC, "tipo_bosque_parche.npz"))
    assert np.array_equal(tb["idx"], idx)
    tiles, fila, col, fd = D["tile"][idx], D["fila"][idx], D["col"][idx], D["frac_dnbr"][idx]
    print("Zona piloto")
    cu = cruzar(tiles, fila, col, lambda t: os.path.join(RAIZ, "data", "raw", f"{t}.tif"))
    out = guardar(os.path.join(PROC, "conaf_catastro_parche.npz"), cu, idx=idx)
    resumen("zona piloto", out, tb["plantacion"], fd)
    # zona 2
    L = np.load(os.path.join(PROC, "zona2", "lugares.npz"))
    print("\nZona 2")
    cu2 = cruzar(L["tile"], L["fila"], L["col"], lambda t: os.path.join(RAIZ, "data", "raw", "zona2", f"{t}.tif"))
    out2 = guardar(os.path.join(PROC, "zona2", "conaf_catastro_lugar.npz"), cu2)
    resumen("zona 2", out2, L["mb_plantacion"], L["frac_dnbr"])
