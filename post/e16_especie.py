"""E16 - Pino vs. eucalipto con la especie del catastro CONAF 2024 (sin reentrenar ni tocar el notebook).

Protocolo de PLAN_MEJORAS.md ("E16 en detalle"), con dos cambios forzados por los datos:
  - etiquetas: catastro CONAF 2024 (data/processed/conaf_catastro_parche.npz) en vez de puntos a mano;
  - rasgos del RF: los tif solo traen indices (NDVI, NBR, BSI), no bandas B2-B12.
Etiquetas fijadas antes de mirar resultados: pino si pino >= 0,5 del parche y eucalipto < 0,1; eucalipto al reves.
Sanos (criterio externo, sin usar los modelos): frac_dnbr y frac_ref < 0,05, perdida Hansen 2017-2025 < 0,05,
sin fuego 2021-22 ni posterior a 2023 (< 0,05). Division por bloques del proyecto: train para ajustar, val para
elegir, test para reportar (AUROC con IC 95 % por bootstrap).
  (1) Separabilidad: RF con rasgos de preV (lo que pedia el plan) y con la fenologia de 9 fechas; base sin
      aprendizaje = el mejor indice suelto elegido en val.
  (2) Puntaje de los detectores entre sanos de pino y de eucalipto (AUROC, eucalipto = positivo) y falsa alarma con
      los umbrales del mapa MAPA3.
Regla del plan: RF >= 0,85 y detector >= 0,65 -> el modelo "ve" la especie; detector ~ 0,5 -> la especie no importa.
Uso (desde la raiz): python post/e16_especie.py
"""
import os, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC, RUNS = os.path.join(RAIZ, "data", "processed"), os.path.join(RAIZ, "runs")
OUT = os.path.join(RAIZ, "post", "runs", "E16_especie.csv")
rng = np.random.default_rng(0)


def auc_ic(y, s, n=2000):
    a = roc_auc_score(y, s)
    b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            b.append(roc_auc_score(y[i], s[i]))
    return a, *np.percentile(b, [2.5, 97.5])


def prop_ic(m, n=2000):
    m = np.asarray(m, float)
    b = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(n)]
    return m.mean(), *np.percentile(b, [2.5, 97.5])


# --- datos por lugar (alineados con temporal_meta idx) ---
idx = np.load(os.path.join(PROC, "temporal_meta.npz"))["idx"]
valido = np.load(os.path.join(PROC, "temporal_meta.npz"))["valido"]
claves = list(np.load(os.path.join(PROC, "temporal_meta.npz"))["claves"])
D = np.load(os.path.join(PROC, "parches.npz"))
split, fd, fr = D["split"][idx], D["frac_dnbr"][idx], D["frac_ref"][idx]
E13 = np.load(os.path.join(PROC, "e13_parches.npz"))
anos = E13["anos"]
hansen = E13["frac_hansen"][idx][:, (anos >= 2017)].sum(1)
fuego2122 = E13["fuego_2021_2022"][idx]
E14 = np.load(os.path.join(PROC, "e14_puntajes.npz"))
assert np.array_equal(E14["idx"], idx)
fuego_post = E14["fuego_post2023"].max(1)
CAT = np.load(os.path.join(PROC, "conaf_catastro_parche.npz"))
assert np.array_equal(CAT["idx"], idx)
M3 = np.load(os.path.join(RUNS, "mapas", "MAPA3_capas.npz"))
assert np.array_equal(M3["idx"], idx)
UMB = json.loads(str(M3["umbrales"]))

pino, euca = CAT["pino"], CAT["eucalipto"]
especie = np.where((pino >= 0.5) & (euca < 0.1), "pino", np.where((euca >= 0.5) & (pino < 0.1), "eucalipto", ""))
sano = (fd < 0.05) & (fr < 0.05) & (hansen < 0.05) & (fuego2122 < 0.05) & (fuego_post < 0.05)
adulta = CAT["plant_adulta"] / np.maximum(CAT["plantacion"], 1e-6) >= 0.8
lab = (especie != "") & sano
y = (especie == "eucalipto").astype(int)
print(f"Lugares con especie: pino {np.sum(especie == 'pino')}, eucalipto {np.sum(especie == 'eucalipto')} | "
      f"sanos: pino {np.sum(lab & (y == 0))}, eucalipto {np.sum(lab & (y == 1))} | "
      f"sanos adultos: pino {np.sum(lab & adulta & (y == 0))}, eucalipto {np.sum(lab & adulta & (y == 1))}")
for s in ["train", "val", "test"]:
    m = lab & (split == s)
    print(f"  {s}: pino {np.sum(m & (y == 0))}, eucalipto {np.sum(m & (y == 1))}")

# --- rasgos: media y desviacion por fecha e indice (ignora NODATA) ---
T = np.load(os.path.join(PROC, "temporal_X.npy"), mmap_mode="r")
MU = np.full((len(idx), 9, 3), np.nan, np.float32); SD = MU.copy()
for s in range(0, len(idx), 400):
    x = np.asarray(T[s:s + 400], np.float32)
    x[x == -32768] = np.nan
    x /= 10000
    MU[s:s + 400], SD[s:s + 400] = np.nanmean(x, (3, 4)), np.nanstd(x, (3, 4))
IND = ["NDVI", "NBR", "BSI"]
jv = claves.index("preV")
F_prev = np.concatenate([MU[:, jv], SD[:, jv]], 1)
N_prev = [f"preV {i} media" for i in IND] + [f"preV {i} desv" for i in IND]
F_9 = np.concatenate([MU.reshape(len(idx), -1), SD.reshape(len(idx), -1)], 1)
N_9 = [f"{c} {i} media" for c in claves for i in IND] + [f"{c} {i} desv" for c in claves for i in IND]
todas9 = valido.all(1) & np.isfinite(F_9).all(1)

filas = []


def fila(analisis, nombre, subset, m_val, m_test, s_val, s_test, extra=None):
    av = roc_auc_score(y[m_val], s_val)
    at, lo, hi = auc_ic(y[m_test], s_test)
    filas.append(dict(analisis=analisis, rasgo_o_puntaje=nombre, subconjunto=subset,
                      n_pino_test=int(np.sum(y[m_test] == 0)), n_euca_test=int(np.sum(y[m_test] == 1)),
                      auroc_val=round(av, 3), auroc_test=round(at, 3), ic_lo=round(lo, 3), ic_hi=round(hi, 3), **(extra or {})))
    print(f"  {analisis:<14} {nombre:<38} {subset:<14} val {av:.3f} | test {at:.3f} [{lo:.3f}; {hi:.3f}]")


# --- (1) separabilidad: RF vs. mejor indice suelto ---
print("\n(1) Separabilidad pino vs. eucalipto (sanos)")
for nom_f, F, N, extra_m in [("preV (6 rasgos)", F_prev, N_prev, np.isfinite(F_prev).all(1)),
                              ("9 fechas (54 rasgos)", F_9, N_9, todas9)]:
    m = lab & extra_m
    tr, va, te = m & (split == "train"), m & (split == "val"), m & (split == "test")
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=4, random_state=0).fit(F[tr], y[tr])
    fila("RF", nom_f, "sanos", va, te, rf.predict_proba(F[va])[:, 1], rf.predict_proba(F[te])[:, 1])
    # base sin aprendizaje: rasgo suelto con mejor AUROC orientado en val
    av = np.array([roc_auc_score(y[va], F[va, k]) for k in range(F.shape[1])])
    k = int(np.argmax(np.abs(av - 0.5))); sg = 1 if av[k] >= 0.5 else -1
    fila("índice suelto", f"{N[k]} ({'+' if sg > 0 else '−'})", "sanos", va, te, sg * F[va, k], sg * F[te, k])
    imp = pd.Series(rf.feature_importances_, N).sort_values(ascending=False)
    print("     importancias RF:", {k_: round(v, 3) for k_, v in imp.head(5).items()})

# --- (2) puntajes de los detectores entre especies (sanos) ---
print("\n(2) Puntaje de los detectores: AUROC eucalipto vs. pino entre sanos (0,5 = no depende de la especie)")
# MAPA3 guarda "NDVI_una_fecha" ya como −NDVI (valores ~ −0,76)
P_ = {"MemAE una fecha (MAPA3)": M3["MemAE_una_fecha"], "−NDVI una fecha (MAPA3)": M3["NDVI_una_fecha"],
      "cambio T2ns calibrado": M3["cambio_T2ns_calibrado"], "atipicidad KL de referencia": M3["atipicidad_KL_de_referencia"],
      "MemAE media E14 (6 fechas)": np.mean([E14[f"memae_{c}"] for c in claves[3:]], 0),
      "VAE media E14 (6 fechas)": np.mean([E14[f"vae_{c}"] for c in claves[3:]], 0),
      "−NDVI media E14 (6 fechas)": -np.mean([E14[f"ndvi_{c}"] for c in claves[3:]], 0)}
for sub, msub in [("sanos", lab), ("sanos adultos", lab & adulta)]:
    for nom, s in P_.items():
        m = msub & np.isfinite(s)
        fila("detector", nom, sub, m & (split == "val"), m & (split == "test"), s[m & (split == "val")], s[m & (split == "test")])

print("\n    Falsa alarma con los umbrales de MAPA3 (sanos de val + test)")
vt = lab & np.isin(split, ["val", "test"])
for nom, s, u in [("MemAE una fecha", M3["MemAE_una_fecha"], UMB["MemAE una fecha"]),
                  ("−NDVI una fecha", M3["NDVI_una_fecha"], UMB["−NDVI una fecha"]),
                  ("cambio T2ns calibrado", M3["cambio_T2ns_calibrado"], UMB["cambio (T2ns calibrado)"]),
                  ("atipicidad KL", M3["atipicidad_KL_de_referencia"], UMB["atipicidad (KL de referencia)"])]:
    r = {}
    for e in ["pino", "eucalipto"]:
        mm = vt & (especie == e) & np.isfinite(s)
        r[e] = prop_ic(s[mm] > u)
    print(f"  {nom:<24} pino {100 * r['pino'][0]:5.1f} % [{100 * r['pino'][1]:.1f}; {100 * r['pino'][2]:.1f}]   "
          f"eucalipto {100 * r['eucalipto'][0]:5.1f} % [{100 * r['eucalipto'][1]:.1f}; {100 * r['eucalipto'][2]:.1f}]")
    filas.append(dict(analisis="falsa alarma MAPA3", rasgo_o_puntaje=nom, subconjunto="sanos val+test",
                      fa_pino=round(r["pino"][0], 4), fa_pino_lo=round(r["pino"][1], 4), fa_pino_hi=round(r["pino"][2], 4),
                      fa_euca=round(r["eucalipto"][0], 4), fa_euca_lo=round(r["eucalipto"][1], 4), fa_euca_hi=round(r["eucalipto"][2], 4)))

# --- (3) descriptivo: clase DEG y estructura por especie (todos los lugares con especie, no solo sanos) ---
DEG = np.load(os.path.join(RUNS, "mapas", "DEG_clases.npz"))
assert np.array_equal(DEG["idx"], idx)
print("\n(3) Clase DEG (modelo) y estructura por especie, todos los lugares con especie")
for e in ["pino", "eucalipto"]:
    m = especie == e
    c = pd.Series(DEG["clase_modelo"][m]).value_counts(normalize=True)
    deg = c.get("degradado, sin recuperación", 0) + c.get("degradado, en recuperación", 0)
    print(f"  {e:<10} n = {m.sum()}: degradado {100 * deg:.1f} % (sin recuperación {100 * c.get('degradado, sin recuperación', 0):.1f} %), "
          f"joven/recién cosechada {100 * (CAT['plant_joven'][m].sum() / CAT['plantacion'][m].sum()):.1f} %, "
          f"quemado (frac_dnbr >= 0,5) {100 * np.mean(fd[m] >= 0.5):.1f} %")

assert all(0 <= f_.get("auroc_test", 0.5) <= 1 for f_ in filas)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(filas).to_csv(OUT, index=False)
print(f"\nGuardado {OUT}")
