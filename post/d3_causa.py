"""D3 - Capa de causa con D1 en el protocolo de CAUSA (sin reentrenar).

Se ejecuta la celda "# CAUSA - Capa de causa con" del notebook tal cual (pares otono -> otono de un anio 2022-23 a
2025-26, solo lugares con cambio segun T2ns calibrado, seleccion en train + val, reporte en test), agregando a sus
candidatos tres puntajes crudos de D1 (fuera de p5-p95, |z| NBR, error NBR vs. esperado). Unico cambio: los candidatos.
Control: las filas de los candidatos originales deben salir iguales a runs/CAUSA_validacion.csv.

Uso (desde la raiz):  python post/d3_causa.py
"""
import os
import sys

if "XT" not in globals():          # carga el contexto del notebook y las definiciones + modelo de D1, y se re-ejecuta
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from contexto import cargar, cc, POST_DIR
    _ns = cargar([p for p in cc.PLANES["causa"] if p[0] != "marcador"] + [("defs", 108, ["T_DIF"])])
    _d1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_difusion_cond.py")
    _ns.update(POST_DIR=POST_DIR, MODO="lib", __file__=_d1)
    exec(compile(open(_d1, encoding="utf-8").read(), _d1, "exec"), _ns)
    _ns["__file__"] = os.path.abspath(__file__)
    exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), _ns)
    sys.exit()

D1_CAND = ["D1: fuera de p5–p95", "D1: |z| NBR", "D1: error NBR vs. esperado"]


@torch.no_grad()
def puntajes_d1_par(a, b, sel, bs=128):
    ja, jb = CLAVES_T.index(a), CLAVES_T.index(b)
    out = {k: [] for k in D1_CAND}
    for s in range(0, len(sel), bs):
        idx = sel[s:s + bs]
        xa, xb = norm_t(x4_t(a, idx))[:, :3], norm_t(x4_t(b, idx))[:, :3]
        M = muestrear_d1(DIF_D1, xa, est_t(np.full(len(idx), ja), np.full(len(idx), jb)), 8, 25, seed=s)
        _, e, S = puntajes_muestras(M, xb)
        for k, v in zip(D1_CAND, (S["fuera de p5–p95"], S["|z| NBR"], e[:, 1])):
            out[k].append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


t0_d3 = time.time()
celdas = json.load(open(cc.NB if "cc" in globals() else "pipeline_vae_pino.ipynb", encoding="utf-8"))["cells"]
src = next("".join(c["source"]) for c in celdas if c["cell_type"] == "code"
           and "".join(c["source"]).startswith("# CAUSA - Capa de causa con"))
cambios = [("    cambio = extra_cp(CAL_NS", "    S.update(puntajes_d1_par(a, b, sel))\n    cambio = extra_cp(CAL_NS"),
           ("CAND = [", "CAND = D1_CAND + ["),
           ('os.path.join(RUN_DIR, "CAUSA_validacion.csv")', 'os.path.join(POST_DIR, "D3_causa_validacion.csv")')]
for viejo, nuevo in cambios:
    assert src.count(viejo) == 1, viejo
    src = src.replace(viejo, nuevo)
exec(compile(src, "<celda CAUSA + D1>", "exec"), globals())

orig = pd.read_csv(os.path.join(RUN_DIR, "CAUSA_validacion.csv"))
m_ = orig.merge(CAUSA_RES, on=["conjunto", "puntaje"], suffixes=("_orig", "_d3"))
sin_sonda = ~m_.puntaje.str.startswith("sonda")
print(f"Control: {int(sin_sonda.sum())} filas originales sin sonda; diferencia maxima AUROC test "
      f"{np.abs(m_.auroc_test_orig - m_.auroc_test_d3)[sin_sonda].max():.2e} (sonda: "
      f"{np.abs(m_.auroc_test_orig - m_.auroc_test_d3)[~sin_sonda].max():.3f}, GPU)")
print("Causa en test (incendio = 1), solo lugares con cambio:")
display(CAUSA_RES[["conjunto", "puntaje", "direccion", "auroc_seleccion", "auroc_test", "ic_lo", "ic_hi",
                   "incendio_test_como_fuego", "tala_test_como_fuego", "n_test_inc", "n_test_tala"]].round(3))
print(f"D3 listo en {(time.time() - t0_d3) / 60:.1f} min")
