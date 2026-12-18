"""D1c - D1 calibrado contra el propio lugar (sin reentrenar), como T2c con T2.

Para cada par, ademas de la sorpresa del real (previa -> posterior), D1 genera la previa "un ano despues si nada cambia"
(previa -> previa, con la estacion de la previa en las dos fechas) y mide cuan atipica es la propia previa para el modelo.
Puntaje calibrado = log(sorpresa del real) - log(sorpresa de referencia). Objetivo: bajar la falsa alarma del bosque ralo
(pregunta 5 del banco, ideal 0,5) sin perder lo demas. Los puntajes crudos se recalculan con las mismas semillas (control
contra post/runs/D1_banco.csv).

Uso (desde la raiz):  python post/d1c_calibrado.py
"""
import os
import sys

if "XT" not in globals():          # carga el contexto del notebook y las definiciones + modelo de D1, y se re-ejecuta
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from contexto import cargar, cc, POST_DIR
    _ns = cargar([p for p in cc.PLANES["t2c"] if p[0] != "marcador"] + [("defs", 108, ["T_DIF"])])
    _d1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_difusion_cond.py")
    _ns.update(POST_DIR=POST_DIR, MODO="lib", __file__=_d1)
    exec(compile(open(_d1, encoding="utf-8").read(), _d1, "exec"), _ns)
    _ns["__file__"] = os.path.abspath(__file__)
    exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), _ns)
    sys.exit()

PASOS_D1C = 25                                                   # los elegidos en val para D1


class D1Calibrado(D1Banco):
    @torch.no_grad()
    def forward(self, x, x_pre, est):
        clave = self._clave(x, x_pre)
        semilla = abs(hash(clave)) % 2 ** 31
        xa = x_pre[:, :3]
        M = muestrear_d1(self.dif, xa, est, self.k, self.pasos, seed=semilla)          # misma semilla que D1
        mu, e, S = puntajes_muestras(M, x[:, :3])
        M0 = muestrear_d1(self.dif, xa, est[:, [0, 1, 0, 1]], self.k, self.pasos, seed=semilla + 1)
        _, e0, S0 = puntajes_muestras(M0, xa)
        lg = lambda a, b: torch.log(a + 1e-6) - torch.log(b + 1e-6)
        C = {f"{k} (crudo)": v for k, v in S.items()}
        C.update({f"{k} calibrado": lg(S[k], S0[k]) for k in S})
        C.update({"error NBR calibrado": lg(e[:, 1], e0[:, 1]), "error 3 índices calibrado": lg(e.mean(1), e0.mean(1)),
                  "fuera de p5–p95 de referencia (sin cambio)": S0["fuera de p5–p95"]})
        self._cache[clave] = (C, e - e0)
        return torch.cat([mu, x_pre[:, 3:4]], 1), None, None


t0 = time.time()
run_dir = RUN_DIR
RUN_DIR = POST_DIR
try:
    RES, TAB, SON = correr_banco("D1c", {"D1c": D1Calibrado(DIF_D1, 8, PASOS_D1C)})
finally:
    RUN_DIR = run_dir
cp5 = pd.read_csv(os.path.join(run_dir, "CP5_banco.csv"))
d1 = pd.read_csv(os.path.join(POST_DIR, "D1_banco.csv"))
m_ = cp5.merge(RES, on=["pregunta", "puntaje"], suffixes=("_cp5", "_d1c"))
print(f"Control bases: {len(m_)} filas de CP5 repetidas; diferencia maxima {np.nanmax(np.abs(m_.auroc_cp5 - m_.auroc_d1c)):.2e}")
crudo = RES[RES.puntaje.str.endswith("(crudo)")].assign(puntaje=lambda t: t.puntaje.str.replace(" (crudo)", "").str.replace("D1c:", "D1 difusión cond.:"))
m2 = d1.merge(crudo, on=["pregunta", "puntaje"], suffixes=("_d1", "_d1c"))
print(f"Control D1 crudo: {len(m2)} filas; diferencia maxima {np.nanmax(np.abs(m2.auroc_d1 - m2.auroc_d1c)):.3f} "
      "(misma semilla; la GPU no es determinista)")
comp = pd.concat([cp5[cp5.puntaje.str.startswith(("T2ns calibrado", "Base: caída de NDVI corregida", "Base: forma del cambio"))],
                  d1[d1.puntaje.str.startswith("D1")], RES[RES.puntaje.str.startswith("D1c") & ~RES.puntaje.str.endswith("(crudo)")]])
tab = comp.pivot_table(index="puntaje", columns="pregunta", values="auroc", sort=False)
ses_ = [c for c in tab.columns if c.startswith("3.")]
tab.insert(2, "3. peor |sesgo − 0,5|", (tab[ses_] - 0.5).abs().max(axis=1))
tab = tab.drop(columns=ses_)
tab.to_csv(os.path.join(POST_DIR, "D1c_vs_T2ns.csv"))
print("D1c (calibrado) contra D1 crudo, T2ns calibrado y las mejores bases:")
display(tab.round(3))
print(f"D1c listo en {(time.time() - t0) / 60:.1f} min")
