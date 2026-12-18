"""Carga funciones y datos de pipeline_vae_pino.ipynb (solo lectura) para los experimentos post-proyecto.

Usa los mismos pasos que scripts/correr_celdas.py ("todo" / "defs"), pero nunca escribe en el notebook entregado.
Correr desde la raiz del proyecto: el notebook usa rutas relativas.
"""
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "scripts")
import correr_celdas as cc  # noqa: E402

POST_DIR = os.path.join("post", "runs")
os.makedirs(POST_DIR, exist_ok=True)


def cargar(pasos):
    celdas = json.load(open(cc.NB, encoding="utf-8"))["cells"]

    def display(x):
        print(x.to_string() if hasattr(x, "to_string") else x)

    ns = {"__name__": "__main__", "display": display, "RES": {}, "HIST": {}}
    plt.show = lambda *a, **k: plt.close("all")
    t0 = time.time()
    for paso in pasos:
        assert paso[0] in ("todo", "defs"), "aqui solo se cargan celdas, no se guardan salidas"
        if isinstance(paso[1], str):
            idx = [i for i, c in enumerate(celdas) if c["cell_type"] == "code" and "".join(c["source"]).startswith(paso[1])]
            assert len(idx) == 1, f"{paso[1]!r} coincide con {len(idx)} celdas"
            i = idx[0]
        else:
            i = paso[1]
        src = "".join(celdas[i]["source"])
        arbol = cc.solo_defs(src, paso[2]) if paso[0] == "defs" else src
        exec(compile(arbol, f"<celda {i}>", "exec"), ns)
    print(f"Contexto del notebook cargado en {(time.time() - t0) / 60:.1f} min")
    return ns
