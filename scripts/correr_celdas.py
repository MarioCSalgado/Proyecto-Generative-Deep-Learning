"""Ejecuta solo algunas celdas de pipeline_vae_pino.ipynb en un proceso de Python, sin Jupyter.

Sirve para no cargar el notebook completo en un kernel (con 16 GB de RAM se cayo dos veces). Cada plan dice que
celdas correr y como:
  ("todo", i)            la celda i completa
  ("defs", i, nombres)   de la celda i solo los import, las funciones y clases, y las asignaciones a `nombres`
                         (i tambien puede ser el texto inicial de la celda: los indices cambian al insertar celdas)
  ("marcador", texto)    todas las celdas de codigo que empiezan con `texto`; sus salidas (texto y figuras)
                         se guardan en el notebook, para que queden visibles sin volver a correrlo entero
  ("ejecutar", texto)    como "marcador", pero sin guardar las salidas: sirve para entrenar en segundo plano
                         mientras se edita el notebook (p. ej. B2, ~2 h)

Uso (desde la carpeta del proyecto):   python scripts/correr_celdas.py c1
No lo ejecutes con el notebook abierto y con cambios sin guardar en Jupyter: al final se reescribe el archivo.
"""
import ast
import base64
import io
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NB = "pipeline_vae_pino.ipynb"
# Contexto comun para las secciones 8c-8f: config, parches, entrenar, modelos de 7f, datos de E13 (y sus clases),
# exclusion de E13b, detector final, extractor y Frechet de 8b, utilidades de 8b y los ejemplos de 7d
BASE_8 = [("todo", 2), ("todo", 10), ("todo", 13), ("defs", 15, []), ("todo", 17), ("todo", 37), ("todo", 51),
          ("defs", 52, ["fd", "fr", "mp", "SANO_ET", "SIN_FUEGO_PREVIO", "PERDIDA_21_22", "CLASES_E13"]),
          ("defs", 56, ["EXCLUIR_TRAIN"]), ("defs", 64, ["MODELO_FINAL"]), ("todo", 67), ("defs", 69, ["MODELOS_REC"]),
          ("defs", 33, ["y_d", "i_ts", "i_tq", "rng_", "EJ_REC"])]
PLANES = {
    "c1": BASE_8 + [("marcador", "# C1 -")],                                   # 8c: progresion por epoca
    "c2": BASE_8 + [("marcador", "# C1 -"), ("marcador", "# C2 -")],           # 8d: precision/recall, memoria
    "a1": BASE_8 + [("marcador", "# A1 -")],                                   # 8e: severidad
    "a2": BASE_8 + [("marcador", "# A1 -"), ("marcador", "# A2 -")],           # 8f: mapas (usa los puntajes de A1)
    "8cf": BASE_8 + [("marcador", m) for m in ("# C1 -", "# C2 -", "# A1 -", "# A2 -")],   # todo 8c-8f
    "a3": BASE_8 + [("marcador", m) for m in ("# A1 -", "# A2 -", "# A3 -", "# A6 -")],   # 8g-8h: E14 y prioridad
    "8ch": BASE_8 + [("marcador", m) for m in ("# C1 -", "# C2 -", "# A1 -", "# A2 -", "# A3 -", "# A6 -")],  # todo 8c-8h
    # 8c-8h y las figuras de la presentacion final con letra grande (entregas/final/presentacion/figuras)
    "ppt": BASE_8 + [("marcador", m) for m in ("# C1 -", "# C2 -", "# A1 -", "# A2 -", "# A3 -", "# A6 -", "# PPT final -")],
    # Cierre generativo: B3 (prior transformer sobre los codigos del VQ-VAE) y B2 (difusion con sanacion). Usan las metricas de C2.
    "b3": BASE_8 + [("defs", 79, []), ("marcador", "# B3 -")],
    "b2_entrenar": BASE_8[:5] + [("defs", 67, []), ("ejecutar", "# B2 - Entrenamiento")],     # solo entrena, sin tocar el notebook
    "b2": BASE_8 + [("defs", 79, []), ("marcador", "# B2 -")],
    # 8k, modelo temporal. T0: datos en 9 fechas (temporal_X.npy) y linea base sin entrenar. Usa de A1 los parches post
    # y los modelos (sin calcular sus puntajes) y de A3 normalizar_x / error_nbr_x y la carpeta de E14
    "t0": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                    ("defs", 94, ["E14_DIR"]), ("marcador", "# T0 -")],
    # T1: MemAE condicional (contexto previo + estacion) y su control T1c. Datos de T0 (celda 114) y sus funciones (115)
    "t1": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                    ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("marcador", "# T1 -")],
    # CP1: banco de comparacion comun (checkpoint antes de T2). Usa T1 (modelos reutilizados) y la sonda de E13 (celda 53)
    "cp": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                    ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                    ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                    ("defs", 53, []), ("marcador", "# CP -")],
    # T2: CVAE temporal (prior condicional + KL); entrena y evalua con el banco CP (CP2). Funciones del banco: celda 124
    "t2": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                    ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                    ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                    ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                    ("marcador", "# T2 -")],
    # Contrafactuales de T2 (reutiliza el modelo; no corre el banco)
    "t2cf": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                      ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                      ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                      ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                      ("marcador", "# T2 - Contrafactuales")],
    # REC: recuperacion 2024-26 con T2 (reutiliza el modelo; funciones del banco en 124)
    "rec": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                     ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                     ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                     ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                     ("marcador", "# REC -")],
    # T2s: 5 semillas de T2 en el banco CP (entrena las semillas 1-4; ~4 min cada una + ~6 min de banco cada una)
    "t2s": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                     ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                     ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                     ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                     ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("marcador", "# T2s -")],
    # T2c: KL calibrada por lugar (sin reentrenar), banco CP3; FORMA: descriptores espaciales del cambio
    "t2c": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                     ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                     ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                     ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                     ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("marcador", "# T2c -")],
    # T3: CVAE con 3 fechas de contexto; calidad del futuro esperado y banco CP4 (usa T2 y la clase T2Calibrado de T2c)
    "t3": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                    ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                    ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                    ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                    ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("marcador", "# T3 -")],
    # A6b: prioridad de restauracion con la recuperacion desde antes del fuego (T2c y caidas); MAPA_DIR viene de A2
    "a6b": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                     ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                     ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                     ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                     ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("marcador", "# A6b -")],
    "mapa3": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                       ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]),
                       ("marcador", "# MAPA3 -")],
    # T2ns: T2 sin el canal de pendiente; sesgo por pendiente en A6b (5 semillas de T2) y banco CP5
    "t2ns": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                      ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                      ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                      ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                      ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("marcador", "# T2ns -")],
    # LIMPIO: sanos estables sin caidas bruscas no etiquetadas; reentrena T2 y T2ns y corre el banco limpio
    "limpio": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                        ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                        ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                        ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                        ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []),
                        ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("marcador", "# LIMPIO -")],
    "t2nsp": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                       ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("marcador", "# T2nsP -")],
    # CAUSA: capa de causa con talas 2022-2025 (seleccion train + val, reporte test)
    "causa": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                       ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("defs", 144, ["NOM_F"]),
                       ("marcador", "# CAUSA -")],
    "mapa3s": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                       ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("defs", 144, ["NOM_F"]),
                       ("marcador", "# CAUSA - Capa"), ("marcador", "# MAPA3s -")],
    # FALSA: rasgos de los sanos marcados con cambio en MAPA3 (usa runs/mapas/MAPA3_capas.npz; no corre modelos)
    "falsa": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("marcador", "# FALSA -")],
    # LIMPIO2: semillas 1 y 2 de T2ns (original y limpio) y de T2 (original y limpio) en el banco limpio (~45 min)
    "limpio2": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                         ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                         ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                         ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 125, []),
                         ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []),
                         ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("defs", "# LIMPIO -", []),
                         ("marcador", "# LIMPIO2 -")],
    # LIMPIOe (eventos no registrados: series, forma, causa) y LIMPIOs (sensibilidad de la regla); sin entrenar
    "limpioe": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                         ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                         ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                         ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]),
                         ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]), ("defs", 144, ["NOM_F"]),
                         ("todo", "# CAUSA - Capa"), ("defs", "# LIMPIO2 -", []),
                         ("marcador", "# LIMPIOe -"), ("marcador", "# LIMPIOs -")],
    # FOCOS: focos de calor FIRMS como arbitro de la causa (eventos no registrados y capas del mapa); sin modelos
    "focos": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", "# LIMPIO2 -", []), ("marcador", "# FOCOS -")],
    # DEG: mapa de degradacion estilo ODS 15.3.1 (cobertura otono 2022 -> otono 2026 con T2ns calibrado + productividad)
    "deg": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                     ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                     ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                     ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                     ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]),
                     ("defs", "# LIMPIO2 -", []), ("marcador", "# DEG -")],
    # RUSLE: riesgo de erosion (A = R K LS C P) cruzado con DEG; sin modelos (usa runs/mapas/DEG_clases.npz)
    "rusle": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", "# LIMPIO2 -", []), ("marcador", "# RUSLE -")],
    # ZONA2: segunda zona (Araucania) con modelos, normalizacion y umbrales de la piloto congelados
    "zona2": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                       ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("defs", 140, []), ("defs", "# T2ns - T2 sin", ["M_T2NS", "J_T2NS"]),
                       ("defs", "# LIMPIO2 -", []), ("marcador", "# ZONA2 -")],
    # PPT final2: mapa de degradacion de las dos zonas y real vs. generado para la presentacion (sin modelos)
    "ppt2": [("todo", 2), ("marcador", "# PPT final2 -")],
    # TIPO: resultados por tipo de bosque (MapBiomas Chile 2022; control Natural Forests 2020); sin modelos
    "tipo": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                      ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                      ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                      ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]), ("defs", "# LIMPIO2 -", []), ("marcador", "# TIPO -")],
    "forma": BASE_8 + [("defs", 84, ["IP_ALL", "M_VAE_A", "ST_VAE_A", "M_FIN_A", "ST_FIN_A", "_"]),
                       ("defs", 94, ["E14_DIR"]), ("todo", 114), ("defs", 115, []), ("todo", 119),
                       ("defs", 120, ["TALA_T_AMPLIA", "T0_SEL", "MED_TR", "CORR_T", "nom_e", "SESGOS_T1"]),
                       ("defs", 53, []), ("defs", 124, ["PAR_INC_OO", "PAR_TALA_OO"]),
                       ("defs", 128, ["M_T2", "J_T2", "MODELOS_T2"]), ("marcador", "# FORMA -")],
}


def solo_defs(src, nombres):
    arbol = ast.parse(src)

    def sirve(n):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            return True
        if isinstance(n, ast.Assign):
            for t in n.targets:
                base = t.value if isinstance(t, ast.Subscript) else t
                ids = [e.id for e in (base.elts if isinstance(base, ast.Tuple) else [base]) if isinstance(e, ast.Name)]
                if ids and all(i in nombres for i in ids):
                    return True
        return False

    arbol.body = [n for n in arbol.body if sirve(n)]
    return arbol


class Captura:
    """Junta lo que imprime una celda y sus figuras, en orden, con el formato de salidas de Jupyter."""

    def __init__(self):
        self.salidas, self.buf = [], io.StringIO()

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.write(s)

    def flush(self):
        sys.__stdout__.flush()

    def cortar(self):
        txt = self.buf.getvalue()
        if txt:
            self.salidas.append({"name": "stdout", "output_type": "stream", "text": txt.splitlines(keepends=True)})
        self.buf = io.StringIO()

    def figura(self):
        self.cortar()
        for num in plt.get_fignums():
            b = io.BytesIO()
            plt.figure(num).savefig(b, format="png", dpi=72, bbox_inches="tight")
            self.salidas.append({"data": {"image/png": base64.b64encode(b.getvalue()).decode("ascii"),
                                          "text/plain": ["<Figure>"]}, "metadata": {}, "output_type": "display_data"})
        plt.close("all")


def main(plan):
    celdas = json.load(open(NB, encoding="utf-8"))["cells"]

    def display(x):
        print(x.to_string() if hasattr(x, "to_string") else x)

    ns = {"__name__": "__main__", "display": display, "RES": {}, "HIST": {}}
    plt.show = lambda *a, **k: plt.close("all")
    salidas = {}
    t_total = time.time()
    for paso in PLANES[plan]:
        if paso[0] in ("marcador", "ejecutar"):
            idx = [i for i, c in enumerate(celdas) if c["cell_type"] == "code" and "".join(c["source"]).startswith(paso[1])]
        elif isinstance(paso[1], str):        # ("defs" | "todo", "texto inicial", ...): la celda de codigo que empieza asi
            idx = [i for i, c in enumerate(celdas) if c["cell_type"] == "code" and "".join(c["source"]).startswith(paso[1])]
            assert len(idx) == 1, f"{paso[1]!r} coincide con {len(idx)} celdas"
        else:
            idx = [paso[1]]
        for i in idx:
            src = "".join(celdas[i]["source"])
            assert celdas[i]["cell_type"] == "code", f"la celda {i} no es de codigo"
            t0 = time.time()
            print(f"\n===== celda {i} ({paso[0]}) =====", flush=True)
            if paso[0] == "defs":
                exec(compile(solo_defs(src, paso[2]), f"<celda {i}>", "exec"), ns)
            elif paso[0] in ("todo", "ejecutar"):
                exec(compile(src, f"<celda {i}>", "exec"), ns)
            else:
                cap = Captura()
                plt.show = lambda *a, **k: cap.figura()
                viejo, sys.stdout = sys.stdout, cap
                try:
                    exec(compile(src, f"<celda {i}>", "exec"), ns)
                finally:
                    sys.stdout = viejo
                    plt.show = lambda *a, **k: plt.close("all")
                cap.cortar()
                salidas[i] = cap.salidas
            print(f"----- celda {i}: {time.time() - t0:.0f} s", flush=True)

    if salidas:
        # Se vuelve a leer el archivo justo antes de escribir y se reemplazan solo las salidas de esas celdas
        raw = open(NB, "rb").read()
        nb = json.loads(raw.decode("utf-8"))
        for i, outs in salidas.items():
            assert "".join(nb["cells"][i]["source"]) == "".join(celdas[i]["source"]), f"la celda {i} cambio mientras corria"
            nb["cells"][i]["outputs"] = outs
        b = io.StringIO()
        json.dump(nb, b, ensure_ascii=False, indent=1)
        crlf = b"\r\n" in raw[:200]
        txt = b.getvalue() + "\n"
        open(NB, "wb").write((txt.replace("\n", "\r\n") if crlf else txt).encode("utf-8"))
        print(f"\nSalidas guardadas en el notebook: celdas {sorted(salidas)}")
    print(f"Plan '{plan}' listo en {(time.time() - t_total) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1])
