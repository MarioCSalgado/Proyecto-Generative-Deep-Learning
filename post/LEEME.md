# Post-proyecto: mejoras generativas (desde el 13-dic)

## Para retomar (handoff del 17-dic)
- **Leer primero:** la sección "Actualización del 17-dic (leer primero)" al inicio de
  `privado/reports/Estado del arte degradación forestal.md`. Reúne lo nuevo (otros idiomas, CONAF, E16) y el plan de
  6 pasos que reemplaza los órdenes anteriores. Mañana hay que decidir con el usuario por cuál paso empezar; el primero
  propuesto es rotación vs. degradación.
- **Rama de trabajo:** `post-proyecto`, local y en GitHub. `main` está igual al remoto (`2a8282c`).
- **Hecho hasta el 17-dic:** D1, D2, D1c y D3 (línea de difusión cerrada el 14-dic). El 17-dic, además:
  - **Revisión bibliográfica** en dos informes locales, no se suben:
    - `privado/reports/Estado del arte degradación forestal.md`: inglés y español.
    - `privado/reports/Fuentes en otros idiomas degradación forestal.md`: 12 idiomas.
    - Las notas de cada búsqueda están en `privado/research_notes/`.
  - **Datos de CONAF descargados** en `data/raw/conaf/` (~7 GB, fuera de git). Se bajan sin registro desde SIMEF / IDE Minagri; el origen está en `FUENTES.txt`.
    - Catastro 2024 de las regiones 08, 09 y 16, con especie de la plantación y estructura.
    - Cambio de uso de la tierra (CUT) 2001–2023.
    - Incendios por temporada 2010–2025.
  - **La CUT no registra cosecha ni incendio.** Solo anota cambios permanentes de uso (REDD+), y desde 2013 la estructura de las plantaciones está congelada. En las comunas quemadas, la pérdida 21→23 fue de 0,0–0,2 %. No sirve como trayectoria de rotación.
  - **Catastro cruzado con los lugares** (`scripts/conaf_catastro_parche.py`):
    - salidas: `data/processed/conaf_catastro_parche.npz` (piloto) y `data/processed/zona2/conaf_catastro_lugar.npz`;
    - Spearman con la plantación de MapBiomas: 0,69 y 0,83;
    - la estructura se actualizó solo en parte después del fuego: 46 % de plantación "joven" en lugares quemados frente a 25 % en sanos.
  - **E16 hecho** (sección de abajo): la especie no justifica una máscara solo de pino, pero el eucalipto sano tiene 2 a 6 veces más falsa alarma.
- **Próximos pasos propuestos** (sin decidir con el usuario; detalle en la sección "Cómo cambia el plan" del informe de otros idiomas):
  1. **Rotación vs. degradación** en la plantación que DEG marca como degradada. Usar reglas publicadas sobre la propia serie: replantación en 1–3 años (Guangxi: NDVI ≥ 0,7 uno y dos años después), y el dataset de edad Wang 2026 (ESSD, Zenodo 10.5281/zenodo.22030377). La CUT no sirve. Cruzar ahí también los 115 de LIMPIO.
  2. **Placebo de D1 en sanos** antes de medir recuperación: D1 condicionado en 2022 de la misma estación, contra tres bases (climatología del sitio, vecinos sanos del mismo tipo y especie, cuantiles de NDVI). Si D1 no gana, la recuperación se mide con la base.
  3. **Umbral por especie** elegido en val, para bajar la falsa alarma del eucalipto (E16).
  4. **En paralelo, sin GPU:**
     - FOCOS v2 con los parámetros de Krylov 2014 (3 años, 4 km, 500 m) más la FRP;
     - sonda de causa con embeddings AlphaEarth.
  5. **D1c en zona 2**, partiendo por diagnosticar los bordes. **Dashboard al final.**
- **Pendientes de verificar:**
  - las cifras marcadas † en los informes;
  - la fecha de actualización de cada polígono del catastro;
  - no se bajaron los perímetros de Copernicus EMS (EMSR647 y EMSR859) ni OPERA DIST-ANN.
- **Entorno:** geopandas 1.2.1 instalado el 17-dic. El dbf del catastro se lee con `encoding="utf-8"`, porque no trae `.cpg`.
- **Plantilla para un script nuevo con modelos:** copiar el arranque de `post/d1c_calibrado.py`. Para scripts sin modelos, como `post/e16_especie.py`, basta con leer los `.npz` de `data/processed/` y `runs/mapas/`.
  - Lanzar con `Start-Process` y la salida a `post/runs/*.log`, con `PYTHONUNBUFFERED=1`.
  - Vigilar el PID con Monitor.
- **Tiempos de referencia:** el banco CP con D1 tarda ~1 h (D1c ~2 h). K = 8 y 25 pasos.
- **Antes de correr modelos:** cerrar Docker Desktop y Chrome, porque con ellos abiertos falta RAM.
- **Git:** el trabajo posterior al proyecto está en la rama `post-proyecto` de GitHub. `main` y los tags de entrega no se tocaron. El notebook entregado no cambió. Los pesos `.pt` y los GeoTIFF de `post/runs/mapas/` no se suben.

Trabajo local, fuera de la entrega. El notebook `pipeline_vae_pino.ipynb` solo se lee (`post/contexto.py` carga sus celdas
con los pasos de `scripts/correr_celdas.py`, sin escribir en él). El VAE/MemAE y T2/T2ns quedan como base. Todo se compara
con el banco CP y las bases sin aprendizaje.

Correr desde la raíz, con `PYTHONIOENCODING=utf-8`. RAM: con Chrome y Docker abiertos el proceso se cortó por memoria;
cerrarlos antes. La salida a archivo se escribe al final (stdout en bloques).

## E16 – Pino vs. eucalipto con la especie del catastro CONAF (`post/e16_especie.py`, 17-dic, ~1 min, sin reentrenar)

**Datos de entrada:**
- Etiquetas: catastro CONAF 2024 (`data/processed/conaf_catastro_parche.npz`, de `scripts/conaf_catastro_parche.py`). Un lugar es pino si el pino cubre ≥ 0,5 del parche y el eucalipto < 0,1; eucalipto al revés. Criterio fijado antes de mirar.
- Sanos, con criterio externo: frac_dnbr y frac_ref < 0,05; Hansen 2017–25 < 0,05; sin fuego 2021–22 ni posterior a 2023.
- Muestra: 579 pinos y 315 eucaliptos sanos. En test: 101 y 59.

**Resultados** (salida en `post/runs/E16_especie.csv` y `E16.log`):

1. **Separabilidad** con RF sobre índices; los tif no traen bandas B2–B12.

   | Rasgos | Test | Val |
   |---|---|---|
   | preV (6 rasgos) | 0,788 [0,714; 0,858] | 0,648 |
   | 9 fechas (54 rasgos) | 0,834 [0,769; 0,894] | 0,606 |
   | −NDVI medio de preV (base sin aprendizaje) | 0,768 | — |

   El RF sobre preV y la base dan "parecidas". No llega al 0,85 del plan. Val y test difieren mucho porque val tiene solo 39 eucaliptos.

2. **Puntaje del detector según la especie** (AUROC, eucalipto como positivo, test):

   | Puntaje | AUROC test |
   |---|---|
   | MemAE una fecha | 0,627 [0,530; 0,718] |
   | T2ns calibrado | 0,658 (val 0,464) |
   | KL | 0,642 |
   | MemAE de E14 (media de 6 fechas) | 0,520 |
   | VAE de E14 (media de 6 fechas) | 0,584 |
   | **−NDVI una fecha (base)** | **0,785 [0,713; 0,853]** |

   Los modelos dependen de la especie menos que el índice.

3. **Falsa alarma en sanos** con los umbrales de MAPA3 (val + test):

   | Capa | Pino | Eucalipto |
   |---|---|---|
   | MemAE | 5,4 % [2,4; 8,8] | 14,3 % [8,2; 21,4] |
   | −NDVI | 3,4 % | 20,4 % |
   | KL | 3,4 % | 14,3 % |
   | T2ns | 8,3 % | 13,3 % (IC se solapan) |

   El eucalipto sano se marca 2 a 6 veces más.

4. **Descriptivo de DEG** (todos los lugares con especie, no solo sanos):

   | | Pino | Eucalipto |
   |---|---|---|
   | Degradado | 34,7 % | 15,6 % |
   | Degradado sin recuperación | 25,5 % | 9,0 % |
   | Quemado (frac_dnbr ≥ 0,5) | 13,9 % | 29,4 % |

   El eucalipto se quemó más pero quedó menos degradado. Esto calza con el rebrote del eucalipto frente a la muerte del pino, pero no se controló por cosecha ni por ubicación.

**Decisión con la regla del plan:** no se cumple ninguno de los dos extremos. El RF queda en 0,83 (< 0,85) y los detectores entre 0,52 y 0,66: ni ≥ 0,65 de forma estable ni ≈ 0,5.
- Se mantiene el marco "toda la cubierta arbórea"; no se hace una máscara solo de pino.
- La especie sí importa para la falsa alarma de las capas de una fecha.
- Siguiente experimento posible (un cambio): umbral por especie elegido en val.

## D1 – Difusión condicional como contrafactual (`post/d1_difusion_cond.py entrenar|evaluar`)
- **Modelo:** UNet de B2b (v, ᾱ_T = 0, coseno, EMA; 12,8 M parámetros).
  - Genera los 3 índices de la fecha posterior.
  - Recibe la fecha previa (3 índices, sin pendiente) y la estación.
- **Datos:** pares de sanos estables de train de T2.
- **Entrenamiento:** 100 épocas, 72 min; la mejor es la última (perdida val 0,124, seguía bajando).
- **Muestreo:** ancestral con 25 pasos (elegido en val frente a 50) y K = 8.
- **Calidad del futuro esperado** (`D1_calidad_condicional.csv`, sanos estables de val; error):
  - D1 les gana a T2 y T3 en los 6 pares, y a copiar la previa en 5 de 6.
  - Ejemplo, verano 24-25 → otoño 25: 0,184 frente a 0,396 (copiar) y 0,509 (T2).
  - En verano 22-23 → otoño 23 empata con la persistencia estacional (0,116 frente a 0,113).
  - Cobertura p5–p95: 0,51–0,62, contra una nominal de 0,71 (muestra propia). Es algo sobreconfiada; T2 tenía 0,50–0,58.
- **Banco** (`D1_banco.csv`, `D1_sondas.csv`, `D1_vs_T2ns.csv`; las 100 filas de CP5 salen idénticas):
  - **Incendio:** 0,999 ≈ base 0,999.
  - **Tala:** 0,92–0,93 ≈ T2ns cal. 0,93 (base 0,87).
  - **Peor sesgo:** 0,054–0,094, el más bajo (T2ns 0,09; base 0,088).
  - **Causa a igual magnitud:**
    - "fuera de p5–p95" 0,892 [0,869; 0,914], muy por encima de T2ns (0,63–0,79) pero por debajo de la forma del cambio, 0,947;
    - sin emparejar 0,948 ≈ forma 0,941;
    - sonda índices + D1 0,982 frente a índices 0,970.
  - **Falsa alarma por bosque ralo:** 0,65–0,82, peor que la KL calibrada de T2ns (0,467; ideal 0,5).
  - **Incendio vs. ralo:** 0,89–0,96 (T2ns cal. 0,991).
- **Figura** `post/figs/D1_contrafactuales.png`:
  - futuros nítidos, a diferencia de T2, que los daba borrosos;
  - "real − esperado" recorta el área dañada (rectángulo de la tala, manchas del incendio);
  - la incertidumbre se concentra en los bordes del bosque ralo.
## D1c – D1 calibrado contra el propio lugar (`post/d1c_calibrado.py`, 111 min, sin reentrenar)
- **Método:**
  - Como T2c: puntaje = log(sorpresa del real, previa → posterior) − log(sorpresa de la previa generada desde sí misma,
    con la estación de la previa).
  - Los puntajes crudos se recalculan con las mismas semillas.
  - Controles: diferencia de 0,000 con `D1_banco.csv` y filas de CP5 idénticas.
- **Resultados** (`D1c_banco.csv`, `D1c_vs_T2ns.csv`):
  - **El mejor calibrado, |z| NBR calibrado:** incendio 0,992, tala 0,887, peor sesgo 0,059, causa 0,716, ralo 0,432
    [0,336; 0,524], incendio vs. ralo 0,983.
  - **Frente a T2ns con KL calibrada** (0,996 / 0,931 / 0,091 / 0,629 / 0,467 / 0,991): mejor en causa (+0,09) y sesgo,
    peor en tala (−0,044) y parecido en lo demás.
  - **Calibrar arregla el ralo** (0,65–0,82 → 0,41–0,43; el IC incluye 0,5) y el incendio vs. ralo (→ 0,98–0,995).
  - **Pero se pierde la causa del crudo:** "fuera de p5–p95" baja de 0,892 a 0,614 al calibrarlo, y además sobrecorrige
    el ralo (0,314).
  - Es el mismo trade-off que T2 → T2c.
- **Conclusión:** ningún puntaje de D1 gana en todo. Para un mapa:
  - cambio = D1c |z| NBR calibrado (sin falsa alarma por ralo);
  - causa = D1 crudo "fuera de p5–p95" (0,892 sin etiquetas).

  Es el esquema de MAPA3, con D1 en lugar de T2ns/T2.

## D3 – Causa de D1 en el protocolo CAUSA (`post/d3_causa.py`, 14 min, sin reentrenar)
- **Método:**
  - La celda CAUSA del notebook tal cual, con 3 candidatos crudos de D1 agregados.
  - Control: las 10 filas originales sin sonda salen idénticas (diferencia 1e-16).
  - Salida: `D3_causa_validacion.csv`.
- **Par del mapa 2022-23:**
  - D1 "fuera de p5–p95": test 0,994 [0,984; 1,000] (0 % de las talas como fuego), frente a T2 error NBR 0,985.
    Son parecidas y solo hay 13 talas de test.
  - En la selección (train + val), D1 queda en 0,938, por debajo de T2 (0,972) y del MemAE (0,965). **Con la regla del
    proyecto, D1 no se elige.**
- **Todos los pares:** D1 queda en 0,836–0,910 en test, frente a T2 0,942 y el MemAE de una fecha 0,956.
- **Con etiquetas**, la sonda supervisada da 0,999–1,000: la causa con etiquetas está saturada.
- **Conclusión:**
  - La ventaja de D1 en la causa (0,892 en la pregunta 4 del banco, incendio vs. tala a igual magnitud) no se traslada
    al protocolo del mapa.
  - El error NBR de T2 sigue siendo la mejor causa sin etiquetas.
  - **Se cierra la línea de difusión.**
  - Lo que deja D1:
    - el mejor generador condicional (futuros nítidos, menor error que T2/T3);
    - una capa de cambio calibrada sin falsa alarma por bosque ralo (D1c);
    - localización por píxel ≈ la caída de NDVI entre dos fechas.

## D2 – Localización por píxel con D1 (`post/d2_localizacion_pixel.py`, 43 min, sin reentrenar)
- **Método:** ventanas de 64 px con paso 32 en los bloques de test (cada píxel promedia hasta 4).
  - Par verano 22-23 → otoño 2023, K = 8, 25 pasos.
  - Protocolo de A2, con la misma muestra de 1,2 M píxeles: los AUROC del MemAE y de −NDVI salen idénticos a
    `runs/A2_auroc_pixel.csv`.
  - Etiqueta principal: MODIS. dNBR es casi circular para D1 (0,999).
- **Resultados** (`D2_auroc_pixel.csv`; AUROC con MODIS, todos / interior / borde):

| Puntaje | Todos | Interior | Borde |
|---|---|---|---|
| D1: caída de NBR vs. esperado, por píxel | 0,954 | 0,970 | 0,931 |
| MemAE una fecha, por píxel | 0,728 | 0,784 | 0,676 |
| −NDVI, por píxel | 0,890 | 0,907 | 0,862 |
| **Caída de NDVI verano → otoño, por píxel (base de dos fechas)** | 0,948 | 0,961 | 0,923 |

  - En 64 px: D1 0,988 ≈ caída de NDVI 0,990 (MemAE 0,940).
- **Conclusión:**
  - D1 arregla el fallo de localización del MemAE (+0,23 por píxel).
  - Pero la ganancia viene de tener dos fechas: un índice de dos fechas sin aprendizaje localiza parecido (+0,006 a
    +0,009, < 0,03 = "parecidas").
  - Es el mismo mensaje del proyecto: detectar y delimitar no necesita un modelo generativo.
  - Lo que D1 agrega es la causa sin etiquetas y los contrafactuales nítidos.
- **Salidas:**
  - mapas por tile en `post/runs/mapas/D2_d1_caidaNBR_10m-*.tif` (3 bandas: caída NBR, error², |z|; solo test);
  - figura `post/figs/D2_localizacion.png`.
