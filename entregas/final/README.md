# Entrega final — Detección generativa de degradación del terreno forestal

Entregada el 30 de noviembre de 2026.

- **Código:** notebook final (v6) con todas las salidas, guardado en el tag
  [`final`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/blob/final/pipeline_vae_pino.ipynb).
  Las secciones nuevas respecto del avance 2 son 8c–8k y el resumen de la sección 9. Los scripts de
  [`scripts/`](../../scripts/) bajan los datos nuevos y corren cada sección por separado.
- **Informe:** [`informe/informe_final.pdf`](informe/informe_final.pdf) (37 páginas) y su fuente LaTeX
  [`informe/informe_final.tex`](informe/informe_final.tex).
- **Presentación:** [`presentacion/presentacion_final.pdf`](presentacion/presentacion_final.pdf) (7 diapositivas,
  5 minutos).

![Mapa de degradación 2022–2026 al estilo del ODS 15.3.1](figuras/70_DEG.jpg)

## Qué pedía esta entrega

Enunciado en [`enunciado/`](enunciado/): la estructura del informe, una sugerencia de estructura para la presentación
(7 diapositivas en 5 minutos) y la rúbrica del informe, con cuatro criterios de 4 puntos en el nivel más alto. Dónde se
cubre cada uno:

| Criterio | Qué se pide para el máximo | Dónde está |
|---|---|---|
| Metodología y arquitectura | Descripción capa por capa, funciones de pérdida y pipeline; código limpio y replicable | Informe §2 (datos, flujo, arquitecturas, pérdidas, hiperparámetros); notebook con una sección por experimento; `scripts/correr_celdas.py <plan>` corre cada sección por separado |
| Evaluación de resultados | Evaluación cuantitativa (FID, pérdida) y cualitativa (grillas de generación) rigurosa | Informe §3: curvas de pérdida y Fréchet por época, precisión/recall y cobertura/densidad, grillas por época, real contra generado; AUROC con IC 95 % contra bases sin aprendizaje, 5 semillas, validación en otra zona |
| Discusión y análisis crítico | Análisis profundo de fallos (artefactos, colapso de modo), limitaciones y trabajo futuro | Informe §4: artefactos, colapso de modo, la paradoja de la verosimilitud, por qué la difusión no "sana", qué aporta una segunda fecha, de daño a degradación, limitaciones; §5 trabajo futuro |
| Estructura y redacción técnica | Formato técnico, redacción académica y referencias completas | Informe en LaTeX con la estructura pedida y referencias IEEE |

El enunciado está escrito para GAN y difusión aplicadas a imágenes. Se adaptó así: FID → distancia de Fréchet con un
extractor propio entrenado con Sentinel-2; real contra generado → reconstrucciones y muestras del prior; colapso de modo
→ precisión/recall y uso de la memoria del MemAE.

## Cambios de alcance respecto de la propuesta

La propuesta apuntaba a la degradación del **suelo** en monocultivos de **pino**. El proyecto final estudia la
degradación del **terreno forestal** con toda la cubierta arbórea (plantaciones y bosque nativo) y mide dos de los tres
componentes del indicador ODS 15.3.1: la cobertura y la productividad. El suelo solo se estima como riesgo de erosión
(RUSLE), sin mediciones. El detalle y el motivo de cada cambio están en el informe (§1.4).

## Qué se hizo en esta etapa

| Sección del notebook | Qué se hizo |
|---|---|
| 8c C1 | Curvas de pérdida, Fréchet y grillas por época del VAE y el MemAE |
| 8d C2 | Colapso de modo: precisión, recall, cobertura y densidad; uso de la memoria |
| 8e–8h A1, A2, A3, A6 | Severidad, mapa de dos capas, recuperación 2023–2026 y prioridad de restauración |
| 8i B3 | Prior transformer sobre los códigos del VQ-VAE |
| 8j B2 | Modelo de difusión (predicción ε y v) y "sanación" con SDEdit |
| 8k T0–T3, CP | Modelo temporal: 9 fechas, VAE condicional (CVAE) y un banco común de comparación |
| 8k REC, A6b, T2ns, MAPA3 | Recuperación respecto del propio lugar, prioridad corregida, sesgo por pendiente y mapa de tres capas |
| 8k CAUSA, FALSA, MAPA3s, LIMPIO, FOCOS | Validación de la capa de causa, falsas alarmas, causa supervisada, sanos con eventos no registrados y focos de calor FIRMS |
| 8k TIPO, DEG, RUSLE, ZONA2 | Plantación contra bosque nativo, mapa de degradación (ODS 15.3.1), riesgo de erosión y una segunda zona sin reentrenar |

## Resultados principales

| Pregunta | Resultado |
|---|---|
| ¿Hay daño? (incendio 2023, AUROC test, dNBR / MODIS) | MemAE 0,994 / 0,976, parecido al índice −NDVI (0,986 / 0,957). En una segunda zona, sin reentrenar: 0,997 / 0,981 |
| ¿Qué lo causó? (incendio contra tala, sin etiquetas) | MemAE de una fecha 0,987; error NBR del CVAE en el mapa 0,985 (segunda zona 0,954). Con etiquetas, una sonda supervisada es mejor (lo confirman los focos FIRMS) |
| ¿Cuánto está degradado? (2022 → 2026, estilo ODS 15.3.1) | 18,5 % de la zona piloto (51.405 ha) y 6,8 % de la segunda; 23,8 % de la plantación contra 1,7 % del nativo. La persistencia elimina la falsa alarma del bosque nativo |
| ¿Se recupera lo quemado? | A tres años, solo el 4,7 % de lo quemado sigue degradado sin recuperarse; el exceso de erosión estimado bajó 74 % |
| Calidad generativa (Fréchet; piso real 562) | VAE 4.246 (colapsa hacia el "bosque promedio"); prior transformer 803; difusión con predicción v 951 (la más nítida) |

**Conclusión:** el modelo no reemplaza al índice para decir **dónde** hubo daño; su aporte es decir **qué** lo causó sin
etiquetas. La degradación se mide mejor exigiendo persistencia entre años que con el cambio de un año.

![Segunda zona sin reentrenar](figuras/72_ZONA2.jpg)

## Archivos de resultados

En [`resultados/`](resultados/), un CSV por experimento; el prefijo indica la sección: `C1_`, `C2_`, `A1_`–`A6_`,
`B2_`, `B3_`, `T0_`–`T3_`, `CP*_`, `REC_`, `FORMA_`, `A6b_`, `MAPA3_`, `CAUSA_`, `FALSA_`, `MAPA3s_`, `LIMPIO*_`,
`FOCOS_`, `TIPO_`, `DEG_`, `RUSLE_` y `ZONA2_`. `experimentos.csv` tiene todas las corridas con su configuración.

## Cómo reproducir esta entrega

```bash
git checkout final
pip install -r requirements.txt
```

1. Datos: los 6 GeoTIFF de la zona piloto en `data/raw/` y las capas nuevas que bajan los scripts (ver
   [`data/README.md`](../../data/README.md)).
2. Cada sección se corre sola, en un proceso de Python y sin Jupyter: `python scripts/correr_celdas.py <plan>`
   (por ejemplo `t2`, `deg`, `rusle` o `zona2`; la lista de planes está en el mismo archivo). Las salidas se guardan en
   el notebook.
3. Los modelos ya entrenados se reutilizan por nombre y huella del dataset. Sin ellos, la primera corrida entrena todos
   los modelos: varias horas de GPU en una RTX 3060, de las cuales unas 4 son de la difusión.
