# Avance 2 — Del modelo base al detector final

Presentado el 16 de noviembre de 2026.

- **Código:** notebook v4 (corrida completa del 12 de noviembre, con todas las salidas), guardado en el tag
  [`avance2`](https://github.com/MarioCSalgado/Proyecto-Generative-Deep-Learning/blob/avance2/pipeline_vae_pino.ipynb).
  Las secciones nuevas son 7b–7j, 8 y 8b.
- **Presentación:** [`presentacion/Avance2_presentacion.pdf`](presentacion/Avance2_presentacion.pdf) (17 diapositivas,
  ~12–13 minutos).
- **Informe de estado:** [`informe/estado_proyecto.pdf`](informe/estado_proyecto.pdf) (19 páginas: métodos con
  diagramas, todos los experimentos, comparativa, limitaciones y cómo seguir).

![Puntaje elegido por validación, 5 semillas por modelo](figuras/E11_semillas.jpg)

## Qué pedía este avance

Enunciado: [`enunciado/Rubrica_Avance2.pdf`](enunciado/Rubrica_Avance2.pdf) y la plantilla
[`enunciado/Plantilla_Avance2.pdf`](enunciado/Plantilla_Avance2.pdf). La rúbrica evalúa tres criterios (4 puntos cada
uno en el nivel más alto). Dónde se cubre cada uno:

| Criterio | Qué se pide para el máximo | Dónde está |
|---|---|---|
| Dataset y baseline | Dataset curado, preprocesado y probado; DataLoader y baseline funcional | Sección 1 de este README; secciones 1–6 del notebook; diapositivas 3–5 |
| Manejo de desafíos técnicos | Identificar problemas de entrenamiento (pérdida, estabilidad) y mostrar soluciones concretas ya probadas | Secciones 3 y 4; experimentos E8–E13b; diapositivas 6–11 |
| Calidad de presentación y síntesis | Diapositivas visuales con gráficos, buen manejo del tiempo y respuestas fluidas a preguntas | [`presentacion/`](presentacion/): una figura y un mensaje clave por diapositiva, ~12–13 min y 2 diapositivas de respaldo para preguntas |

## 1. Datos y punto de partida

El dataset es el mismo del [avance 1](../avance1/) (6.814 lugares, 29.656 parches de 64 × 64 px, división espacial por
bloques de ~5 km). Train: 10.188 parches sanos de verano. Test: 564 sanos y 312 quemados (dNBR) o 409 (MODIS).

Novedades:

- **DataLoader en `int16`** que normaliza al vuelo: usa la mitad de RAM y da exactamente los mismos resultados (verificado).
- **Hansen Global Forest Change v1.13** (año de pérdida de bosque) y **fuego MODIS 2021–22**, llevados a la grilla
  de 10 m, para saber qué parches tuvieron talas o quemas recientes (E13).

Punto de partida: el VAE con β = 0,1 llegaba a AUROC 0,834 [0,806; 0,861], pero con 5 semillas daba
0,820 ± 0,025. Las 64 unidades del latente estaban activas y no había sobreajuste.

## 2. Modelos comparados

Los cuatro comparten el mismo encoder y decoder convolucional; **solo cambia el cuello**:

| Modelo | Cuello | Para qué está |
|---|---|---|
| VAE | vector de 64, z = μ + σε | modelo base del avance 1 |
| AE espacial | grilla 4 × 4 × 64 sin restricción | control: separa el efecto de la grilla del de la memoria |
| MemAE (Gong et al., 2019) | cada celda es una mezcla de N prototipos de bosque sano | que no pueda reconstruir lo que no vio |
| VQ-VAE (van den Oord et al., 2017) | cada celda se cambia por el código más cercano de K | lo mismo, con un diccionario discreto |

El hiperparámetro de cada modelo (N, K) y el puntaje se eligen con validación; el test solo se usa para reportar.
Cada modelo tarda de 3 a 5 minutos en una RTX 3060.

## 3. Desafíos y cómo se resolvieron

### Desafío 1: el VAE también reconstruye lo quemado

En las 16 corridas del VAE, el error de reconstrucción de validación y el AUROC de validación por época tienen
correlación de Spearman **positiva** (+0,51 a +0,79): las épocas que reconstruyen peor lo sano detectan mejor. Por
eso el AUROC oscila y elegir la época por error de validación castiga la detección.

![Diagnóstico de la oscilación](informe/figuras/f03_diagnostico_7b.jpg)

| Intento | Qué se probó | Resultado |
|---|---|---|
| E8 | EMA de pesos, LR coseno y latente más chico | La oscilación del AUROC de validación baja de 0,021 a 0,000, pero el AUROC de test no mejora (0,789–0,809; z = 16: 0,720) |
| E9 | Otros puntajes sin reentrenar | Solo el error del canal NBR: **0,965** [0,951; 0,977]. Pero el índice −NDVI medio, sin modelo, llega a **0,986** |
| E11 | Cambiar el cuello (VAE, AE espacial, MemAE, VQ-VAE) | MemAE: **0,990 ± 0,002**. La grilla 4 × 4 explica casi toda la mejora (AE espacial 0,984) y la memoria baja la correlación del desafío de +0,64 a +0,20 |
| E11c | MemAE con N = 5000 prototipos | Igual que N = 2000 (0,989 ± 0,003): el tamaño de la memoria ya no ayuda |

![Puntajes de E9 frente a los baselines](informe/figuras/f04_E9.jpg)

### Desafío 2: ¿detecta fuego o cambio de estación?

Los modelos con grilla separan sanos de otoño 2023 de sanos de verano (AE espacial 0,809; MemAE 0,718), lo que daría
falsas alarmas en un mapa con varias fechas. Pero contra sanos del **otoño anterior** todos quedan entre 0,549 y 0,556,
igual que el índice (0,562): el sesgo es de **estación**, no de año ni de modelo. Entrenar con verano y otoño (E11b)
no lo baja. **Solución:** comparar siempre la misma estación.

![Sesgo estacional](informe/figuras/f08_sesgo_estacional.jpg)

### Desafío 3: el train "sano" tenía talas (E13 y E13b)

Al cruzar los parches con Hansen y el fuego MODIS 2021–22, el 5,3 % del train "sano" resultó tener talas o quemas
recientes. MemAE las aprendió como normales: casi no marca talas (tala vs. sano 0,656; −NDVI 0,989). Esto tiene un lado
útil: **sin etiquetas de causa**, MemAE separa incendio de tala con 0,979 [0,949; 0,996] (0,882 comparando daños de la
misma edad), mientras que los índices no pasan de 0,761.

![Ejemplos de sanos, talas e incendios](informe/figuras/f12_E13_ejemplos.jpg)

**E13b:** se sacan del train y de validación los parches con ≥ 10 % de pérdida o fuego reciente (train 10.188 → 8.140).
El detector de incendio mejora y se vuelve más estable: error total 0,934 ± 0,025 → **0,969 ± 0,005**, y la
correlación del desafío 1 se vuelve negativa (−0,33), así que elegir la época por validación ahora ayuda. Gana por
validación, así que es el **detector final**.

![E13b: MemAE con y sin talas en el train](informe/figuras/f13_E13b.jpg)

### Otro chequeo: la pendiente (E15)

El error total del VAE sube con la pendiente incluso en parches sanos (Spearman +0,28), pero el error del canal NBR no
(−0,02). El puntaje NBR no confunde terreno empinado con daño.

## 4. Resultados

AUROC de test con el puntaje elegido por validación (error NBR), media de 5 semillas:

| Modelo | NBR · dNBR | NBR · MODIS | Error total · dNBR | Sesgo vs. otoño anterior | Correlación del desafío 1 |
|---|---:|---:|---:|---:|---:|
| VAE β = 0,1 | 0,960 | 0,946 | 0,820 | 0,550 | +0,69 |
| AE espacial | 0,984 | 0,972 | 0,936 | 0,556 | +0,64 |
| VQ-VAE K = 512 | 0,971 | 0,955 | 0,857 | 0,549 | +0,69 |
| MemAE N = 2000 | 0,990 | 0,976 | 0,933 | 0,555 | +0,20 |
| MemAE N = 5000 | 0,989 | 0,976 | 0,934 | 0,556 | −0,02 |
| **MemAE sin talas (final)** | **0,993** | **0,978** | **0,969** | 0,554 | −0,33 |
| −NDVI medio (sin modelo) | 0,986 | 0,957 | — | 0,562 | — |

Detector final, semilla 0: **0,994** [0,991; 0,997] con dNBR y **0,976** [0,967; 0,984] con MODIS.

- **¿Hay daño?** El detector y el índice quedan parecidos (diferencia < 0,03).
- **¿Fue fuego?** Ahí está el aporte del modelo: separa incendio de tala sin etiquetas (0,987 con el detector final),
  algo que el índice no puede hacer.
- **Mapa:** Spearman entre el puntaje y la fracción quemada MODIS: 0,743 con el detector final, 0,722 con el VAE y
  0,721 con −NDVI (parecidos). El fondo sano queda más limpio.
- **Parte generativa:** la distancia de Fréchet de las reconstrucciones de sanos queda cerca del piso real (detector
  final 607; piso 562; muestras del prior del VAE 4.261). MemAE no genera muestras: eso lo sigue aportando el VAE.

![Mapa del detector final](figuras/mapa_detector_final.jpg)

## 5. Limitaciones y avance 3

- La máscara de árboles todavía mezcla pino y eucalipto (E16 pendiente).
- MODIS (500 m) no ve incendios chicos; hay una sola zona y un solo evento.
- MemAE casi no marca talas rasas: sirve para daño por incendio, no para toda degradación de suelo.

Avance 3: mapa de dos capas (el índice dice dónde se perdió vegetación y MemAE dice si fue fuego), severidad en los
parches intermedios, evolución en los otoños 2024–2026 (E14), rotaciones con Hansen, informe final y demo.

## Archivos de resultados

En [`resultados/`](resultados/), un CSV por experimento:

| Archivo | Contenido |
|---|---|
| `experimentos_avance2.csv` | Todas las corridas (E1–E13b) con su configuración y AUROC |
| `diagnostico_oscilacion.csv` | Desafío 1: correlación por época entre error y AUROC de validación |
| `E8_estabilidad.csv` | EMA, LR coseno y latente más chico |
| `E9_puntajes.csv`, `error_por_clase.csv` | Puntajes alternativos, baselines sin aprendizaje y error medio por clase |
| `E15_pendiente.csv` | Correlación del puntaje con la pendiente |
| `E11_*.csv` | Benchmark de los cuatro modelos, diagnóstico y sesgo estacional |
| `E11b_*.csv`, `E11c_*.csv` | MemAE con dos estaciones y con N = 5000 |
| `E13_*.csv`, `E13b_*.csv` | Incendio vs. tala, auditoría del train y detector final |
| `FD_generativo.csv`, `FD_reconstrucciones.csv` | Distancias de Fréchet |
| `mapa_spearman.csv`, `mapa_spearman_final.csv` | Correlación del mapa con la fracción quemada |

## Cómo reproducir esta entrega

```bash
git checkout avance2
```

Después sigue los pasos del [README principal](../../README.md#cómo-correrlo). Para E13 y E13b hacen falta también los
datos de Hansen y fuego MODIS (ver [`data/README.md`](../../data/README.md)).
