# Español: medición primero (Fase 3)

La calibración del ensemble y los dos modelos ONNX son de **inglés**. Antes de tocar
nada, esta fase mide qué hace el detector hoy con texto en español, porque la
anécdota disponible (un falso positivo del 60 % en un texto humano, del plan de
Antigravity) no bastaba para diseñar la corrección.

## El corpus de evaluación

`scripts/calibration/data/es/es_eval.jsonl` — 39 textos de 150–230 palabras:

- **21 humanos**: muestras de dominio público de Project Gutenberg — *Don Quijote*
  (#2000), *Lazarillo de Tormes* (#320) y *La Regenta* (#17073), 7 por obra, tomadas a
  intervalos regulares. Procedencia en `es_eval.jsonl.provenance.txt`.
- **18 de IA**: textos expositivos en español generados por un LLM (Muse Spark) el
  2026-11-09, sobre temas variados (educación, clima, salud, turismo…), etiquetados
  como lo que son.

Extracción con la herramienta de calibración (`features_before.csv`, commiteado) y
evaluación replicando el ensemble de producción con
`scripts/calibration/evaluate_spanish.py` (la réplica se validó contra HC3:
accuracy 0,9691 frente al 0,9697 del GroupKFold de la Fase 1.2).

**Sesgos declarados del corpus**: la prosa humana es clásica (siglos XVI–XIX), no
prosa moderna ni estudiantil; los textos de IA son de un solo generador y de registro
expositivo. Las cifras miden *este* corpus; la dirección del problema, no obstante,
es estructural (ver el mecanismo) y no depende del registro.

## Resultado: ceguera, no falsos positivos

| | n | Prob. IA media | ≥ 0,5 |
|---|---|---|---|
| Humanos | 21 | 0,004 | 0/21 (0 % falsos positivos) |
| IA | 18 | 0,012 | **0/18 detectados (100 % de falsos negativos)** |

Por señal (media de la puntuación normalizada, solo muestras con datos):

| Señal | Humanos | IA | ¿Mide en el corpus? |
|---|---|---|---|
| burstiness | 0,339 | 0,831 | 13/21 humanos, 18/18 IA |
| onnx-classifier | 0,000 | 0,000 | todos |
| perplexity | 0,000 | 0,000 | todos |

TTR, entropía y compresión no midieron ninguna muestra (los textos de 150–230
palabras quedan bajo sus mínimos, como ya pasaba en HC3); n-gramas, solo 3 humanas.

**El mecanismo**: el clasificador RoBERTa (detector de salidas de GPT-2 en inglés) y
la perplexity de DistilGPT-2 puntúan ≈0 ante *cualquier* texto en español — humano o
de IA — porque «no parece salida inglesa de GPT-2» es su única lectura. Como entre
los dos suman β ≈ 9,7 de un logit con intercept −7,7, su voto conjunto de «humano»
entierra la única señal que sí separa en español (burstiness: 0,34 frente a 0,83).
La anécdota del falso positivo no se reproduce con prosa clásica; puede ocurrir en
otros registros, pero el fallo dominante y estructural es el contrario: **en español,
el detector casi no detecta IA**.

## Por qué NO se «arregló» abstenerse (medido, no opinado)

La corrección tentadora — que los modelos ONNX se abstengan en español
(`HasData=false`) — empeora las cosas con la mecánica actual del ensemble: una señal
sin datos entra al logit imputada a 0,5, y 0,5 × 9,7 ≈ +4,85 de logit empujaría a
*los humanos* en español hacia ≈50 % de probabilidad de IA (estimación con la
burstiness media humana: logit ≈ +0,08). Se cambiaría ceguera por falsos positivos.
La abstención solo es correcta junto a una **recalibración** que reequilibre el
intercept y los pesos para español.

## Qué hace esta fase (sin tocar coeficientes)

- **Detección de idioma** (`LanguageDetector`, Core): frecuencia de palabras
  funcionales ES/EN, con umbrales de evidencia y de mayoría; devuelve `Unknown` ante
  la duda. `DetectionResult` ahora lleva `detectedLanguage` (también en la caché).
- **Aviso de fiabilidad**: `explain_detection` incluye `language` y `warnings`; en
  español el aviso dice explícitamente que un veredicto «humano» no es fiable hoy y
  por qué, remitiendo a este documento.
- Corpus, `features_before.csv` y script de evaluación commiteados: la línea base
  contra la que se medirá cualquier calibración en español.

## Fase 3.2: perfil calibrado en español (hecho)

Se construyó el corpus propio (procedencia completa en
`scripts/calibration/data/es/train_es.provenance.txt`): **568 textos de 200–300
palabras en 371 grupos-tema** — 336 humanos (244 de la Wikipedia en español en
revisiones ≤2021, previos a la era LLM, y 92 de literatura de dominio público) y
232 de IA generados por un LLM (Gemini vía Antigravity). Ajuste con el mismo
procedimiento de la Fase 1.2 (GroupKFold por tema):

| Métrica (agrupada) | Español (3.2) | Inglés (1.2, referencia) |
|---|---|---|
| Accuracy | **0,9067** | 0,9697 |
| Brier | 0,0821 | 0,0257 |
| ECE | 0,0964 | 0,0220 |
| AUROC | 0,9582 | 0,9924 |

Qué aprendió el ajuste (coeficientes ES frente a EN): burstiness domina (8,01);
onnx-classifier (−0,004) y perplexity (−0,033) quedan en ≈0 — el propio ajuste
confirma que los modelos ingleses no aportan nada en español —; TTR y entropía no
midieron ninguna muestra (sus mínimos son 400 palabras y el corpus es de 200–300),
así que el perfil decide con burstiness, n-gramas, compresión y lo poco que haya.

**Verificación fuera del corpus** (el corpus held-out de la Fase 3, que no se usó
para entrenar y cuya IA es de *otro* generador, Muse Spark):

| Held-out Fase 3 | Antes (perfil EN) | Después (perfil ES) |
|---|---|---|
| Falsos positivos (humanos clásicos) | 0/21 | 1/21 |
| IA detectada | **0/18** | **12/18 (67 %)** |
| Prob. IA media (IA) | 0,012 | 0,599 |

La transferencia entre generadores es parcial (67 % frente al ~91 % dentro del
corpus): el perfil es útil, no definitivo. Cableado: `CalibratedEnsembleScorer`
enruta por `LanguageDetector` al perfil `EnsembleWeightsEs.json`; el explicador usa
los coeficientes y rangos del perfil activo (rangos ES en
`HumanReferenceRangesEs.json`); la huella de la caché cubre ambos perfiles. El
aviso en español de `explain_detection` ahora declara el nivel alcanzado (0,91) y
sus cautelas en vez de «no fiable».

**Deuda conocida**: (1) entrenar con más generadores de IA (la mayor mejora
esperable); (2) corpus de 400+ palabras para que TTR/entropía puedan calibrarse
en español; (3) evaluar un clasificador multilingüe como señal, ahora ya con
corpus contra el que medirlo.

## Fase 2.1 (segunda temporada): robustez entre generadores (hecho)

Se cierra la deuda (1) de la 3.2: sobre los mismos 232 temas de IA del corpus
anterior se generaron 232 textos con **ChatGPT** (vía Codex, 216–264 palabras) y
232 con **Claude** (Opus), que se suman a los 232 de Gemini y a los 336 humanos:
**1.032 muestras en 371 grupos-tema** (procedencia completa en
`scripts/calibration/data/es/train_es_21.provenance.txt`). Mismo procedimiento
de ajuste (GroupKFold por tema). Se ajustaron dos variantes y se aplicó la de
**pesos unitarios**:

| Métrica (agrupada) | Español (3.2) | Español (2.1) |
|---|---|---|
| Accuracy | 0,9067 | 0,8992 |
| Brier | 0,0821 | 0,0834 |
| ECE | 0,0964 | **0,0701** |
| AUROC | 0,9582 | 0,9413 |

**Verificación fuera del corpus** (el mismo held-out de la Fase 3, Muse Spark,
generador no visto en ambas calibraciones):

| Held-out Fase 3 | Perfil 3.2 | Perfil 2.1 |
|---|---|---|
| Falsos positivos (humanos clásicos) | 1/21 | 2/21 |
| IA detectada | 12/18 (67 %) | **17/18 (94 %)** |

**Lectura honesta**: la generalización a generador no visto mejora mucho
(67 % → 94 %), que era el objetivo de la fase, pero el coste es real: un falso
positivo más (los dos son prosa clásica — un fragmento del *Quijote*, p = 0,657,
y uno de *La Regenta*, p = 0,765; no son casos al límite) y las métricas internas
quedan ligeramente por debajo de la 3.2, salvo la ECE, que mejora. Fuera de fold,
Claude es el generador más difícil de detectar (85,8 %; Gemini y ChatGPT,
99,1 %) y los humanos bajan al 80,1 %. La variante con `class_weight='balanced'`
respetaba el límite de falsos positivos (1/21) pero solo detectaba 13/18 y era
peor en todo lo demás: no se aplicó. Coeficientes 2.1: burstiness 8,59;
compression-ratio 1,93; ngram-repetition −1,53; los ONNX ingleses y la
perplexity siguen en ≈0, y TTR/entropía siguen sin medir (corpus de 200–300
palabras). El aviso en español de `explain_detection` declara ahora el nivel de
la Fase 2.1 (0,90, tres generadores, 17/18 ante generador no visto).

**Deuda que queda**: (2) corpus de 400+ palabras para calibrar TTR/entropía en
español; (3) evaluar un clasificador multilingüe como señal.

## v1.2.0 (2026-12-18): señal estilométrica adoptada

**Estado:** adoptado como v1.2.0 tras el informe de medición (regla «informe
primero, pesos después»: primero se midió fuera del corpus, después se
decidió).

**Lo que destapó la medición fuera del corpus.** El perfil 2.1 (v1.1.0) se midió con held-out nuevos de prosa humana moderna, no clásica, y con generadores no vistos:
- **Falsos positivos:** 42/70 artículos académicos peruanos (SciELO, 2012–2021), 12/29 introducciones de tesis de pregrado (UCSM, Arequipa, 2016–2021) y 87/273 noticias (FakeDeS, 2020–21).
- **Detección de generadores no vistos** (corpus ALIA): 10/30 kimi-k2.6, 15/30 Qwen3.6, 16/30 gemma-4.
- **En total:** falsos positivos 36,4 %, detección 61,6 %, AUROC 0,65.
- **Causa:** la burstiness, casi la única señal activa en español, separa «Wikipedia/clásicos frente a ensayo IA», pero no la prosa moderna. Más datos sin señales nuevas *empeoran* los falsos positivos al 56 %.

**El experimento.** Se añadió `es-stylometry` (`SpanishStylometryAnalyzer` + `SpanishStylometry.json`): 125 rasgos de estilo (110 palabras funcionales, puntuación, tokens numéricos, léxico típico de LLM fijado a priori, conectores al inicio de oración y MATTR-50), combinados con una regresión logística y apilados en el perfil español. Solo mide en español; en otros idiomas devuelve «sin datos» con peso 0, así que el inglés no cambia. El entrenamiento añade al corpus 2.1:
- noticias FakeDeS de la mitad de los medios (CC BY 4.0);
- respuestas de phi-4, Qwen3.6, kimi-k2.6 y gemma-4 del corpus ALIA de SINAI (CC BY-SA 4.0);
- copias recortadas a 60–150 palabras;
- clases balanceadas.

**Resultados en held-out no usados para ajustar** (umbral 0,5):

| | Perfil 2.1 | Candidato |
|---|---|---|
| Falsos positivos (393 humanos: académico, tesis, noticias, clásicos) | 36,4 % | **2,3 %** |
| Detección (138 textos de IA) | 61,6 % | **92,8 %** |
| Generador fuera del entrenamiento (LOGO, 4 generadores) | — | **80–93 %**, FP 1,5–2,3 % |
| Muse Spark (Fase 3, nunca visto) | 17/18 | 18/18 |

**Límites declarados:**
- Con ~100 palabras, el 15 % de los textos académicos humanos salen como IA.
- El texto de IA reescrito a propósito para parecer humano no se detecta (0/5 en una sonda pequeña).
- La IA no vista procede de un solo dominio (patrimonio cultural).
- Las tesis son n=29.

El informe completo, con diseño, sesgos y comandos, vive fuera del repo (`~/workspace/iadetector-espanol-2026-12-18/INFORME.md`). Los held-out de terceros no se commitean: los reconstruyen los scripts de `scripts/calibration/heldout/`, y las herramientas de evaluación están en `scripts/calibration/es_*.py`.

## Fase humanizado/cortos (2026-12-19): medición, sin cambio de pesos

Se midió el perfil v1.2.0 en conjuntos nuevos, todos anteriores a 2022 los humanos y con
particiones dev/test fijadas antes de mirar cifras (umbral 0,5). Resultados en **test**:

- **Textos cortos por naturaleza** (no recortes): el perfil marcó como IA **74/189 (39 %)**
  resúmenes académicos humanos: 28/97 resúmenes de tesis de pregrado de la UCSM y 46/92
  resúmenes de artículos SciELO de 7 países. Las noticias cortas, en cambio, salen bien (4/94).
  El problema es el **género «resumen»**, más que la longitud: las introducciones de los
  mismos tipos de trabajo, con 200–320 palabras, dan un 3 %. Detección de IA corta: 77/112
  respuestas cortas ALIA y 60/68 resúmenes de IA para los mismos títulos.
- **Humanizado** (290 reescrituras de 58 textos de IA del test de V6, con Claude y ChatGPT/Codex
  y tres prompts): se detecta el **61 %**. Con un prompt de «humanizador» detallado, el 33 %
  (Claude) y el 55 % (Codex). Con «que parezca de un estudiante», el 53 % y el 74 %. Con una
  paráfrasis neutra, el 88 %.
- Ninguna variante probada (reentrenar con resúmenes, con humanizado o desplazar el umbral en
  textos cortos) mejora sin subir los falsos positivos del banco V6 o sin perder detección
  corta: no se cambian los pesos. `explain_detection` añade un **aviso específico** con estas
  cifras cuando un texto en español tiene menos de 200 palabras.
- **Texto mezclado** (español + abstract en inglés): enrutarlo al perfil español recupera
  detecciones (IA: 33/48 → 44/48 con el motor real), pero en resúmenes humanos bilingües sube
  los falsos positivos de 1/147 a 64/147, por el problema del género anterior. Queda pendiente.

Informe completo fuera del repo (`~/workspace/iadetector-espanol-2026-12-18/FASE-HUMANIZADO-CORTOS.md`);
scripts: `scripts/calibration/es_v6.py`, `es_hc_eval.py`, `es_hc_experiment.py` y los
generadores de `scripts/calibration/heldout/`.

## Fase pesos/resúmenes (2026-12-19): candidato completo w=0,5

Contra el FP del género «resumen» se reentrenó con un bloque nuevo: los 974
resúmenes humanos de train del corpus de resúmenes (1.294; validación de 320
por fuente entera) + resúmenes de IA emparejados por título (solo título, tipo,
longitud y estructura espejo; nunca el texto humano). De los 1.294 previstos
hubo 949 (train 789: 469 ChatGPT/Codex + 320 Gemini/Antigravity; validación 160,
todos ChatGPT: Antigravity agotó su cuota y no se rellenó con otra cosa).
Regla de elección y rejilla de 9 variantes (completo / solo ensemble / solo
estilometría × peso del bloque 1,0/0,5/0,25) fijadas antes de ver datos;
selección solo con validación + banco + LOGO + noticias dev, umbral 0,5.

Aceptables según la regla: completo w=0,5, completo w=0,25 y solo
estilometría w=0,25. Gana **completo w=0,5** (menor FP de validación):

| | V6 | Candidato |
|---|---|---|
| FP resúmenes validación (320, fuentes no vistas) | 90 = 28,1 % | **36 = 11,2 %** |
| Detección resúmenes IA validación (160, solo ChatGPT) | 159 = 99,4 % | 154 = 96,2 % |
| FP banco V6 (393) | 9 = 2,3 % | 8 = 2,0 % |
| Detección banco V6 (138) | 128 = 92,8 % | 125 = 90,6 % |
| LOGO media (4 generadores ALIA) | 85,0 % | 83,3 % (pasa por 1 detección) |
| FP noticias cortas dev (94) | 4 | 2 |
| FP resúmenes test 189 (una vez, al final) | 74 = 39,2 % | **41 = 21,7 %** |
| Detección humanizado test (290, una vez) | 176 = 60,7 % | 180 = 62,1 % |

Costes y límites: se pierden 3 detecciones del banco y 2 de LOGO; la variante
con menos FP (completo w=1,0, 29/320) quedó fuera por LOGO (81,7 % < 82 %),
así que w=0,5 gana por la regla, no por una diferencia demostrada. Recalibrar
solo el ensemble no basta (FP validación 20–24 %): el cambio está en la señal
de estilometría. Aun así, ~1 de cada 5 resúmenes humanos sigue saliendo como
IA: el aviso de texto corto se mantiene, con las cifras nuevas. Sesgos:
generadores IA de familias ya vistas; resúmenes IA inventados desde el título;
validación IA solo ChatGPT; sin corpus humano informal.

Scripts: `scripts/calibration/es_pesos_experiment.py` (aborta si la réplica V6
no reproduce el banco exacto 9/393 y 128/138) y
`scripts/calibration/corpus/generate_ai_paired.py`. Informe completo fuera del
repo (`~/workspace/iadetector-espanol-2026-12-18/FASE-PESOS-RESUMENES.md`).

## La decisión que quedó (resuelta en la 3.2)

Calibrar un **perfil en español** (`EnsembleWeightsEs.json` + enrutado por idioma en
el scorer) exige antes un corpus en español a escala y de registro moderno:

- Humanos modernos: textos con fecha previa a la era LLM (p. ej., Wikipedia en
  español en revisiones ≤2019, prensa y literatura contemporánea con licencia).
- IA: generaciones de varios modelos actuales sobre las mismas preguntas/temas.
- Objetivo mínimo razonable: ≥500 pares, para que el GroupKFold por tema/pregunta
  dé cifras defendibles como las de la Fase 1.2.

Alternativa o complemento: evaluar un clasificador multilingüe (tipo XLM-R) como
señal ONNX para español — decisión que, según la síntesis del proyecto, se toma
*después* de tener corpus y medición, no antes. Mientras tanto, el comportamiento
honesto es el de esta fase: medir lo medible, avisar de lo que no, y no vender el
veredicto en español como si fuera el de inglés.

## Corpus de resúmenes para la siguiente fase (2026-12-18/19)

Para repetir la variante R (reentrenar con resúmenes) con garantías se
construyó un corpus de entrenamiento de **1.294 resúmenes académicos
humanos** en español anteriores a 2022 (644 SciELO de 9 colecciones y
314 revistas; 650 de 9 repositorios DSpace de Perú, Colombia y Ecuador),
con partición train/validación por fuente entera (974/320) y **solape
cero verificado** contra los 6.352 textos de todos los conjuntos ya
usados, incluidos los 189 resúmenes de test. El FP base de V6 sobre el
corpus es 422/1.294 = 32,6 %. Los textos no se versionan (licencias
mayoritariamente CC BY-NC o no declaradas): en
`scripts/calibration/corpus/` van los scripts de descarga y construcción,
el manifiesto con procedencia y hashes, y la verificación de solape.
Sin cambios de pesos en esta fase.

## Fase informal (2026-12-19): corpus humano informal, sin cambio de pesos

En la fase anterior, entrenar con reescrituras humanizadas subía la detección de humanizado,
pero también el FP: el modelo aprendía «coloquial = IA» porque no veía humanos coloquiales.
Para corregirlo se construyó un corpus de **1.693 comentarios de páginas de discusión de
es.wikipedia** con fecha anterior a 2022-11:
- licencia CC BY-SA;
- firmas, menciones, IP y alias descartados, no sustituidos;
- partición por página base: train 1.092 (310 páginas) y validación 601 (173 páginas);
- **solape cero** con todos los conjuntos ya usados.

FP base del perfil instalado: 5,1 % en train y 5,8 % en validación.

Experimento: 8 variantes de una rejilla fijada antes de ver resultados (humanizado h ∈ {1, 2},
informal i ∈ {0,5, 1} y dos modos). Cada variante se juzgó con 10 criterios: los 8 de la fase
anterior y dos nuevos de FP informal.
- **Lo que mejoró en todas:** el humanizado sube de 63,1 % a 76–85 % y el FP informal de
  validación baja de 5,8 % a 1,7–2,7 %.
- **Lo que empeoró en todas:** el FP de resúmenes académicos (internos 54–69/295, validación
  42–55/320) y el del banco V6 (9–17/393).
- **Resultado:** ninguna variante pasa y los pesos no cambian.

Mecanismo (ablación): un bloque de una sola clase enseña el registro, no la autoría. El bloque
informal hace que lo impersonal parezca IA, igual que el humanizado hacía que lo coloquial
pareciera IA. Para desbloquear, el registro informal necesita también textos IA emparejados.
En `scripts/calibration/corpus_informal/` están los scripts de descarga y construcción, el
manifiesto sin texto y la verificación de solape.

## Fase informal-ia (2026-12-19): IA emparejada en registro informal, sin cambio de pesos

Para que el registro dejara de predecir la clase, se generaron **878 comentarios de discusión
IA**: Codex gpt-6-luna 460 y Claude claude-sonnet-5-5 418. Están emparejados por página base y
banda de longitud con el corpus humano informal (train 691, validación 187). El generador solo
recibió el título del artículo, nunca texto humano. El corpus tiene solape cero con todos los
conjuntos previos y con el informal humano. Repetida la misma rejilla de 8 variantes con el bloque
informal emparejado y 12 criterios fijados antes (los 10 previos más detección de IA informal
de validación y sesgo de generador por LOGO):
- **Producción detecta poco la IA informal:** 80/187 = 42,8 % (Claude 33 %, Codex 50 %).
- **Con el bloque emparejado:** 88–94 %, con FP informal de 4,3–5,3 % y humanizado CV de 82–89 %.
- **Pero sigue subiendo el FP de lo formal:** banco 13–16/393, resúmenes internos 54–63/295,
  validación 47–54/320.
- **Sesgo de generador:** quitar la IA de Claude del entrenamiento deja su detección en 62–66 %,
  frente al 83–89 % del modelo completo.
- **Resultado:** ninguna variante pasa y los pesos no cambian.

Scripts en `scripts/calibration/corpus_informal_ia/`; el manifiesto no lleva texto.

## Fase registro (2026-12-20): señal condicionada al registro, sin cambio de pesos

Para que lo aprendido en discusiones no moviera noticias y resúmenes, se probó a condicionar la señal
al registro. Un enrutador de registro (LR sobre los 127 rasgos, entrenado para separar formal de
informal con la autoría equilibrada dentro de cada registro) decide entre producción intacta y un
perfil informal (enrutado duro o mezcla suave), o alimenta rasgos de interacción `[x, s, s·x]`.
Rejilla de 6 variantes y 13 criterios fijados antes (los 12 previos más fuga del enrutado), con los
mismos corpus y sin generar nada nuevo:
- **Con perfiles enrutados, el compromiso con lo formal casi desaparece:** resúmenes internos 49/295,
  validación 37–38/320 y noticias cortas 1/94 (como producción), con la IA informal al 88–93 % y el
  humanizado CV al 72–77 %.
- **Pero el banco queda en 9/393** (umbral 8): una noticia de FakeDeS B enrutada a informal. El
  enrutador manda a informal un 30 % de las noticias; ningún umbral separa esas noticias del
  humanizado coloquial.
- **El sesgo de generador sigue:** sin IA de Claude en el entrenamiento, su detección cae al 58–69 %
  (brecha de 24–28 pp frente al modelo completo). El registro no lo arregla.
- **La interacción en un modelo lineal único** vuelve a subir el FP formal (banco 9–12, validación
  41–44/320).
- **Resultado:** ninguna variante pasa y los pesos no cambian. Lo que desbloquearía: más generadores
  en la IA informal y noticias como clase formal explícita del enrutador.

Scripts: `scripts/calibration/es_registro_experiment.py`, `es_registro_diag.py`,
`es_registro_tabla.py`; regla prefijada en `scripts/calibration/es_registro_regla.md`.

## Fase noticias (2026-12-21): noticias como clase propia del enrutador (adoptado en v1.3.0)

La fase registro se quedó a un texto del umbral del banco: una noticia de FakeDeS B que el enrutador
mandaba al perfil informal. En esta fase las noticias de entrenamiento (FakeDeS A, agrupadas por
medio) pasan a ser una clase propia del enrutador. Se probaron dos diseños:
- **tres clases:** LR multinomial {formal-otro, noticias, informal};
- **binario con bloque de noticias:** la LR binaria de siempre, con las noticias a 1/4 del peso.

Cada diseño se combinó con mezcla suave y con enrutado duro. El perfil informal y el formal
(producción intacta) son los mismos de la mejor variante de la fase registro. La regla tenía 14
criterios y se fijó antes de correr nada: los 13 previos más uno de fuga de la clase noticias.
- **Réplica:** la mejor variante de la fase registro se reproduce exacta, tanto en el contexto
  completo como en CV y LOGO.
- **tres-clases mezcla-suave cumple los 14 criterios** (candidato pleno):
  - banco 8/393 y 126/138;
  - humanizado CV 74,4 % (+11,3 pp, McNemar p = 7,6·10⁻⁶);
  - IA informal de validación 88,8 %;
  - resúmenes 49/295 y 38/320, noticias cortas 2/94.

  El enrutador manda a informal el 10 % de FakeDeS B, frente al 30 % de antes, y el 6 % de las
  noticias cortas, frente al 33 %.
- **Márgenes mínimos:**
  - el banco queda justo en 8;
  - el criterio 12 (sesgo de generador) pasa por un texto: LOGO-informal de Claude 52/84 con un
    mínimo de 52. Pasa porque baja el techo con Claude visto (81 %, antes 88 %), no porque mejore
    la transferencia: el LOGO-informal de Claude es 2 textos peor que antes.
- **Medición final única:** humanizado test 62,1 % → 72,1 % (290); FP en el test de resúmenes
  41 → 43/189.
- **Variantes descartadas:**
  - la binaria con mezcla suave rompe solo el 12;
  - las de enrutado duro rompen el 1, el 2 y el 12.

Al cerrar la fase, el candidato (JSON de parámetros) y un prototipo de motor fuera de `src/` quedaron
en un PR abierto, a la espera de decisión humana y, por la fragilidad del criterio 12, de un tercer
generador de IA informal. Rosy decidió adoptarlo el 2026-12-23 sin esperar al tercer generador: ver
la sección v1.3.0, que declara lo que eso deja abierto.

Scripts: `scripts/calibration/es_noticias_experiment.py`, `es_noticias_tabla.py`,
`es_noticias_candidato.py`; regla prefijada en `scripts/calibration/es_noticias_regla.md`.

## Fase noticias IA (2026-12-21): medición, sin cambio de pesos

Se midió el candidato con IA de estilo periodístico, que la fase noticias no tenía. Se generaron 178
noticias de IA a partir de titulares de noticias A (solo el titular, la sección y la extensión),
95 de Claude y 83 de Codex, con prompts «simple» y «redactor»:
- detección total: producción 113/178 (63,5 %), candidato 121/178 (68,0 %), McNemar p = 0,0078;
- Claude 46/95 (48,4 %), y con el prompt «redactor» solo 14/46 (30,4 %); Codex 75/83 (90,4 %);
- FP en noticias humanas idénticos a producción (FakeDeS B 6/273, noticias cortas 2/94).

El enrutador manda la IA noticiosa sobre todo a la ruta formal, como a las noticias humanas: el
candidato apenas cambia nada en noticias, ni las rompe ni las arregla. Un intento posterior de cerrar
el hueco de Claude (fase noticias-calibración) lo cerraba a costa de más FP en noticias humanas y no
pasó sus puertas: sin candidato.

## v1.3.0 (2026-12-23): enrutado por registro adoptado

**Estado:** adoptado como v1.3.0 por decisión de Rosy (2026-12-23), con la variante «tres-clases
mezcla-suave» de la fase noticias tal cual. No se reentrenó nada al integrarla.

**Qué cambia en el motor.** El ensemble registrado (`RegisterRoutedEnsembleScorer`) envuelve al de
producción (`CalibratedEnsembleScorer`). En español:
1. calcula los rasgos de `es-stylometry` del texto;
2. el enrutador multinomial {formal-otro, noticias, informal} da s = P(informal | texto);
3. puntúa con el perfil formal (producción de la v1.2.0, sin tocar: `EnsembleWeightsEs.json` +
   `SpanishStylometry.json`) y con el perfil informal (estilometría y ensemble propios);
4. devuelve `p = (1 − s)·P_formal + s·P_informal`, con los mismos umbrales de veredicto.

El resultado lleva además los valores de la mezcla tal como se usaron (`registerRouting`: s, P_formal,
P_informal y la estilometría informal). Con ellos, `explain_detection` desglosa los dos perfiles y
cuadra con p (ver «Límites declarados»).

Fuera del español, o sin ninguna señal con datos, el resultado es el de producción tal cual: el
inglés no cambia. La confianza (acuerdo entre señales) tampoco cambia, porque no depende del perfil.
El enrutador y el perfil informal viajan en `src/IAdetector.Infrastructure/Ensemble/RegisterRoutingEs.json`,
embebido. Lo escribe `scripts/calibration/es_noticias_candidato.py`, que además re-puntúa el banco
desde ese JSON y exige 8/393 y 126/138. Al arrancar, el motor comprueba que los rasgos del JSON son
los de `SpanishStylometry.json`, en el mismo orden. La huella de la caché incluye este JSON y la
versión del motor pasa a 6, así que los resultados cacheados con la v1.2.0 se descartan solos.

**Cifras adoptadas frente a la v1.2.0** (umbral 0,5; todas de la fase noticias y de la fase noticias
IA, en conjuntos no usados para ajustar):

| | v1.2.0 | v1.3.0 |
|---|---|---|
| Detección IA informal, validación (187) | 80 = 42,8 % | **166 = 88,8 %** |
| · Claude (84) / Codex (103) | 33,3 % / 50,5 % | 81,0 % / 95,1 % |
| FP informal, validación (601) | 35 = 5,8 % | 28 = 4,7 % |
| Humanizado, test (290, una vez) | 180 = 62,1 % | **209 = 72,1 %** |
| Humanizado, CV (160) | 101 = 63,1 % | 119 = 74,4 % (McNemar p = 7,6·10⁻⁶) |
| FP banco V6 (393) | 8 | 8 |
| Detección banco V6 (138) | 125 | 126 |
| LOGO ALIA (4 generadores, 120) | 83,3 % | 84,2 % (77–93 % por generador) |
| FP resúmenes, internos (295) / validación (320) | 49 / 36 | 49 / 38 |
| FP resúmenes, test (189, una vez) | 41 = 21,7 % | 43 = 22,8 % |
| FP noticias cortas, dev (94) | 2 | 2 |
| Detección noticias IA (178) | 113 = 63,5 % | 121 = 68,0 % |

**Paridad con la réplica.** Los tests de `IAdetector.Infrastructure.Tests` (`RegisterRoutedEnsembleScorerTests`)
comparan el motor con la réplica Python en dos fixtures:
- `tests/Fixtures/es-register-routing-parity.json`: los 12 textos de la paridad de la estilometría,
  todos de prosa formal (s ≤ 0,07);
- `tests/Fixtures/es-register-routing-informal-parity.json`: 6 textos coloquiales escritos para el
  test (s de 0,15 a 1,0), generado por `scripts/calibration/make_register_routing_informal_fixture.py`.

La desviación máxima es 2,2·10⁻¹⁶ por componentes (s, estilometría informal, P_informal, P_formal y
P final). De extremo a extremo, con todas las señales calculadas en C#, es 1,1·10⁻¹⁶ en 14 de los 16
textos en español. Los otros 2 tienen 20 y 37 palabras en una sola oración y declaran una desviación
de |Δ| ≈ 0,096: la réplica modela las señales ONNX como «con datos, 0,0», y el motor sin modelos
descargados las marca «sin datos». Así que ahí ninguna señal mide y el motor mantiene la regla de
siempre: sin evidencia, Mixed 0,5. Con las ONNX modeladas como en la réplica, los 16 coinciden. Con
la v1.2.0 pasaba igual: no lo introduce el enrutado.

**Límites declarados:**
- **El sesgo de generador no está resuelto.** El criterio 12 pasa por un texto: LOGO-informal de
  Claude 52/84, con un mínimo de 52. Y pasa por la vía mala: el techo con Claude visto baja de 88,1 %
  a 81,0 % en lugar de mejorar la transferencia. Ante IA informal de un generador no visto, la
  detección es 61,9 % (Claude) y 89,3 % (Codex). **Tercer generador (medido el 2026-12-27):** con
  IA informal de Gemini vía Antigravity, que ningún perfil vio en ese registro, el motor enrutado
  detecta 137/166 (82,5 %, IC95 76,0–87,6) frente a 72/166 (43,4 %) de la v1.2.0. Gana 65 textos,
  no pierde ninguno, McNemar p = 5,4e-20, y manda el 89,2 % a informal. Queda dentro del rango de
  generador no visto (61,9–89,3 %): la transferencia a un tercer generador no es peor que la medida
  para Claude. Regla sellada antes de generar; scripts y manifiesto sin texto en
  `scripts/calibration/corpus_tercer_generador/`. Límites:
  - un solo generador nuevo, sin confirmación del modelo que respondió;
  - corpus parcial: la cuota cortó 3 de 28 lotes, todos de prompt «simple», el más fácil;
  - n = 166 y solo discusión de Wikipedia;
  - Gemini sí está en el entrenamiento formal (232 textos base y 320 resúmenes): «no visto» vale
    solo para el registro informal.
- **El FP de resúmenes persiste:** 43/189 resúmenes académicos humanos de test salen como IA
  (22,8 %), 2 más que con la v1.2.0. El aviso de texto corto de `explain_detection` lo declara.
- El FP del banco queda justo en el umbral (8/393): otra partición podría darle la vuelta.
- La noticia de IA de Claude con prompt de «redactor» casi no se detecta (30,4 %).
- Dominio estrecho: «informal» es solo discusión de Wikipedia y «noticias», solo FakeDeS 2021
  (prensa mexicana, Covid). Nada mide prensa española o peruana, WhatsApp ni foros. Hay 2
  generadores de IA informal y 2 humanizadores; la clase noticias es solo humana.
- **Explicación de la mezcla (acotado el 2026-12-24).** `explain_detection` trae un bloque
  `registerRouting` con el peso del enrutador (s) y, por perfil, intercepto, contribución de cada
  señal, logit, P y peso × P. Cuadra exacto con la probabilidad devuelta:
  `formal.weightedProbability + informal.weightedProbability` es la P final, con la misma
  expresión del motor. El motor no recalcula nada para esto: solo deja en el resultado s, P_formal,
  P_informal y la estilometría informal que ya usaba (`DetectionResult.RegisterRouting`). Las
  probabilidades no cambian, y la suite de paridad sigue igual. Lo que queda:
  - `coefficient` y `logitContribution` de cada señal siguen siendo los del perfil formal, por
    compatibilidad. El orden de `prioritizedActions` usa `mixedLogitContribution` =
    (1 − s)·formal + s·informal. Es un criterio de orden razonable, no una descomposición exacta
    de P: una mezcla de dos sigmoides no se reparte de forma aditiva por señal en una sola escala.
    La descomposición exacta es la de cada perfil.
  - En el perfil informal, `es-stylometry` entra con la estilometría informal (otros coeficientes
    sobre los mismos rasgos). El rango humano de referencia y el `status` de la señal siguen siendo
    los de la estilometría de producción.
  - La explicación no atribuye s a rasgos concretos: el enrutador lee 125 rasgos y solo se expone
    su salida.
  - Si ninguna señal mide (sin evidencia, Mixed 0,5), no hay mezcla que explicar: no hay bloque
    y el aviso lo dice.
  - `compare_versions` sigue calculando `logitDelta` con el perfil formal.
- En documentos de más de 2 500 palabras, el caso de uso analiza fragmentos, pero el enrutador lee
  los rasgos del texto completo. Se entrenó y se midió con textos enteros mucho más cortos, así que
  ahí opera fuera de lo medido. El cálculo de rasgos cuesta ~0,3 s por MB de texto en la VM de desarrollo (1,7 s con
  5 MB, el máximo de `detect_file`).
