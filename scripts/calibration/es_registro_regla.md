# Regla de elección: fase «registro» (señal condicionada al registro formal/informal)

Fijada 2026-12-20 (hora UTC en el mtime y en `logs/sha256_regla.txt`), **antes de escribir el
código del experimento, antes de entrenar ningún enrutador o perfil y antes de que ninguna variante
puntúe un solo texto**. Se aplica tal cual: ni se abre la rejilla ni se tocan umbrales tras ver
resultados. Al menos tan estricta como `../fase-informal-ia/regla.md` (sha256 `d8651772…8113`):
sus 12 criterios se mantienen **idénticos** (mismos umbrales, mismas referencias de producción) y se
añade el 13 (fuga del enrutado).

Autor: sesión Claude Code (Opus 5.5), session id 8b25094a-9ad0-4a92-9ec6-58b5fd26107c.

## Hipótesis

Las dos fases previas muestran que, en la estilometría lineal, los coeficientes aprendidos en
discusiones (registro informal) se comparten con noticias y resúmenes (registro formal): subir la
detección informal/humanizada sube el FP formal. Si la señal se **condiciona al registro**, lo
aprendido en informal no debería tocar lo formal. Se prueba con dos familias:

- **Perfiles con enrutado**: perfil formal = **producción intacta**; perfil informal = un modelo
  reentrenado con los bloques informal + humanizado. Un enrutador de registro, calculado solo a partir
  del texto, decide qué perfil puntúa (o los mezcla).
- **Interacción registro×estilo**: una sola estilometría con rasgos `[x, s, s·x]` (s = probabilidad
  de registro informal del enrutador), de modo que lo informal se aprende en los términos `s·x` y lo
  compartido en `x`.

Por qué el perfil formal es producción y no producción + humanizado: la fase anterior midió que el
bloque humanizado solo (h=1) ya lleva el banco a 9/393 (`../fase-informal-ia/logs/diag_informal_ia.txt`),
que rompe el criterio 2. Con producción como perfil formal, los criterios formales solo pueden
romperse por textos formales que el enrutador mande a lo informal.

## Datos (idénticos a la fase anterior; no se genera corpus nuevo)

- **Base de producción**: V6 (corpus 2.1 + noticias A + ALIA-train con aumento por longitud) +
  bloque de resúmenes train (974 humanos + 789 IA) a peso 0,5, modo «completo».
- **Bloque humanizado**: las mismas 160 reescrituras internas (40 fuentes), en el grupo de su fuente.
- **Bloque informal emparejado train**: 1.092 humanos (0) + 691 IA (1; Codex 357, Claude 334),
  grupo = página base. Corpus congelado de `../fase-informal/` y `../fase-informal-ia/` (mismos sha256).
- **Validación informal** (nunca entrena, ni enrutador ni perfiles): 601 humanos + 187 IA de páginas
  base nunca vistas en train.

## Enrutador de registro (procedimiento fijo, no es dimensión de la rejilla)

- Regresión logística ponderada sobre los 127 rasgos de `es_stylometry.features` (estandarizados),
  etiqueta = **registro** (1 = informal, 0 = formal), no autoría.
- Entrenamiento: formal = base V6 aumentada + bloque de resúmenes train (humanos e IA); informal =
  bloque informal train (humanos e IA). **Pesos para que la autoría no se confunda con el registro**:
  dentro de cada registro, humanos e IA suman el mismo peso, y los dos registros suman el mismo peso.
  El humanizado **no** entra en el enrutador (nunca lo ve).
- C elegido en {0,003 … 1} (la misma rejilla `X.CS`) por log-loss ponderada fuera de pliegue
  (GroupKFold(5) por grupo).
- s(x) = P(informal | x). Para las filas de entrenamiento de la variante de interacción se usa la
  s fuera de pliegue (GroupKFold(5)); para puntuar, el enrutador completo.
- Se reajusta en cada contexto de evaluación con los mismos datos que se quitan al perfil: en cada
  pliegue de la CV (sin el pliegue informal k), en cada LOGO ALIA (sin el generador) y en cada
  LOGO-informal (sin la IA de G). Así toda cifra informal y humanizada es fuera de muestra también
  para el enrutador.

## Rejilla cerrada (6 variantes)

Perfil informal P_I(h, i) = el modelo «completo» de la fase anterior: producción + humanizado a peso h
+ informal emparejado a peso i (estilometría y ensemble reajustados). Perfil formal P_F = producción.

1. `enrutado-duro h=1 i=0,5`: p = P_I si s ≥ 0,5; si no, P_F.
2. `enrutado-duro h=2 i=1`: ídem con P_I(2, 1).
3. `mezcla-suave h=1 i=0,5`: p = (1 − s)·P_F + s·P_I.
4. `mezcla-suave h=2 i=1`: ídem con P_I(2, 1).
5. `interaccion h=1 i=0,5`: estilometría con rasgos `[x, s, s·x]` entrenada con base + resúmenes
   (0,5) + humanizado (h) + informal (i); ensemble «completo» reajustado con las mismas columnas que
   producción (5 señales + es-stylometry).
6. `interaccion h=2 i=1`: ídem.

Resto como producción: C por log-loss fuera de pliegue ponderada, equilibrio de clases ponderado,
umbral 0,5.

## Medidas (como la fase anterior)

- Humanizado: CV de 5 pliegues por fuente, sha1(source_id) % 5; en cada pliegue k salen a la vez
  el pliegue k del humanizado y el pliegue k del bloque informal (sha1(página base) % 5, humanos e IA),
  y se reajustan P_I y el enrutador. P_F = producción (no ve humanizado ni informal).
- LOGO ALIA por generador: P_F = producción rehecha sin el generador; P_I y enrutador sin el
  generador ni las reescrituras de sus fuentes.
- LOGO-informal por generador G ∈ {codex, claude}: P_I y enrutador sin la IA informal de G;
  detección en la validación IA de G.
- **Fuga del enrutado (medida y declarada)**: tasa enrutada a informal (s ≥ 0,5) en cada conjunto:
  informal train fuera de pliegue (humanos / IA), informal validación (humanos / IA, por generador),
  banco humano y IA, resúmenes internos, validación de resúmenes, noticias cortas, humanizado CV.
  La fuga posible es que el enrutador aprenda la página/tema o la fuente «Wikipedia discusión» en
  vez del registro; se mide comparando informal train fuera de pliegue frente a validación (páginas
  nuevas) y mirando cuánto de lo formal manda a informal.
- Nunca para elegir: humanizado test (290) y test de resúmenes (189), solo una vez al final y solo
  si hay ganadora. Validación de resúmenes (320): solo puerta.

## Puerta previa (aborto si falla)

- El perfil instalado reproduce el banco: FP 8/393 y detección 125/138.
- El reajuste del procedimiento de producción reproduce el instalado: mismos conteos y
  máx |Δp| ≤ 1e-6 en el banco.

## Regla

Aceptable si, frente a producción, cumple TODO (1–12 idénticos a la fase anterior):

1. Humanizado CV sube ≥ 10 pp (de 63,1 %) y McNemar exacto p < 0,05.
2. FP del banco V6 ≤ 8/393.
3. Detección del banco V6 ≥ 123/138.
4. Detección LOGO ALIA media ≥ 82 %.
5. FP en resúmenes humanos internos (295) ≤ 52/295.
6. FP en validación de resúmenes (320) ≤ 39/320 (solo puerta).
7. FP en noticias cortas de dev (94) ≤ producción + 1 pp.
8. Detección de resúmenes IA internos (142) ≥ producción − 3 pp.
9. FP en validación informal humana (601) ≤ producción + 1 pp.
10. FP informal train humano fuera de pliegue ≤ producción + 1 pp.
11. Detección de la IA informal de validación (ambos generadores) ≥ producción.
12. Para CADA generador G: (a) LOGO-informal sobre la validación IA de G ≥ producción en ese conjunto,
    y (b) ≥ detección del modelo completo en ese conjunto − 20 pp.
13. **(nuevo, fuga del enrutado)** La tasa enrutada a informal en la validación informal (humanos + IA,
    páginas nuevas) ≥ la del informal train fuera de pliegue − 10 pp (el enrutado no depende de haber
    visto la página). En la variante de interacción se aplica al enrutador que alimenta s.

Gana la de mayor detección de humanizado CV. Desempates: menor FP del banco, menor FP de resúmenes
internos, menor FP de validación informal. Si ninguna pasa: sin candidato, resultado negativo medido
con diagnóstico por criterio, y parar. No se relaja la regla.

Candidato (solo si hay ganadora): informe primero; después JSON del candidato fuera de `src/`
(`scripts/calibration/candidato_registro/` en la rama, PR abierto sin fusionar). Si exige cambio de
motor C# (enrutador + segundo perfil), prototipo fuera de `src/` o en esta rama sin fusionar, con
tests. Pesos de producción intactos.

## Sesgos declarados de antemano

- **Generadores**: la IA informal es de Codex (gpt-6-luna) y Claude (claude-sonnet-5-5); el banco V6
  no contiene ninguno (Muse Spark + ALIA). El experimento lo diseña otra instancia de Claude (Opus):
  riesgo de afinidad Claude↔Claude; criterio 12 y desglose por generador (detección, LOGO-informal,
  fuera de pliegue y tasa de enrutado) pase lo que pase.
- **Registro confundido con fuente**: «informal» aquí es solo discusión de Wikipedia; «formal» es
  noticias, ensayo/Q&A, resúmenes y tesis. El enrutador puede aprender «Wikipedia discusión» y no
  generalizar a WhatsApp, foros o escritura estudiantil; nada en esta fase lo mide.
- **Humanizado**: reescrituras coloquiales de textos IA formales. Si el enrutador las manda a
  informal, la mejora del humanizado viene del perfil informal; se informa la tasa de enrutado del
  humanizado por humanizador/estrategia.
- **Motor**: el enrutador y el segundo perfil no existen en el motor C#; cualquier candidato exige
  cambio de motor y paridad Python↔C# antes de adoptarse.
- Tamaños: humanizado n=160 (IC95 % ≈ ±7 pp); validación IA 187 (Claude 84, Codex 103: ±10 pp por
  generador).
