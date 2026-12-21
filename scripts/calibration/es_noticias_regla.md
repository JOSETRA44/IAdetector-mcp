# Regla de elección: fase «noticias» (noticias como clase formal explícita del enrutador)

Fijada 2026-12-21 (hora UTC en el mtime y en `logs/sha256_regla.txt`), **antes de escribir el
código del experimento, antes de entrenar ningún enrutador nuevo y antes de que ninguna variante
nueva puntúe un solo texto**. Se aplica tal cual: ni se abre la rejilla ni se tocan umbrales tras ver
resultados. Al menos tan estricta como `../fase-registro/regla.md` (sha256 `f358736f…67d3`): sus
criterios 1–13 se mantienen **idénticos** (mismos umbrales, mismas referencias de producción) y se
añade el 14 (fuga de la clase noticias).

Autor: sesión Claude Code (Opus 5.5), session id en `estado.md`.

## Hipótesis

En la fase registro, el único texto que separa las variantes enrutadas del criterio 2 es una noticia
de FakeDeS B que el enrutador manda a informal (el 30 % de FakeDeS B y el 33 % de las noticias cortas
se enrutan a informal). Las noticias ya estaban en el lado formal del enrutador, pero diluidas entre
miles de filas formales (corpus 2.1, ALIA, resúmenes) y agrupadas por texto. Si las noticias pesan
como una clase propia, el enrutador debería aprender «periodismo» como formal aunque tenga citas o
diálogo, y dejar de mandarlas al perfil informal. Lo que puede romperse: el humanizado coloquial
podría parecerse más a «noticia» que a «informal» y perder la ganancia (criterio 1).

## Datos (idénticos a la fase registro; no se genera corpus nuevo ni se genera texto)

- Base de producción V6 aumentada (corpus 2.1 + noticias A + ALIA-train, con copias recortadas) +
  bloque de resúmenes train (peso 0,5), modo «completo»; humanizado (160, CV por fuente); informal
  emparejado train (1.092 H + 691 IA) y validación informal (601 H + 187 IA). Mismos sha256 que la
  fase registro (se verifican al empezar).
- **Clase noticias del enrutador = solo noticias A**: las 203 noticias humanas de FakeDeS de los
  medios del grupo A (partición `random.Random(5)` sobre medios, la misma de producción) y sus copias
  recortadas de `with_short` (mismo origen y medio). Es dato de **entrenamiento** de producción.
- **Fuga declarada y prohibida**: nada del banco (FakeDeS B, medios del grupo B), ni las noticias
  cortas de dev (94), ni la validación de resúmenes, ni los test finales entra en el enrutador ni en
  la definición de la clase. FakeDeS B tiene medios disjuntos de A por construcción.
- **Fuga residual medida**: 11 de las 94 noticias cortas de dev son de medios del grupo A (texto
  distinto, mismo medio). El criterio 7 se informa además partido por medio A / no-A; no se usa
  para elegir.
- **Limitación declarada**: no hay noticias IA en los datos de entrenamiento. La clase noticias es
  solo humana; el enrutador puede confundir «noticia» con «humano». Se mide el enrutado de la IA del
  banco y del humanizado por clase.

## Enrutadores nuevos (dimensión de la rejilla, procedimiento fijo)

Comunes: 127 rasgos de `es_stylometry.features`, StandardScaler ponderado por peso de fila y
regresión logística con peso de fila; C en `X.CS` = {0,003 … 1} por log-loss ponderada fuera de
pliegue, GroupKFold(5). Grupos del enrutador: los de siempre, salvo noticias A, que se agrupan por
**medio** (`outlet:<source>`), de modo que la selección de C y la tasa fuera de pliegue de la clase
noticias miden generalización a medios no vistos. El humanizado nunca entra. Se reajustan en cada
contexto (CV, LOGO ALIA, LOGO-informal) sin los datos que se le quitan al perfil, como en la fase
registro.

- **R3 `tres-clases`**: LR multinomial con clases {formal-otro, noticias, informal}.
  formal-otro = base V6 aumentada sin noticias A + resúmenes train; noticias = noticias A (+ copias);
  informal = bloque informal train. Pesos: las tres clases suman lo mismo; dentro de formal-otro e
  informal, humanos e IA suman lo mismo (noticias es solo humana). s(x) = P(informal | x).
- **RB `binario-noticias`**: LR binaria formal/informal como en la fase registro, pero el lado formal
  se reparte en dos bloques de igual peso: noticias A (1/4 del peso total) y formal-otro (1/4, humanos
  e IA a partes iguales); informal 1/2 (humanos e IA a partes iguales). s(x) = P(informal | x).

## Rejilla cerrada (4 variantes nuevas + 1 de referencia)

Perfil informal P_I = P_I(h=2, i=1) de la fase registro (producción + humanizado a peso 2 + informal
emparejado a peso 1); perfil formal P_F = producción intacta.

1. `tres-clases mezcla-suave`: p = (1 − s)·P_F + s·P_I con s de R3.
2. `tres-clases enrutado-duro`: p = P_I si s ≥ 0,5; si no, P_F (s de R3).
3. `binario-noticias mezcla-suave`: ídem con s de RB.
4. `binario-noticias enrutado-duro`: ídem con s de RB.
- Referencia (no candidata): `registro mezcla-suave h=2 i=1`, la mejor variante de la fase registro
  (mayor humanizado CV de las que solo rompían 2 y 12), con su enrutador original. Se recalcula en
  todos los contextos del mismo script para la puerta de réplica y para la tabla antes/después.

Por qué solo P_I(2, 1): es el perfil de la mejor variante registro; el h=1 rompía el criterio 1 en
enrutado duro y daba menos humanizado en suave. La pregunta de esta fase es el enrutador, no el perfil.

## Puertas previas (aborto con informe si falla)

1. Perfil instalado (`es_v6.py`): FP banco 8/393 y detección 125/138.
2. Reajuste de producción en el script: mismos conteos y máx |Δp| ≤ 1e-6 en el banco.
3. **Réplica de la mejor variante registro**: la referencia recalculada debe reproducir
   `../fase-registro/exp_registro.json` para `mezcla-suave h=2.0 i=1.0`: banco FP 9/393 y det
   125/138, resúmenes internos 49/295 y det IA 115/142, validación de resúmenes 38/320, noticias
   cortas 1/94, informal validación FP 30/601 y det IA 173/187; y al final del script (CV y LOGO)
   humanizado CV 123/160, LOGO ALIA 101/120, LOGO-informal Claude 54/84 y Codex 93/103, informal train
   FP fuera de pliegue 45/1092. Contexto completo: se comprueba antes de ajustar variantes nuevas
   (aborto inmediato). CV/LOGO: si no coincide, no hay candidato y se informa como fallo de puerta.

## Medidas

Las mismas de la fase registro (banco por fuente, resúmenes, noticias cortas, informal train fuera de
pliegue, validación informal por generador y prompt, humanizado CV con McNemar, LOGO ALIA, LOGO-informal,
tasas de enrutado por conjunto). Además, para cada enrutador nuevo:
- tasa enrutada a informal (s ≥ 0,5) en FakeDeS B, noticias cortas (partidas por medio A / no-A),
  noticias A fuera de pliegue por medio, humanizado CV (por humanizador/estrategia), IA del banco;
- en R3, distribución de argmax entre las tres clases en esos mismos conjuntos (descriptivo).
- Humanizado test (290) y test de resúmenes (189): solo una vez al final y solo si hay ganadora
  (plena o condicionada al 12). Validación de resúmenes (320): solo puerta.

## Regla

Para cada variante nueva, frente a producción (criterios 1–13 idénticos a la fase registro):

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
13. Fuga del enrutado: tasa enrutada a informal en la validación informal (H + IA, páginas nuevas)
    ≥ la del informal train fuera de pliegue − 10 pp.
14. **(nuevo, fuga de la clase noticias)** Tasa de FakeDeS B (medios nunca vistos) enrutada a informal
    ≤ tasa de noticias A enrutada a informal fuera de pliegue por medio + 10 pp (la clase noticias
    generaliza a medios nuevos y no depende de haber visto el medio).

**Cómo se juzga el 12 en esta fase (declarado de antemano):** se mide y se informa tal cual, con el
mismo umbral de 20 pp; **no se relaja ni se declara cumplido si rompe**. Como la orden lo da por
bloqueado hasta tener un tercer generador de IA informal, el veredicto tiene tres niveles:

- **Candidato pleno**: cumple 1–14 (incluido el 12).
- **Candidato condicionado al 12**: cumple 1–11, 13 y 14 y rompe solo el 12. Se trata como ganadora a
  efectos de la medición final única (290/189) y del PR **abierto sin fusionar**, marcado
  «NO ADOPTABLE hasta que el criterio 12 pase con un tercer generador». No es un candidato aceptado.
- **Sin candidato**: rompe cualquier criterio distinto del 12 (o falla la puerta 3 en CV/LOGO).
  Resultado negativo medido con diagnóstico por criterio, y parar.

Gana (entre plenas; si no hay, entre condicionadas) la de mayor detección de humanizado CV.
Desempates: menor FP del banco, menor FP de resúmenes internos, menor FP de validación informal.
No se relaja la regla.

Candidato (solo si hay ganadora): informe primero; después JSON del candidato fuera de `src/`
(staging del workspace y, en la rama, `scripts/calibration/candidato_noticias/`), PR abierto sin
fusionar. Exige cambio de motor C# (enrutador + segundo perfil): prototipo fuera de `src/`, con
tests, en esa rama sin fusionar. Pesos de producción y `src/` intactos.

## Sesgos declarados de antemano

- **Generadores**: IA informal solo de Codex y Claude; banco sin ninguno de los dos; el experimento
  lo diseña otra instancia de Claude (Opus). El criterio 12 y el desglose por generador se informan
  pase lo que pase. Esta fase no puede cerrar el 12: el enrutador no toca la brecha de Claude
  (la fase registro midió que sin Claude el enrutador sigue mandando el 94 % de su IA a informal).
- **Noticias = FakeDeS 2021 (México/Covid, verdaderas y falsas)**: la clase noticias es una sola
  fuente periodística; puede no generalizar a prensa española o peruana. FakeDeS B es la misma
  colección con otros medios: la prueba de medio nuevo es parcial.
- **Clase noticias solo humana** (ver Datos).
- **Criterio 2 decidido por 1 texto de 273** en FakeDeS B: cualquier resultado en el 2 es frágil.
- **Motor**: enrutador y segundo perfil no existen en el motor C#.
- Tamaños: humanizado n=160 (IC95 % ≈ ±7 pp); validación IA 187 (Claude 84, Codex 103).
