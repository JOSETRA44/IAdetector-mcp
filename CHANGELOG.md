# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.0] - 2026-12-24

La 1.2.0 tiene etiqueta y release en GitHub, pero no llegó a NuGet, que sigue
sirviendo la 1.1.0. Quien actualice desde NuGet pasa de 1.1.0 a 1.3.0 y recibe
también todo lo de la 1.2.0.

### Changed

- **Español: enrutado por registro** (fase noticias, 2026-12-21; adoptado por
  decisión de Rosy el 2026-12-23). El español ya no se puntúa con un solo perfil.
  Un enrutador multinomial {formal-otro, noticias, informal}, sobre los mismos
  rasgos de `es-stylometry`, estima s = P(informal | texto). La probabilidad final
  es `(1 − s)·P_formal + s·P_informal`:
  - P_formal es el perfil de la 1.2.0, sin cambios;
  - P_informal tiene estilometría y ensemble propios, entrenados con humanizado e
    informal.

  Las noticias son una clase propia del enrutador para que no se vayan al perfil
  informal. El inglés no cambia. Variante «tres-clases mezcla-suave», la única que
  cumplió los 14 criterios de una regla fijada antes de correr el experimento.
  Frente a la 1.2.0, en conjuntos no usados para ajustar (umbral 0,5):
  - IA en registro informal (comentarios de discusión, validación de 187):
    detección 42,8 % → 88,8 %; FP informal de validación 5,8 % → 4,7 %.
  - Texto de IA humanizado (test de 290, medido una vez): 62,1 % → 72,1 %.
  - Banco V6: FP 8/393 igual; detección 125/138 → 126/138; LOGO de 4
    generadores 83,3 % → 84,2 %.
  - Noticias de IA (178, fase noticias IA): 63,5 % → 68,0 %, con los mismos FP
    en noticias humanas.
  - Resúmenes académicos humanos: validación 36/320 → 38/320; test 41/189 →
    43/189 (21,7 % → 22,8 %).

  Los parámetros viajan en `RegisterRoutingEs.json`, embebido junto a los demás
  perfiles. `RegisterRoutedEnsembleScorer` reproduce la réplica Python con una
  desviación máxima de 2,2·10⁻¹⁶. Detalle en `docs/SPANISH.md`.
- `explain_detection`: el aviso de español declara las cifras nuevas y el sesgo de
  generador. El aviso de texto corto pasa a 23 % de resúmenes humanos marcados como IA.
- **`explain_detection` explica la mezcla que de verdad se aplicó** (2026-12-24).
  Antes, en español, las contribuciones por señal eran solo las del perfil formal:
  en un texto que el enrutador manda al perfil informal no cuadraban con la
  probabilidad devuelta. Ahora, en español con alguna señal con datos, la
  explicación trae un bloque nuevo `registerRouting` con:
  - `informalWeight` (s);
  - por perfil (`formal`, `informal`): `weight`, `intercept`, `logit`, `probability`,
    `weightedProbability` y la contribución de cada señal (`signals[]`);
  - `aiProbability` y un `summary` con la cuenta.

  Cumple `logit = intercept + Σ contribuciones`, `probability = sigmoide(logit)` y
  `formal.weightedProbability + informal.weightedProbability = aiProbability`, que es
  la probabilidad devuelta, bit a bit. Cada señal trae además
  `mixedLogitContribution` (`(1 − s)·formal + s·informal`), y `prioritizedActions`
  se ordena por ella en español. La probabilidad, los veredictos, los pesos, los
  perfiles y los umbrales no cambian: el motor solo adjunta al resultado los
  valores que ya calculaba.

  **Cambio de formato (aditivo):** los campos nuevos solo aparecen en español con
  enrutado y no se escriben cuando no aplican, así que la salida en inglés queda
  idéntica. Lo que ya existía no cambia de significado: `coefficient` y
  `logitContribution` siguen siendo los del perfil formal. `detect_text`,
  `detect_file` y `compare_versions` (sus `before`/`after`) traen en español un
  campo `registerRouting` con s, P_formal, P_informal y la estilometría informal.
  La salida de la CLI no cambia, porque escribe sus propios campos.
- La caché de resultados se invalida sola: la huella de calibración incluye el
  perfil de enrutado y la versión del motor pasa a 7.

### Fixed

- Los binarios de la CLI y del servidor MCP informaban la versión 1.0.0 (en
  `describe` y en la presentación MCP) porque solo se fijaba la versión del
  paquete. Ahora la del ensamblado sale de la del paquete.

### Removed

- `prototypes/IAdetector.RegisterRouting` y su proyecto de tests: el scorer quedó
  integrado en `src/` y sus tests de paridad, en `IAdetector.Infrastructure.Tests`.

### Límites declarados

- **El sesgo de generador no está resuelto.** El criterio 12 de la regla pasa por
  un texto (LOGO-informal de Claude 52/84, con un mínimo de 52), y pasa por la vía
  mala: baja el techo con Claude visto (88,1 % → 81,0 %) en lugar de mejorar la
  transferencia. La IA informal de un generador que no se vio al entrenar se
  detecta bastante menos: 61,9 % para Claude y 89,3 % para Codex. Falta un tercer
  generador de IA informal. La medición con Antigravity está bloqueada por cuota
  hasta el 2026-12-26.
- **El FP de resúmenes persiste:** ~1 de cada 4–5 resúmenes académicos humanos
  sale como IA (43/189 en test), 2 más que con la 1.2.0.
- El FP del banco queda exactamente en el umbral de la regla (8/393).
- La noticia de IA de Claude con prompt de «redactor» casi no se detecta
  (14/46 = 30,4 %).
- «Informal» es solo discusión de Wikipedia; «noticias», solo FakeDeS 2021
  (prensa mexicana, Covid). Hay 2 generadores de IA informal y 2 humanizadores.
- Un texto en español tan corto que ninguna señal mide (sin modelos ONNX
  descargados) sigue dando «sin evidencia» (Mixed, 0,5), igual que en la 1.2.0.
  La réplica Python calcularía ahí una mezcla. En ese caso `explain_detection` no
  trae `registerRouting` y su aviso dice que las contribuciones son las del perfil
  formal.
- `compare_versions` sigue calculando `logitDelta` con el perfil formal: en español
  coloquial no reparte todo el cambio de probabilidad.

## [1.2.0] - 2026-12-19

### Added

- **Señal estilométrica en español (`es-stylometry`)**: 125 rasgos de estilo
  (palabras funcionales, puntuación, tokens numéricos, léxico típico de LLM,
  conectores al inicio de oración y MATTR-50) combinados con regresión
  logística y apilados en el perfil español. Solo mide en español; en otros
  idiomas devuelve «sin datos» con peso 0, así que el inglés no cambia.

### Changed

- **Perfil en español reentrenado contra el FP de resúmenes** (fase
  pesos/resúmenes, 2026-12-19): estilometría y ensemble reajustados con un
  bloque de resúmenes académicos (974 humanos de train + 789 de IA emparejados
  por título) a peso de muestra 0,5, elegido entre 9 variantes pre-declaradas
  con una regla fijada antes de ver datos. FP en resúmenes humanos de
  validación (fuentes no vistas) 28,1 % → 11,2 %; en el test reservado de 189,
  39,2 % → 21,7 %. Coste: detección del banco 128/138 → 125/138 y LOGO
  85,0 % → 83,3 %; FP del banco 9/393 → 8/393. El aviso de texto corto y el de
  fiabilidad en español declaran las cifras nuevas. Detalle en
  `docs/SPANISH.md`.

- **Perfil en español recalibrado**: medido fuera del corpus, el perfil de la
  1.1.0 marcaba como IA el 36,4 % de la prosa humana moderna (artículos
  académicos peruanos, tesis de pregrado, noticias) y detectaba el 61,6 % de
  la IA de generadores no vistos. Con la señal nueva y un entrenamiento con
  más registros humanos y más generadores, en held-out no usados para ajustar:
  falsos positivos 2,3 %, detección 92,8 %, AUROC 0,99; ante un generador
  fuera del entrenamiento, detección 80–93 % con falsos positivos 1,5–2,3 %.
  El aviso de fiabilidad en español declara estas cifras y los límites:
  con ~100 palabras el 15 % de los textos académicos humanos salen como IA, y
  el texto de IA reescrito a propósito para parecer humano puede no detectarse
  (0/5 en una sonda pequeña). Detalle en `docs/SPANISH.md`.

- **Perfil en español recalibrado (Fase 2.1, segunda temporada)**: el ensemble en
  español se reentrenó con un corpus multigenerador de 1 032 textos (336 humanos
  + 232 Gemini + 232 ChatGPT + 232 Claude, sobre los mismos temas). Ante el
  held-out de generador no visto (Muse Spark, Fase 3) la detección sube de 12/18
  a 17/18 y los falsos positivos de 1/21 a 2/21 (ambos sobre prosa clásica); la
  accuracy agrupada interna pasa de 0,9067 a 0,8992 y la ECE mejora de 0,0964 a
  0,0701. El aviso de fiabilidad en español declara el nuevo nivel. Detalle y
  lectura honesta en `docs/SPANISH.md`.

## [1.0.1] - 2026-11-11

Parche de publicación: deja los paquetes y el manifiesto listos para el registro
oficial MCP. Sin cambios en el detector ni en sus calibraciones.

### Fixed

- **Publicación en NuGet corregida**: la versión de `IAdetector.Mcp` seguía en
  `0.1.0-beta` y el `server.json` interno del paquete era aún la plantilla, con
  marcadores `<your GitHub username here>`; el `server.json` de la raíz apuntaba
  además al paquete de la CLI en vez de al del servidor. Ambos apuntan a
  `IAdetector.Mcp`, que es el paquete que el registro MCP instala con `dnx`.
  Instalación en un comando: `dotnet tool install -g IAdetector.Cli`.
- **Licencia en el paquete Mcp**: nuget.org marcó «License missing» en los
  paquetes 1.0.0 de `IAdetector.Mcp`; su `.csproj` ahora declara
  `PackageLicenseExpression` MIT, URL del proyecto y autoría.
- **Listo para el registro MCP**: las descripciones del `server.json` de la raíz
  y del interno del paquete superaban el máximo de 100 caracteres del registro
  (142 y 129); la nueva descripción común tiene 81. El README empaquetado con el
  servidor incluye la marca de propiedad `mcp-name: io.github.JOSETRA44/iadetector-mcp`
  que el registro exige para paquetes NuGet, el esquema del manifiesto interno se
  alinea al 2025-12-11 y el ejemplo `dnx` del README ya no muestra la beta.

## [1.0.0] - 2026-11-10

Primera release completa: el detector queda con calibración verificada en inglés y
español, bucle prescriptivo para agentes, cobertura completa de los modelos ONNX e
integridad verificable de los modelos descargados.

### Added

- **Contrato para agentes** (Fase 5): `docs/AGENT_GUIDE.md` consolida el contrato
  completo de las tools MCP y la CLI (campos y su semántica, protocolo del bucle,
  fiabilidad por idioma, límites duros y límites honestos de comunicación). Skills
  del repositorio actualizadas (`compare_versions`, perfil en español, `models
  verify`). (El workflow de CI está preparado pero pendiente de subir: requiere el
  alcance `workflow` en el token de GitHub.)
- **Rendimiento e integridad** (Fase 4, ver `docs/PERFORMANCE.md`):
  - Las señales ONNX ya no truncan en silencio: si el texto excede la ventana del
    modelo, se evalúan ventanas repartidas por todo el texto (RoBERTa hasta 4,
    perplexity hasta 2) y se agregan. Verificado en las respuestas más largas de
    HC3: 0 veredictos cambiados, accuracy idéntica; el corpus ES de la Fase 3
    produce features byte a byte idénticas (cabe en las ventanas).
  - Los fragmentos de documentos largos se analizan en paralelo (concurrencia
    acotada a 4), agregando en el orden original.
  - `iadetector models verify`: audita los SHA-256 de los modelos descargados
    contra el catálogo. `models download` ahora verifica también los archivos
    ya presentes y vuelve a descargar los corruptos.
  - La huella de la caché de resultados incluye la versión del motor
    (`engine=4`): un cambio de semántica del análisis invalida las entradas
    anteriores aunque pesos y modelos no cambien.
  - Herramienta de benchmark reproducible en `tools/IAdetector.Benchmarks`
    (texto corto típico del bucle de agentes: ~0,8–1,0 s en caliente en la VM de
    desarrollo; los textos largos pagan ~2× por la cobertura completa).
- **Perfil calibrado en español** (Fase 3.2, ver `docs/SPANISH.md`):
  `EnsembleWeightsEs.json`, calibrado sobre un corpus propio de 568 textos
  (371 temas; humanos de Wikipedia ≤2021 y dominio público, IA de un LLM) con
  GroupKFold por tema: accuracy 0,9067, AUROC 0,9582. El scorer enruta por
  idioma detectado y el explicador usa los coeficientes y rangos humanos del
  perfil activo (`HumanReferenceRangesEs.json`). En el held-out de la Fase 3
  (IA de otro generador), la detección en español pasa de 0/18 a 12/18 con
  1/21 falsos positivos. La huella de versión de la caché cubre ambos perfiles.
- **Detección de idioma y aviso de fiabilidad en español** (Fase 3, ver
  `docs/SPANISH.md`): `DetectionResult` lleva `detectedLanguage` (detector por
  palabras funcionales, ES/EN/Unknown) y `explain_detection` incluye `language` y
  `warnings`. La medición con un corpus en español (21 humanos de dominio público +
  18 textos de IA; `scripts/calibration/data/es/`) mostró que el fallo en español no
  son los falsos positivos sino la ceguera: los modelos ONNX ingleses puntúan ≈0 todo
  texto en español y 0/18 textos de IA fueron detectados. Sin cambios de coeficientes:
  la corrección es la calibración de un perfil en español (decisión documentada).
- **Bucle de reescritura para agentes** (Fase 2, ver `docs/AGENT_LOOP.md`):
  `explain_detection` es ahora prescriptivo — por señal: si midió, contribución real al
  logit (β × puntuación), rango humano de referencia (percentiles del corpus de
  calibración, generados por `scripts/calibration/make_reference_ranges.py`) y guía de
  reescritura cuando está fuera de rango, con acciones priorizadas — y la nueva tool
  **`compare_versions`** compara original y reescritura sin estado, con salvaguarda de
  significado (similitud léxica de contenido < 0,5 ⇒ `no_concluyente`). Nuevo proyecto
  de pruebas `IAdetector.Mcp.Tests`; 16 pruebas nuevas entre Core, Infrastructure y MCP.
- **Evaluación de calibración con trazabilidad** (`docs/CALIBRATION.md`): la herramienta
  de extracción vuelca `question_id`, `source` y `<señal>_hasdata` por fila, con números
  en cultura invariante, y el script de ajuste evalúa con GroupKFold por pregunta
  reportando accuracy, Brier, ECE y AUROC. Resultado de la reevaluación 2026-11-09:
  accuracy agrupada 0,9697 (la validación por filas no inflaba la cifra en este dataset),
  cobertura medida por señal (riqueza léxica y entropía solo miden el 3,9% de las
  respuestas de HC3) y coeficientes de producción confirmados sin cambios.

### Fixed

- **La prueba de integración ya no «pasa» en silencio**: sin dataset held-out o sin los
  modelos ONNX descargados se omite con su motivo (`Xunit.SkippableFact`) en vez de
  contar como superada sin haber medido nada.

- **Evidencia insuficiente ya no produce veredicto.** `SignalScore` declara ahora si la
  señal midió el texto de verdad (`HasData`): texto demasiado corto, modelo ONNX no
  descargado o idioma no soportado devuelven el 0.5 convencional de «sin datos» marcado
  como tal. Si ninguna señal tiene datos, el ensemble devuelve `Mixed`, probabilidad 0.5
  y confianza 0, en vez del «probablemente humano» con ≈78% de confianza que producía el
  intercept calibrado sobre puros 0.5 imputados (un texto vacío salía «humano»).
- **La confianza mide el acuerdo real entre señales.** La dispersión se calcula contra la
  media ponderada de las señales, como decía la documentación, y no contra la probabilidad
  sigmoide final, que castigaba la confianza justo cuando las señales coincidían en un
  extremo.

## [0.1.0-beta] - 2026-08-22

### Added

- Conformance with [`ARSENAL-SPEC.md`](../ARSENAL-SPEC.md), the CLI contract shared
  by every research server in this workspace:
  - Five output formats: `table`, `json`, `jsonl`, `csv`, `md`.
  - A stable JSON envelope (`ok`, `command`, `source`, `fetched_at`, `cached`,
    `count`, `meta`, `data`, `rows`) and a matching error envelope carrying an
    actionable `hint`.
  - Seven documented exit codes, so a script can branch on *why* a call failed.
  - A disk cache shared across invocations, with `--refresh`, `--no-cache` and a
    `cache stats|clear|path` subcommand.
  - `describe --json`: a machine-readable manifest derived from the parser
    itself, so it cannot drift from the real commands.
  - UTF-8 output forced on Windows consoles, which default to a code page that
    cannot encode accented text.
- Caché de resultados: reanalizar un corpus no repite la inferencia.
- `server.json` for the official MCP registry, plus `LICENSE`, `SECURITY.md` and
  `CONTRIBUTING.md`.

### Changed

- Data goes to stdout and notes to stderr, so piping to `jq` always yields
  parseable output.

[Unreleased]: https://github.com/JOSETRA44/iadetector-mcp/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/JOSETRA44/iadetector-mcp/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/JOSETRA44/iadetector-mcp/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/JOSETRA44/iadetector-mcp/compare/v1.0.1...v1.1.0
[0.1.0-beta]: https://github.com/JOSETRA44/iadetector-mcp/releases/tag/v0.1.0-beta
