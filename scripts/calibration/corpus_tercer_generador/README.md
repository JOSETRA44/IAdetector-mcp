# Tercer generador de IA informal: Gemini vía Antigravity (fase «tercer-generador», 2026-12-21/27)

Pregunta: ¿el motor enrutado de la v1.3.0 (perfil `RegisterRoutingEs.json`, «tres-clases
mezcla-suave») sigue detectando IA informal de un generador que no vio en ese registro, o el margen
de 1 texto del criterio 12b con Claude era propio de los dos generadores conocidos (Claude y Codex)?

Regla sellada el 2026-12-21, antes de generar o puntuar nada. No tiene umbral de aprobado: se
informan cifras frente a referencias fijadas de antemano. La copia íntegra está en el workspace,
`fase-tercer-generador/regla.md` (sha256 `c076dfa7…141e`).

## Método (resumen de la regla)

- **Generador**: `agy -p … --model gemini-helium-medium --output-format json --disable-slash-commands
  --sandbox` en un directorio vacío, con una conversación nueva por lote de 8. agy no declara en su
  salida qué modelo respondió.
- **Plan**: los mismos huecos que `../corpus_informal_ia/` (página base, banda, extensión, prompt
  simple/editor e intención heredados). Solo cambia el generador. Los prompts son los literales de la
  versión `2026-12-19.informal-ia.2` (`build_prompt` importado). Se generó solo validación (221
  huecos, páginas que nunca están en train).
- **Filtros**: idénticos a los de `../corpus_informal_ia/filter_informal_ia.py` (se importan). El
  solape cero se mide además contra la IA informal congelada de Claude/Codex.
- **Medición**: una sola, sin reentrenar. Compara producción V6 con el perfil adoptado e informa n,
  conteos, IC95 % de Wilson, McNemar exacto pareado y desglose por prompt y banda.
- **Parada**: al primer 429 de cuota.

| Script | Qué hace |
|---|---|
| `generate_agy.py plan <plan_informal_ia.jsonl> <plan_agy.jsonl>` | plan determinista (semilla 1221) |
| `generate_agy.py generate <plan_agy.jsonl> <raw_dir> --split validacion` | lotes de 8, reanudable, parada global en 429 (exit 3) |
| `filter_agy.py filter <raw_dir> <plan_agy.jsonl> <out_dir>` / `verify <corpus_agy.jsonl>` | filtros y verificación independiente (exit 1 si falla) |
| `score_tercer.py gate <out.json>` | puerta: banco 8/393 y 126/138 con el perfil adoptado; validación informal congelada 28/84, 52/103, FP 35/601 (V6) y 68/84, 98/103, FP 28/601 (enrutado) |
| `score_tercer.py measure <corpus_agy.jsonl> <out.json>` | medición única (se niega si la salida existe) |
| `manifest_agy.jsonl` | manifiesto sin texto: 166 aceptados, con generador, modelo pedido, prompt, intención, página, banda y sha256 |

Los textos quedan fuera del repo (`fase-tercer-generador/data/` del workspace). Los datos se buscan
en `$IADET_WORKSPACE` (por defecto `~/workspace/iadetector-espanol-2026-12-18`). `score_tercer.py`
solo lee el JSON adoptado de `src/`. La medición se hizo con el `candidato_noticias.json` de
`11b66b0`, que tiene los mismos números. Desde esta rama, la puerta y la re-puntuación dan cifras
idénticas (máx |Δp| = 0).

## Resultado (2026-12-27)

La generación se cortó por cuota tras 25 de 28 lotes: `RESOURCE_EXHAUSTED (code 429)` en el lote
26. Quedan 200 textos, de los que los filtros aceptan **166** (prompt editor 104, simple 62). Los 21
huecos que faltan son todos de prompt «simple».

| conjunto | n | producción V6 | motor enrutado v1.3.0 | gana / pierde | McNemar p |
|---|---|---|---|---|---|
| **total Gemini/agy** | 166 | 72 (43,4 %, IC95 36,1–51,0) | **137 (82,5 %, IC95 76,0–87,6)** | 65 / 0 | 5,4e-20 |
| prompt editor | 104 | 31 (29,8 %) | 81 (77,9 %) | 50 / 0 | 1,8e-15 |
| prompt simple | 62 | 41 (66,1 %) | 56 (90,3 %) | 15 / 0 | 6,1e-5 |

El enrutador manda el 89,2 % de estos textos a informal. Referencias fijadas en la regla, sobre la
validación informal de los generadores conocidos con el modelo completo:
- Claude: 81,0 %; sin Claude en train (LOGO-informal), 61,9 %.
- Codex: 95,1 %; sin Codex en train, 89,3 %.

**Lectura según la regla:** la ventaja sobre producción se mantiene (p < 0,05) y la tasa cae dentro
del rango esperado para un generador no visto (61,9–89,3 %). La caída ante un tercer generador no es
peor que la ya medida para Claude.

**Límites:**
- Un solo generador nuevo, con el modelo pedido pero no confirmado.
- Corpus parcial, con «simple» (el prompt más fácil) infrarrepresentado.
- 31 textos descartados por falta de marcador conversacional.
- n = 166.
- El registro es solo discusión de Wikipedia.
- **Gemini/Antigravity ya está en el entrenamiento formal de V6** (232 textos del corpus base y 320
  resúmenes IA): «no visto» vale solo para el registro informal.

**Corrección declarada:** `filter_agy.py`, tal como se selló el 21-12, no compilaba (`else:` seguido
de `elif`). Antes de generar se corrigió solo el orden de las ramas; la regla no cambió.
