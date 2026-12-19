# Clase IA emparejada en registro informal (fase «informal-ia», 2026-12-19)

Comentarios de discusión de Wikipedia en español generados por LLM, emparejados por página
base y banda de longitud con el corpus humano informal (`../corpus_informal/`). El generador
recibe SOLO el título del artículo, una extensión y una intención genérica; nunca texto humano.
Prompts, reparto y filtros fijados antes de generar: `PROMPTS.md`.

| Script | Qué hace |
|---|---|
| `generate_informal_ia.py plan` | selección determinista de huecos y asignación generador×prompt×intención |
| `generate_informal_ia.py generate` | llamadas aisladas por lotes de 8 (`codex exec -m gpt-6-luna`, `claude -p --model claude-sonnet-5-5`), reanudable, un archivo por lote |
| `filter_informal_ia.py` | longitud de banda, español, mismos filtros de anonimización/registro que el humano, metatexto, solape (hash + shingles) contra humano informal + previos + IA aceptada |
| `verify_informal_ia.py` | verificación independiente (exit 1 si falla) |
| `manifest_ia.jsonl` | manifiesto sin texto (generador, modelo, prompt, intención, página, banda, sha256) |

Los textos quedan fuera del repo (`fase-informal-ia/data/`). La salida de un LLM no es
determinista: regenerar da un corpus equivalente, no idéntico; el manifiesto fija los sha256.
Experimento: `../es_informal_ia_experiment.py` (regla en `fase-informal-ia/regla.md`).
