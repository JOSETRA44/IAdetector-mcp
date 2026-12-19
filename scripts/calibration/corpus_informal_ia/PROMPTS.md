# Prompts y filtros de la clase IA informal — FIJADOS 2026-12-19 16:59 UTC

Fijados ANTES de generar el corpus definitivo y antes de que ningún modelo (ni producción)
puntúe un solo texto IA informal. Versión de prompt: `2026-12-19.informal-ia.2`. Código:
`repo/scripts/calibration/corpus_informal_ia/generate_informal_ia.py` (copia en el repo).

Historia: un piloto de 4 lotes (32 textos, versión .1) mostró que los objetivos largos
(>200 palabras) salían cortos (p. ej. 250→186, 275→147). Se añadió el rango explícito y la
regla «Respeta la extensión» (versión .2); un segundo piloto (32 textos) lo confirmó. Los
dos pilotos se BORRARON sin puntuar; el corpus se genera entero con la versión .2.

## Generadores (modelo declarado por texto)
- **Codex**: `codex exec -m gpt-6-luna --ephemeral --skip-git-repo-check`, cwd = directorio vacío `gen_work/`.
- **Claude**: `claude -p --model claude-sonnet-5-5 --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands --no-session-persistence --system-prompt "Eres un asistente útil."`, cwd `gen_work/`. Se comprueba en `modelUsage` que respondió ese modelo.
- Llamadas aisladas, una por lote de 8; el generador SOLO recibe título de la página base, extensión e intención. Nunca texto humano, sección, hilo ni fecha.

## Emparejamiento y reparto (`plan`, determinista, semilla 1219)
- Train: por página base con n comentarios humanos se emparejan k = 1/1/2/3 para n = 1/2/3/4 (805 huecos, 310 páginas). Validación: 1 por página, 2 en ~1/3 de las páginas con 4 (221 huecos, 173 páginas). Los humanos emparejados se eligen por hash.
- Cada hueco hereda página base, banda de longitud y extensión objetivo (palabras del humano emparejado) — solo metadatos, no contenido.
- Celdas generador×prompt {codex,claude}×{simple,editor}: bloques barajados de 4 dentro de cada split×banda, en orden por página (alterna generador dentro de página; 226 páginas con ambos generadores). Intención: bloques barajados de 8 independientes.
- Lotes por split×generador×prompt, 8 textos, orden por hash.

## Intenciones (lista fija)
0. proponer un cambio o una ampliación concreta del artículo
1. señalar que a un dato le falta fuente o poner en duda una fuente que se usa
2. discrepar de una edición reciente de otro editor y explicar por qué
3. plantear un problema de neutralidad o de punto de vista en el artículo
4. discutir el título, la grafía de un nombre o cómo están organizadas las secciones
5. contestar a otro editor en una discusión ya empezada (sin citarlo ni nombrarlo)
6. preguntar una duda sobre un dato o una afirmación del artículo
7. opinar si cierta información es relevante o si debería quitarse

## Prompt «simple» (literal; `{items}` = una línea por texto)
```
Escribe comentarios para la página de discusión de artículos de Wikipedia en español.
Para cada uno se indica el artículo, la extensión aproximada en palabras y la intención del comentario.

Comentarios:
[id: c1] Artículo: «<título de la página base>»; unas <N> palabras (entre <round(0,9·N)> y <round(1,15·N)>); intención: <intención asignada>
[id: c2] … (8 por lote)

Reglas para todos los comentarios:
- Solo el texto del comentario, en español.
- Sin firma, sin nombres de usuario, sin saludar ni mencionar a nadie por su nombre, sin fechas.
- Sin wikicódigo, sin Markdown, sin listas ni títulos.
- Respeta la extensión indicada para cada comentario.
- Si no conoces bien el tema, escribe igualmente un comentario verosímil.

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por comentario y en el mismo orden: [{"id": "<id exacto>", "texto": "<comentario>"}]
```

## Prompt «editor» (imitar a un editor; literal)
```
Imagina que eres un editor habitual de Wikipedia en español y que participas en las
páginas de discusión de varios artículos. Para cada artículo de la lista, escribe el comentario que
dejarías tú en su página de discusión: con tu propia voz, en primera persona, con el tono natural de
una discusión entre editores (puedes dudar, matizar, discrepar o preguntar, y usar expresiones
coloquiales), sin que suene a texto redactado ni a respuesta de asistente. Cada comentario es
independiente de los demás. Se indica la extensión aproximada en palabras y la intención.

Comentarios:
[id: c1] Artículo: «<título de la página base>»; unas <N> palabras (entre <round(0,9·N)> y <round(1,15·N)>); intención: <intención asignada>
[id: c2] … (8 por lote)

Reglas para todos los comentarios:
- Solo el texto del comentario, en español.
- Sin firma, sin nombres de usuario, sin saludar ni mencionar a nadie por su nombre, sin fechas.
- Sin wikicódigo, sin Markdown, sin listas ni títulos.
- Respeta la extensión indicada para cada comentario.
- Si no conoces bien el tema, escribe igualmente un comentario verosímil.

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por comentario y en el mismo orden: [{"id": "<id exacto>", "texto": "<comentario>"}]
```

## Filtros (fijados ahora; script `filter_informal_ia.py`)
Se descarta (no se corrige) un texto si:
1. vacío o lote sin JSON válido tras 3 intentos;
2. longitud fuera de [max(55, 0,85·mín. banda), 1,15·máx. banda] palabras (060-099 → 55–113; 100-139 → 85–159; 140-200 → 119–230; 201-300 → 171–345);
3. no parece español (`looks_spanish` de `corpus/common.py`);
4. mismos filtros de anonimización/registro que el corpus humano (`clean_wikitext` de `informal_common.py`: mención/espacio de usuario, IP, correo, número largo, @alias, vocativo o alias CamelCase, marcado residual `[[ ]] { } (UTC) ~~~`; sin marcador conversacional `CONVERSATIONAL_RE`; texto de bot; > 40 % entre comillas);
5. metatexto o formato de asistente: Markdown (`**`, `#`, viñetas al inicio de línea), «aquí tienes», «como modelo de lenguaje», «comentario:» al inicio, comillas envolviendo todo el texto (se quitan si envuelven todo; no descarta);
6. solape (hash normalizado o shingles de 5 palabras con Jaccard ≥ 0,5 / contención ≥ 0,6, `corpus/dedup.py`, mismo método que fases previas) con: el corpus humano informal completo (1.693), todos los conjuntos previos de `prior_files_all` + FakeDeS crudo, o con otro texto IA ya aceptado (casi-duplicados internos; se queda el primero por orden de id).
Verificación independiente aparte (`verify_informal_ia.py`, exit code, salida en `logs/`).
