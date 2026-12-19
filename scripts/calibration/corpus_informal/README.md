# Corpus humano informal: discusiones de es.wikipedia anteriores a 2022-11

Construido el 2026-12-19 para la fase «informal». En la fase «siguiente límite», entrenar
con reescrituras humanizadas subía el FP del banco porque el modelo aprendía «coloquial = IA»:
no había humanos coloquiales en el entrenamiento. Este corpus da esos humanos para entrenar y
una validación propia para medir el riesgo. **No cambia ningún peso.** Cifras finales,
regla y resultado: `fase-informal/informe-claude.md` (fuera del repo).

## Fuente y licencia

- Comentarios firmados de páginas de discusión de artículos (espacio de nombres 1,
  «Discusión:») de es.wikipedia.org, tomados de **la última revisión de cada página con fecha
  anterior a 2022-11-01** (antes de ChatGPT). Además, la fecha de firma de cada comentario
  tiene que ser anterior a 2022-11.
- Licencia: CC BY-SA 3.0/4.0. La autoría está en el historial de cada página: el manifiesto
  guarda, por texto, el `revid`, el enlace a la revisión (`oldid`) y el enlace al historial.
- **Los textos no se versionan.** Al repo van los scripts de descarga y construcción
  reproducibles y `manifest.jsonl`, sin texto, como en `corpus/` (PR #4).

## Anonimización (descartar, no sustituir)

- Se corta la firma de cada comentario: desde el primer enlace de usuario de la firma, o desde
  la plantilla `{{Nofirmado|…}}`.
- Se **descarta** el comentario entero si contiene:
  - una mención a usuarios: enlace de usuario, plantilla de ping, `@alias`;
  - el nombre de cualquier firmante de esa página;
  - un alias con aspecto de alias (dígitos o mayúscula interior) de cualquier firmante del
    corpus;
  - una IP, un correo o un teléfono.

  Se descarta en vez de sustituir por «[usuario]» para no dejar marcas artificiales que el
  modelo pueda aprender.
- `verify_informal.py` vuelve a buscar patrones personales y restos de firma en el corpus final.

## Filtros

- 60–300 palabras, en español y con al menos un signo de fin de frase.
- Al menos un **marcador conversacional** (1.ª o 2.ª persona, saludo, pregunta…). Así se
  excluyen citas pegadas de libros o artículos.
- Como mucho, un 40 % del texto entre comillas.
- Sin citas en bloque, tablas ni código.
- Sin bots ni mensajes automáticos.
- Como mucho, 4 comentarios por página base (la discusión y sus archivos `/Archivo …`),
  elegidos por hash.

## Partición y solape

- Partición **por página base entera**: validación = sha1(semilla:página) en el 35 % inferior,
  con semilla 1219. Ninguna página queda a ambos lados.
- Solape cero frente a **todos** los conjuntos usados en las fases anteriores, con hash
  normalizado y shingles de 5 palabras (Jaccard ≥ 0,5 o contención ≥ 0,6), los mismos umbrales
  que `corpus/`. Los conjuntos son:
  - `heldout/` y `fase-hc/heldout/`;
  - `data/` y `data/es/` del repo;
  - el corpus de resúmenes y sus crudos;
  - los resúmenes IA de la fase pesos;
  - FakeDeS crudo.

  También se comprueba que no haya duplicados internos ni similitud entre train y validación.

## Reconstruir

```bash
W=<carpeta con heldout/, fase-hc/, corpus-resumenes/, fase-pesos/, descargas/>
cd scripts/calibration
python3 -I corpus_informal/fetch_wiki_talk.py list  raw --min-size 20000
python3 -I corpus_informal/fetch_wiki_talk.py fetch raw --max-base 700 --seed 1219 --pause 1.0
python3 -I corpus_informal/build_informal.py build raw/raw_revisions.jsonl --prior-workdir $W
python3 -I corpus_informal/verify_informal.py build/corpus.jsonl --prior-workdir $W
~/.local/iadetector-calib-venv/bin/python -I corpus_informal/measure_v6_informal.py build/corpus.jsonl
```

- La descarga usa la API de MediaWiki en serie, con pausa de 1 s, `maxlag=5` y un User-Agent
  identificable.
- El listado `allpages` cambia con el tiempo, porque las páginas crecen o se crean. Una
  reconstrucción dará un corpus equivalente, no idéntico.
- Las revisiones del manifiesto (`revid`) fijan exactamente el texto de partida de esta corrida.
- La corrida del 2026-12-19 se detuvo en 601 de las 789 páginas seleccionadas porque la red de
  salida de la VM se colgó. Las 601 páginas son un prefijo determinista del orden por hash: 594
  revisiones anteriores al corte, de 537 páginas base. Resultado: 1.693 comentarios, train 1.092
  (310 páginas base) y validación 601 (173 páginas base).
