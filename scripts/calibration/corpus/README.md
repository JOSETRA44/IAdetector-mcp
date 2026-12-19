# Corpus de entrenamiento de resúmenes académicos humanos (español, pre-2022)

Construido el 2026-12-18/19 para atacar el falso positivo del género
«resumen académico» medido en la fase humanizado/cortos (V6 marca como IA
74/189 = 39 % de resúmenes humanos cortos de test). **No cambia ningún
peso**: es el corpus para la siguiente fase, que deberá repetir la
variante R exigiendo FP del banco V6 ≤ 2,3 % y LOGO ≥ 85 %.

## Qué hay

- **1.294 resúmenes** humanos en español, 2000–2021, 61–300 palabras
  (mediana 190): 644 de artículos SciELO (9 colecciones, 314 revistas) y
  650 de tesis/artículos de 9 repositorios DSpace universitarios
  (Perú, Colombia, Ecuador). Topes: ≤ 80 por fuente y ≤ 4 por revista.
- Partición **por fuente entera**: train 974 / validación 320
  (validación = SciELO arg + esp, DSpace PUCP + UNC Cajamarca; semilla
  1219). Ninguna revista ni universidad queda a ambos lados.
- `manifest.jsonl` (en este directorio): un registro por texto con
  fuente, institución/revista, año y base de fecha, licencia declarada,
  URL, hashes y similitud máxima contra conjuntos previos. **Sin texto**:
  507/1.294 no declaran licencia y el resto es mayoritariamente CC
  BY-NC(-ND/-SA), así que los textos no se versionan; se reconstruyen
  con los scripts de descarga.
- FP base del perfil instalado V6 sobre el corpus: **422/1.294 = 32,6 %**
  (SciELO 39,0 %, DSpace 26,3 %; estructurados 42,3 %; 60–200 palabras
  37–44 %, 201–300 palabras 23,4 %).

## Solape cero (verificado)

Deduplicado contra los 6.352 textos de todos los conjuntos ya usados
(banco V6, sondas, resúmenes dev/test —los 189 de test intocables—, pool
de registro, bilingüe, humanizado y sus fuentes, `data/es/`, FakeDeS):
id de origen, hash normalizado, título normalizado y shingles de 5
palabras (Jaccard ≥ 0,5 o contención ≥ 0,6). Resultado: **0 solapes**;
similitud máxima observada Jaccard 0,024 / contención 0,062. Duplicados
internos retirados: 8.

## Reconstruir

```bash
W=<carpeta con heldout/ y fase-hc/>   # conjuntos previos, fuera del repo
cd scripts/calibration
python3 -I corpus/fetch_scielo_corpus.py raw/scielo.jsonl --prior-workdir $W
python3 -I corpus/fetch_dspace_corpus.py raw/dspace.jsonl --prior-workdir $W
python3 -I corpus/build_corpus.py build raw/scielo.jsonl raw/dspace.jsonl --prior-workdir $W
python3 -I corpus/verify_overlap.py build/corpus.jsonl --prior-workdir $W
~/.local/iadetector-calib-venv/bin/python -I corpus/measure_v6.py build/corpus.jsonl
```

Las descargas son de APIs públicas (ArticleMeta de SciELO; REST de
DSpace 7) con ritmo moderado y User-Agent identificable. La corrida del
2026-12-18/19 se cortó dos veces (reinicio y cuota) y SciELO mex quedó
parcial (4 textos); el manifiesto versionado corresponde a esa corrida
exacta (1.503 crudos → 1.294 finales). Una reconstrucción nueva dará un
corpus equivalente, no idéntico.

Límites honestos: sigue sin haber corpus humano informal/estudiantil con
licencia clara (no se forzó); las fechas son las declaradas por la fuente
(`dc.date.issued` / publicación SciELO), sin verificar ediciones
posteriores; PUCE aportó solo 10 textos (errores HTTP) y dos
repositorios (Uniandes, Javeriana) fueron inaccesibles.
