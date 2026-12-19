#!/usr/bin/env python3
"""Held-out humano CORTO y nativo: resúmenes en español de artículos SciELO (2012-2021).

Para medir falsos positivos con textos cortos (~60-180 palabras) que son cortos
por naturaleza, no recortes de un texto largo (sesgo 8 del informe V6). El
resumen lo escriben los autores del artículo; todos son anteriores a los LLM de
uso masivo. Se guarda también el abstract en inglés del mismo artículo cuando
existe: con él se arma un conjunto humano bilingüe (resumen + abstract) para
vigilar que el arreglo del enrutado de idioma no cree falsos positivos.

Fuente: API pública ArticleMeta de SciELO (metadatos; no se descarga el texto
completo). Licencia por artículo, registrada en la salida (la mayoría CC BY /
CC BY-NC). Los textos NO se commitean: este script los reconstruye.

Uso:
  python3 -I fetch_scielo_abstracts.py <salida.jsonl> [--per-collection 40]
      [--seed 21] [--exclude heldout/human_scielo_pe.jsonl] [--collections per,chl,...]
Held-out (dev/test): colecciones por defecto. Pool de ENTRENAMIENTO disjunto (fase
humanizado/cortos): --collections bol,pry,ecu --seed 22.
Salida: formato HC3 {"question": "scielo-abs:<col>:<pid>", "human_answers": [resumen],
"meta": {...,"abstract_en": "..."}}.
"""
import argparse
import html
import json
import random
import re
import sys
import time
import urllib.request

API = "http://articlemeta.scielo.org/api/v1"
UA = {"User-Agent": "IAdetector-research/1.0 (evaluacion de deteccion en espanol)"}
COLLECTIONS = ["per", "chl", "col", "arg", "mex", "esp", "ury", "cub", "ven", "cri"]
MIN_W, MAX_W = 60, 180


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def clean(t):
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    return re.sub(r"\s+", " ", t).strip()


def list_ids(col, limit_total=4000):
    ids, offset = [], 0
    while len(ids) < limit_total:
        url = (f"{API}/article/identifiers/?collection={col}&from=2012-01-01"
               f"&until=2022-03-31&limit=1000&offset={offset}")
        objs = json.loads(get(url))["objects"]
        if not objs:
            break
        ids += [o["code"] for o in objs]
        offset += 1000
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per-collection", type=int, default=40)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--collections", default=",".join(COLLECTIONS),
                    help="colecciones SciELO separadas por comas (pool de entrenamiento: bol,pry,ecu)")
    args = ap.parse_args()
    excluded = set()
    for path in args.exclude:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                excluded.add(json.loads(line)["question"].split(":")[-1])
    rng = random.Random(args.seed)
    with open(args.out, "w", encoding="utf-8") as out:
        for col in args.collections.split(","):
            try:
                ids = list_ids(col)
            except Exception as e:
                print(f"{col}: sin identificadores ({e})", file=sys.stderr)
                continue
            rng.shuffle(ids)
            kept, per_journal, tried = 0, {}, 0
            for pid in ids:
                if kept >= args.per_collection or tried > args.per_collection * 12:
                    break
                if pid in excluded:
                    continue
                issn = pid[1:10]
                if per_journal.get(issn, 0) >= 2:
                    continue
                tried += 1
                try:
                    meta = json.loads(get(f"{API}/article/?code={pid}&collection={col}&format=xylose"))
                    time.sleep(0.3)
                except Exception as e:
                    print(f"  {pid}: {e}", file=sys.stderr)
                    continue
                art = meta.get("article", {})
                lang = art.get("v40", [{}])[0].get("_")
                try:
                    year = int(str(meta.get("publication_year") or art.get("v65", [{}])[0].get("_", "0"))[:4])
                except ValueError:
                    continue
                if lang != "es" or not (2012 <= year <= 2021):
                    continue
                abstracts = {a.get("l"): clean(a.get("a", "")) for a in art.get("v83", []) if a.get("a")}
                es = abstracts.get("es")
                if not es or not (MIN_W <= words(es) <= MAX_W):
                    continue
                # descartar resúmenes que no son prosa (listas de palabras clave, solo cifras)
                if es.count(".") < 2:
                    continue
                structured = bool(re.search(r"\b(Objetivos?|M[ée]todos?|Resultados|Conclusi[óo]n(es)?|Introducci[óo]n|Material(es)? y m[ée]todos?)\s*:", es))
                journal = (meta.get("title", {}).get("v100") or [{"_": "?"}])[0]["_"]
                titles = {t.get("l"): clean(t.get("_", "")) for t in art.get("v12", [])}
                title = titles.get("es") or next(iter(titles.values()), "?")
                lic = meta.get("license") or "no declarada"
                out.write(json.dumps({
                    "question": f"scielo-abs:{col}:{pid}",
                    "human_answers": [es],
                    "meta": {"collection": col, "journal": journal, "issn": issn, "title": title,
                             "year": year, "license": f"CC {lic.upper()}" if lic != "no declarada" else lic,
                             "structured": structured, "abstract_en": abstracts.get("en"),
                             "register": "resumen_academico"}}, ensure_ascii=False) + "\n")
                out.flush()
                per_journal[issn] = per_journal.get(issn, 0) + 1
                kept += 1
            print(f"{col}: {kept} resúmenes (intentados {tried})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
