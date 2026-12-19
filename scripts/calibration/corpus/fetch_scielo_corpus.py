#!/usr/bin/env python3
"""Corpus de ENTRENAMIENTO: resúmenes en español de artículos SciELO publicados 2000-2021.

Muestrea, por colección, páginas aleatorias de identificadores de la API pública
ArticleMeta (procesados antes de abril de 2022) y se queda con artículos cuyo idioma
principal es el español, con año de publicación 2000-2021 y resumen en español de
60-300 palabras escrito en prosa. Tope por revista (ISSN) y por colección para que
ninguna fuente domine. Excluye en origen los pid ya usados en conjuntos previos
(--exclude, repetible); la deduplicación por texto la hace build_corpus.py.

Solo metadatos (no se descarga texto completo). La licencia por artículo se registra
tal como la declara ArticleMeta («no declarada» si falta): los textos NO se versionan.

Reanudable: si la salida existe, se conservan sus filas y se salta lo ya visto.
Uso:
  python3 -I fetch_scielo_corpus.py <salida.jsonl> [--collections arg,bol,...]
      [--per-collection 90] [--per-journal 4] [--seed 1218] [--prior-workdir ~/workspace/iadetector-espanol-2026-12-18] [--exclude x.jsonl ...]
Salida (HC3): {"question": "scielo-corpus:<col>:<pid>", "human_answers": [resumen], "meta": {...}}
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MAX_W, MIN_W, YEAR_MAX, YEAR_MIN, get, is_prose, looks_spanish,  # noqa: E402
                    prior_files, prior_ids, structured, tidy_abstract, words, clean)

API = "https://articlemeta.scielo.org/api/v1"
COLLECTIONS = ["arg", "bol", "chl", "col", "cri", "cub", "dom", "ecu", "esp", "mex", "per", "pry", "spa", "ury", "ven"]
KEEP_TYPES = {"research-article", "review-article", "case-report", "brief-report", "rapid-communication",
              "article-commentary", "other", ""}


def id_page(col, offset):
    url = f"{API}/article/identifiers/?collection={col}&from=2000-01-01&until=2022-03-31&limit=1000&offset={offset}"
    d = json.loads(get(url))
    return d["meta"]["total"], [o["code"] for o in d["objects"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--collections", default=",".join(COLLECTIONS))
    ap.add_argument("--per-collection", type=int, default=90)
    ap.add_argument("--per-journal", type=int, default=4)
    ap.add_argument("--pages", type=int, default=5, help="páginas aleatorias de 1000 ids por colección")
    ap.add_argument("--max-tries", type=int, default=600, help="artículos consultados como máximo por colección")
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--prior-workdir", help="carpeta de trabajo (heldout/, fase-hc/): excluye todos sus conjuntos")
    args = ap.parse_args()
    excluded = set()
    if args.prior_workdir:
        args.exclude += [str(f) for f in prior_files(args.prior_workdir, Path(__file__).resolve().parent.parent)]
    for p in args.exclude:
        excluded |= prior_ids(p)
    done, seen = [], set()
    if Path(args.out).exists():
        done = [json.loads(l) for l in open(args.out, encoding="utf-8") if l.strip()]
        seen = {r["question"].split(":")[-1] for r in done}
    log = open(args.out + ".log", "a", encoding="utf-8")
    out = open(args.out, "a", encoding="utf-8")
    for col in args.collections.split(","):
        rng = random.Random(f"{args.seed}:{col}")
        kept = sum(1 for r in done if r["meta"]["collection"] == col)
        per_journal = {}
        for r in done:
            if r["meta"]["collection"] == col:
                per_journal[r["meta"]["issn"]] = per_journal.get(r["meta"]["issn"], 0) + 1
        if kept >= args.per_collection:
            print(f"{col}: ya completa ({kept})", file=sys.stderr)
            continue
        try:
            total, first = id_page(col, 0)
        except Exception as e:  # noqa: BLE001
            print(f"{col}: sin identificadores ({e})", file=sys.stderr, flush=True)
            log.write(json.dumps({"col": col, "error": str(e)}) + "\n")
            continue
        offsets = list(range(0, total, 1000))
        rng.shuffle(offsets)
        ids = []
        for off in offsets[: args.pages]:
            try:
                ids += first if off == 0 else id_page(col, off)[1]
            except Exception as e:  # noqa: BLE001
                print(f"  {col} offset {off}: {e}", file=sys.stderr)
            time.sleep(args.sleep)
        ids = sorted(set(ids))
        rng.shuffle(ids)
        tried, reasons = 0, {}
        for pid in ids:
            if kept >= args.per_collection or tried >= args.max_tries:
                break
            if pid in excluded or pid in seen:
                continue
            issn = pid[1:10]
            if per_journal.get(issn, 0) >= args.per_journal:
                continue
            tried += 1
            try:
                meta = json.loads(get(f"{API}/article/?code={pid}&collection={col}&format=xylose"))
            except Exception as e:  # noqa: BLE001
                reasons["error"] = reasons.get("error", 0) + 1
                continue
            finally:
                time.sleep(args.sleep)
            seen.add(pid)
            art = meta.get("article", {})
            lang = (art.get("v40") or [{}])[0].get("_")
            try:
                year = int(str(meta.get("publication_year") or (art.get("v65") or [{}])[0].get("_", "0"))[:4])
            except ValueError:
                year = 0
            dtype = meta.get("document_type") or ""
            why = None
            if lang != "es":
                why = "idioma"
            elif not (YEAR_MIN <= year <= YEAR_MAX):
                why = "año"
            elif dtype not in KEEP_TYPES:
                why = "tipo"
            abstracts = {a.get("l"): a.get("a", "") for a in art.get("v83", []) if a.get("a")}
            es, trimmed = tidy_abstract(abstracts.get("es", "")) if not why else ("", False)
            n = words(es)
            if not why and not es:
                why = "sin_resumen"
            elif not why and not (MIN_W <= n <= MAX_W):
                why = "longitud"
            elif not why and (not is_prose(es) or not looks_spanish(es)):
                why = "no_prosa_o_idioma"
            if why:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            journal = ((meta.get("title") or {}).get("v100") or [{"_": "?"}])[0]["_"]
            titles = {t.get("l"): clean(t.get("_", "")) for t in art.get("v12", [])}
            lic = meta.get("license")
            row = {"question": f"scielo-corpus:{col}:{pid}", "human_answers": [es],
                   "meta": {"source_kind": "scielo", "source": f"scielo:{col}", "collection": col,
                            "journal": journal, "issn": issn, "group": f"issn:{issn}",
                            "title": titles.get("es") or next(iter(titles.values()), ""),
                            "year": year, "date_basis": "publication_year (ArticleMeta)",
                            "created_at": meta.get("created_at"), "processing_date": meta.get("processing_date"),
                            "doc_type": dtype or "desconocido",
                            "license": f"CC {lic.upper()}" if lic else "no declarada",
                            "url": f"https://articlemeta.scielo.org/api/v1/article/?code={pid}&collection={col}",
                            "structured": structured(es), "trimmed": trimmed, "words": n,
                            "register": "resumen_academico"}}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            per_journal[issn] = per_journal.get(issn, 0) + 1
            kept += 1
        msg = {"col": col, "kept": kept, "tried": tried, "ids_total": total, "rejected": reasons}
        log.write(json.dumps(msg, ensure_ascii=False) + "\n")
        log.flush()
        print(f"{col}: {kept} (consultados {tried}, de {total} ids) rechazos={reasons}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
