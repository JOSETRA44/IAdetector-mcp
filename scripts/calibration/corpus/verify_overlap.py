#!/usr/bin/env python3
"""Verificación independiente de solape cero del corpus de resúmenes.

Relee el corpus construido y TODOS los conjuntos previos (heldout/ banco V6 y
sondas, fase-hc/heldout/ dev/test/pool/bilingüe/humanizado, data/es/ del repo,
FakeDeS crudo) y comprueba, texto a texto: id de origen, hash normalizado,
título normalizado y similitud de shingles (Jaccard/contención, umbrales de
dedup.py). También duplicados internos. Sale con código 1 si hay algún solape.

Uso: python3 -I corpus/verify_overlap.py <corpus.jsonl> --prior-workdir <W>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import fakedes_texts, iter_prior_texts, prior_files, prior_ids  # noqa: E402
from dedup import OverlapIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--prior-workdir", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.corpus, encoding="utf-8") if l.strip()]

    idx = OverlapIndex()
    n_prior = 0
    for f in prior_files(args.prior_workdir, HERE.parent):
        for rid, text, title in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text, title)
            n_prior += 1
        for i in prior_ids(f):
            idx.ids.setdefault(i, f"{f.name}:<id>")
    for rid, text, title in fakedes_texts(args.prior_workdir):
        idx.add(f"fakedes:{rid}", text, title)
        n_prior += 1

    hits = []
    maxj = maxc = 0.0
    for r in rows:
        m = r["meta"]
        reasons, j, c, w = idx.check(r["human_answers"][0], title=m.get("title"),
                                     src_id=r["question"].split(":", 1)[-1])
        maxj = max(maxj, j); maxc = max(maxc, c)
        if reasons:
            hits.append((r["question"], reasons))
    print(f"previos indexados: {n_prior} textos")
    print(f"corpus: {len(rows)} textos; solapes con previos: {len(hits)}")
    print(f"similitud máxima contra previos: Jaccard {maxj:.3f}, contención {maxc:.3f} (umbrales 0,5 / 0,6)")
    for q, h in hits[:20]:
        print("  SOLAPE", q, h)

    internal = OverlapIndex()
    dups = 0
    for r in rows:
        if internal.check(r["human_answers"][0], title=r["meta"].get("title"),
                          src_id=r["question"].split(":", 1)[-1])[0]:
            dups += 1
        internal.add(r["question"], r["human_answers"][0], r["meta"].get("title"))
    print(f"duplicados internos: {dups}")
    sys.exit(1 if hits or dups else 0)


if __name__ == "__main__":
    main()
