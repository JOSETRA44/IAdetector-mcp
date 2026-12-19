#!/usr/bin/env python3
"""Fase humanizado/cortos: medición del perfil español V6 (y de candidatos) en conjuntos nuevos.

Particiones FIJADAS ANTES de mirar ninguna cifra (2026-12-18):
  * Resúmenes SciELO: dev = colecciones chl, col, arg; test = el resto (per, mex, esp, ury,
    cub, ven, cri).
  * Resúmenes de tesis UCSM, ALIA cortos nativos: dev = sha1(id) % 3 == 0; test = el resto.
  * Resúmenes de IA: la partición de su resumen humano emparejado (mismo título).
  * FakeDeS cortos: dev (ya lo era en V6).
  * Humanizado: hum_test_* (reescrituras de textos IA del test V6) → solo test;
    hum_train_* (reescrituras de textos IA del entrenamiento V6) → entrenamiento;
    dentro de él, dev = sha1(source_id) % 3 == 0.
  * Banco V6 (test reservado del informe anterior): igual que es_experiment.py.
Umbral 0,5 fijo.

Uso: python -I es_hc_eval.py <dir_heldout_v6> <dir_fase_hc> [--split dev|test|all]
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import iter_hc3, split_words  # noqa: E402

SCIELO_DEV = {"chl", "col", "arg"}


def h3(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16) % 3 == 0


def load(path):
    if not Path(path).exists():
        return []
    return [{"id": raw["question"], "label": label, "text": text, "meta": raw.get("meta", {})}
            for _, label, text, raw in iter_hc3(path)]


def split_of(row, human_split=None):
    rid, m = row["id"], row["meta"]
    if rid.startswith("scielo-abs:"):
        return "dev" if m["collection"] in SCIELO_DEV else "test"
    if rid.startswith("ai-abs:"):
        return human_split[m["paired_with"]]
    if rid.startswith("hum:"):
        if m["source_split"] == "test":
            return "test"
        return "dev" if h3(m["source_id"]) else "train"
    return "dev" if h3(rid) else "test"


def short_sets(F, H):
    """Conjuntos cortos nativos con su partición."""
    sets = {
        "humano: resúmenes SciELO": load(F / "human_scielo_resumenes.jsonl"),
        "humano: resúmenes tesis UCSM": load(F / "human_ucsm_resumenes.jsonl"),
        "IA: ALIA cortos nativos": load(F / "ai_alia_cortos.jsonl"),
        "IA: resúmenes (mismo título)": load(F / "ai_resumenes_ucsm.jsonl") + load(F / "ai_resumenes_scielo.jsonl"),
    }
    human_split = {}
    for name in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM"):
        for r in sets[name]:
            r["split"] = split_of(r)
            human_split[r["id"]] = r["split"]
    for name in ("IA: ALIA cortos nativos", "IA: resúmenes (mismo título)"):
        for r in sets[name]:
            r["split"] = split_of(r, human_split)
    fk = load(H / "human_fakedes_cortos.jsonl")
    for r in fk:
        r["split"] = "dev"
    sets["humano: noticias FakeDeS cortas"] = fk
    return sets


def humanized_sets(F):
    rows = []
    for p in sorted(F.glob("hum_*.jsonl")):
        for r in load(p):
            r["split"] = split_of(r)
            rows.append(r)
    return rows


def bucket(n):
    return "<60" if n < 60 else "60-99" if n < 100 else "100-139" if n < 140 else "140-200" if n <= 200 else ">200"


def rate(ps, label):
    k = sum((p >= 0.5) == bool(label) for p in ps)
    return k, len(ps)


def fmt(k, n):
    return f"{k:3d}/{n:3d} = {k / n:6.1%}" if n else "      -       "


def report_short(score, sets, split):
    out = {}
    print(f"\n### Cortos nativos (partición: {split})")
    for name, rows in sets.items():
        rows = [r for r in rows if split == "all" or r["split"] == split]
        if not rows:
            continue
        label = rows[0]["label"]
        ps = [score(r["text"]) for r in rows]
        k, n = rate(ps, label)
        kind = "detección" if label else "FP"
        print(f"  {kind:9s} {name:34s} {fmt(k if label else n - k, n)}")
        out[name] = {"k": k if label else n - k, "n": n, "kind": kind}
        by = defaultdict(list)
        for r, p in zip(rows, ps):
            by[bucket(len(split_words(r["text"])))].append(p)
            if "structured" in r["meta"]:
                by["estructurado" if r["meta"]["structured"] else "no estructurado"].append(p)
        for b in ["<60", "60-99", "100-139", "140-200", ">200", "estructurado", "no estructurado"]:
            if b in by:
                kb, nb = rate(by[b], label)
                print(f"      {b:16s} {fmt(kb if label else nb - kb, nb)}")
    return out


def report_humanized(score, rows, split):
    print(f"\n### Humanizado (partición: {split})")
    rows = [r for r in rows if split == "all" or r["split"] == split]
    cells = defaultdict(list)
    for r in rows:
        p = score(r["text"])
        m = r["meta"]
        cells[(m["humanizer"], m["strategy"])].append(p)
        cells[("todos", m["strategy"])].append(p)
        cells[("fuente", m["source_generator"])].append(p)
    out = {}
    for key in sorted(cells):
        k, n = rate(cells[key], 1)
        print(f"  detección {key[0]:7s} {key[1]:18s} {fmt(k, n)}")
        out[f"{key[0]}|{key[1]}"] = {"k": k, "n": n}
    return out


def main():
    from es_v6 import V6
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout")
    ap.add_argument("fase")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    H, F = Path(args.heldout), Path(args.fase)
    v6 = V6()
    report_short(v6.prob, short_sets(F, H), args.split)
    report_humanized(v6.prob, humanized_sets(F), "train" if args.split == "dev" else args.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
