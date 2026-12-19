#!/usr/bin/env python3
"""Diagnóstico (fuera de la regla, no elige nada): qué textos humanos del banco V6 pasan
a FP cuando se añade el bloque humanizado (completo h=1,0 y h=2,0 de es_siguiente_experiment.py).

Uso: python -I es_siguiente_diag_fp.py <heldout_v6> <fase_hc_heldout> <corpus.jsonl> <ai_resumenes.jsonl>
"""
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import load_corpus  # noqa: E402
from es_hc_eval import humanized_sets  # noqa: E402
from es_pesos_experiment import load_block, predict  # noqa: E402
from es_siguiente_experiment import fit_model, fold_of  # noqa: E402


def main():
    H, F = Path(sys.argv[1]), Path(sys.argv[2])
    corpus = load_corpus()
    fakedes = X.load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    news_a = [r for r in fakedes if r["meta"]["source"] in group_a]
    news_b = [r for r in fakedes if r["meta"]["source"] not in group_a]
    alia_train = X.load(H / "train_alia.jsonl", origin_key="generator")
    f3 = X.load(X.DATA / "es_eval.jsonl", default_origin="f3")
    bank_h = ([("Gutenberg", r) for r in f3 if r["label"] == 0] + [("FakeDeS B", r) for r in news_b]
              + [("SciELO Perú", r) for r in X.load(H / "human_scielo_pe.jsonl")]
              + [("Tesis UCSM", r) for r in X.load(H / "human_ucsm_tesis.jsonl")])
    rows_h = [r for _, r in bank_h]
    hs, ai = load_block(sys.argv[3], sys.argv[4])
    summ = [r for r in hs + ai if r["split"] == "train"]
    src_group = {f"c21:{r['origin']}:{r['group']}": r["group"] for r in corpus if r["label"] == 1}
    src_group.update({r["group"]: r["group"] for r in alia_train})
    hum = [{"group": src_group[r["meta"]["source_id"]], "label": 1, "text": r["text"], "meta": r["meta"],
            "fold": fold_of(r["meta"]["source_id"])} for r in humanized_sets(F) if r["split"] in ("train", "dev")]
    for rows in (corpus, news_a, alia_train, rows_h, summ, hum):
        X.prep(rows)
    base = X.with_short(corpus + news_a + alia_train)
    cache = {}
    prod = fit_model("completo", base, summ, [], 0.0, None, cache, ("prod",))
    p0 = predict(prod, rows_h)
    for h in (1.0, 2.0):
        m = fit_model("completo", base, summ, hum, h, prod, cache, ("all", h))
        p1 = predict(m, rows_h)
        print(f"\n## completo h={h}: FP {int((p1 >= .5).sum())} (producción {int((p0 >= .5).sum())})")
        for (src, r), a, b in zip(bank_h, p0, p1):
            if (a >= .5) != (b >= .5):
                kind = "NUEVO FP" if b >= .5 else "FP retirado"
                t = " ".join(r["text"].split())
                print(f"  {kind:11s} {src:11s} p {a:.2f}→{b:.2f} | {len(t.split())} pal. | "
                      f"{r['meta'].get('source', '')} | {t[:260]}…")
        print(f"  Δp medio en humanos del banco: {np.mean(p1 - p0):+.3f}; humanos con p ≥ 0,3: "
              f"{int((p0 >= .3).sum())} → {int((p1 >= .3).sum())}")


if __name__ == "__main__":
    sys.exit(main())
