#!/usr/bin/env python3
"""Elección de variante del experimento SOLO con datos de desarrollo (dev).

Dev = noticias FakeDeS grupo B (FP), noticias FakeDeS cortas (FP, longitud) y la
detección LOGO sobre ALIA (generador fuera del entrenamiento). El test final
(SciELO, tesis UCSM, Gutenberg, Muse Spark y sondas) NO se mira aquí: se reporta
una sola vez con es_experiment.py para la variante elegida.

Alternativas (todas con estilometría apilada):
  base       V4 tal cual (pesos unitarios; ALIA 150/generador).
  balanced   class_weight='balanced' en estilometría y ensemble.
  alia60     ALIA 60/generador (clases más equilibradas sin reponderar).
  bal+short  balanced + aumento por longitud: cada texto de entrenamiento suma
             una copia recortada a sus primeras oraciones (60-150 palabras),
             en el MISMO grupo (no cruza folds).
"""
import random
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as E  # noqa: E402
from es_error_analysis import load_corpus  # noqa: E402
from es_features import split_sentences, split_words  # noqa: E402


def truncated_copy(r, rng):
    sents = split_sentences(r["text"])
    target = rng.randint(60, 150)
    acc = []
    for s in sents:
        if len(split_words(" ".join(acc + [s]))) > target and acc:
            break
        acc.append(s)
    t = " ".join(acc)
    if len(split_words(t)) < 50 or t == r["text"]:
        return None
    return {**{k: v for k, v in r.items() if k not in ("feats", "base", "style")}, "text": t}


def fit_cw(train, cw):
    """Como E.fit con estilometría, pero con class_weight configurable."""
    y = [r["label"] for r in train]
    g = [r["group"] for r in train]
    xs = np.array([r["style"] for r in train])
    best = None
    for c in E.CS:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight=cw))
        p = cross_val_predict(m, xs, y, cv=GroupKFold(5), groups=g, method="predict_proba")[:, 1]
        ll = -np.mean(np.log(np.where(np.array(y) == 1, p, 1 - p).clip(1e-9)))
        if best is None or ll < best[1]:
            best = (c, ll, p)
    c, _, oof_style = best
    sm = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight=cw)).fit(xs, y)
    xb = np.column_stack([np.array([r["base"] for r in train]), oof_style])
    ens = LogisticRegression(max_iter=2000, class_weight=cw)
    oof = cross_val_predict(ens, xb, y, cv=GroupKFold(5), groups=g, method="predict_proba")[:, 1]
    return {"style": sm, "C": c, "ens": ens.fit(xb, y), "oof": oof, "y": np.array(y)}


def main():
    H = Path(sys.argv[1])
    rng = random.Random(9)
    corpus = load_corpus()
    fakedes = E.load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(5).shuffle(outlets)  # misma partición que es_experiment.py
    group_a = set(outlets[: len(outlets) // 2])
    news_a = [r for r in fakedes if r["meta"]["source"] in group_a]
    news_b = [r for r in fakedes if r["meta"]["source"] not in group_a]
    short_news = E.load(H / "human_fakedes_cortos.jsonl", default_origin="short")
    alia_train = E.load(H / "train_alia.jsonl", origin_key="generator")
    alia_eval = E.load(H / "ai_alia.jsonl", origin_key="generator")
    for rows in (corpus, fakedes, short_news, alia_train, alia_eval):
        E.prep(rows)
    by_gen = {g: [r for r in alia_train if r["origin"] == g] for g in E.ALIA_GENS}
    alia60 = [r for g in E.ALIA_GENS for r in by_gen[g][:60]]

    def with_short(rows):
        extra = [t for t in (truncated_copy(r, rng) for r in rows) if t]
        E.prep(extra)
        return rows + extra

    configs = {
        "base": (lambda alia: corpus + news_a + alia, None, alia_train),
        "balanced": (lambda alia: corpus + news_a + alia, "balanced", alia_train),
        "alia60": (lambda alia: corpus + news_a + alia, None, alia60),
        "bal+short": (lambda alia: with_short(corpus + news_a + alia), "balanced", alia_train),
    }
    for name, (make, cw, alia_pool) in configs.items():
        m = fit_cw(make(alia_pool), cw)
        acc = np.mean((m["oof"] >= 0.5) == m["y"])
        fp_b = E.rate(news_b, E.predict(m, news_b, None), 0)
        fp_s = E.rate(short_news, E.predict(m, short_news, None), 0)
        line = (f"{name:10s} C={m['C']:<6} interno acc={acc:.4f} AUROC={roc_auc_score(m['y'], m['oof']):.4f} | "
                f"dev FP noticias B {E.fmt(*fp_b)} | FP noticias cortas {E.fmt(*fp_s)}")
        print(line)
        dets, fps = [], []
        for gen in E.ALIA_GENS:
            pool = [r for r in alia_pool if r["origin"] != gen]
            lm = fit_cw(make(pool), cw)
            rows = [r for r in alia_eval if r["origin"] == gen]
            dets.append(E.rate(rows, E.predict(lm, rows, None), 1))
            fps.append(E.rate(news_b, E.predict(lm, news_b, None), 0))
        print("           LOGO detección: " + ", ".join(f"{g.split('-')[0]} {k}/{n}" for g, (k, n) in zip(E.ALIA_GENS, dets))
              + f" | total {sum(k for k, _ in dets)}/{sum(n for _, n in dets)}"
              + f" | FP noticias B medio {np.mean([k / n for k, n in fps]):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
