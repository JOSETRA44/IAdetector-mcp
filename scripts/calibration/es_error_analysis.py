#!/usr/bin/env python3
"""Análisis de errores del perfil español por segmentos (Fase 2.2 de análisis).

Reproduce el ajuste del perfil (LogisticRegression, pesos unitarios, GroupKFold(5)
por grupo-tema) sobre el corpus 2.1 y desglosa las predicciones FUERA DE FOLD por
procedencia (Wikipedia, cada obra clásica, cada generador), longitud, número de
oraciones y longitud media de oración. Añade el held-out de la Fase 3 (Muse Spark)
puntuado con los pesos de producción.

Necesita scikit-learn (venv de calibración). Uso:
  python es_error_analysis.py [--weights ../../src/.../EnsembleWeightsEs.json]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import SIGNALS, analyze, iter_hc3, logit_prob  # noqa: E402

GENERATORS = ["gemini", "chatgpt", "claude"]  # orden de chatgpt_answers (procedencia 2.1)
DATA = HERE / "data" / "es"
# Perfil de PRODUCCIÓN v1.1.0 (Fase 2.1). En la rama del experimento, src/ ya lleva el
# candidato; la línea base debe medirse siempre contra el perfil publicado, archivado aquí
# (idéntico byte a byte en pesos al EnsembleWeightsEs.json de v1.1.0).
PROD = HERE / "EnsembleWeightsEs_21_candidate.json"


def load_corpus():
    """Filas con texto, etiqueta, grupo único y procedencia fina."""
    rows, offset = [], 0
    for i in (1, 2, 3):
        max_q = 0
        for qid, label, text, raw in iter_hc3(DATA / f"train_es_part{i}_21.jsonl"):
            max_q = max(max_q, qid)
            q = raw["question"]
            if label == 1:
                idx = sum(1 for r in rows if r["group"] == qid + offset and r["label"] == 1)
                origin = GENERATORS[idx]
            elif q.startswith("wiki:"):
                origin = "wikipedia"
            else:
                origin = q.split("_")[0]  # quijote / regenta / lazarillo
            rows.append({"group": qid + offset, "label": label, "text": text, "origin": origin})
        offset += max_q
    return rows


def matrix(rows):
    return [[r["feats"][s][0] for s in SIGNALS] for r in rows]


def oof_probs(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    x = matrix(rows)
    y = [r["label"] for r in rows]
    g = [r["group"] for r in rows]
    return cross_val_predict(LogisticRegression(max_iter=2000), x, y, cv=GroupKFold(5),
                             groups=g, method="predict_proba")[:, 1]


def summarize(title, items, key):
    print(f"\n### {title}")
    print(f"{'segmento':24s} {'n':>4s} {'humanos':>8s} {'FP':>9s} {'IA':>5s} {'detect.':>9s} {'casi(0.35-0.65)':>16s}")
    buckets = {}
    for it in items:
        buckets.setdefault(key(it), []).append(it)
    for k in sorted(buckets, key=str):
        b = buckets[k]
        hum = [it for it in b if it["label"] == 0]
        ai = [it for it in b if it["label"] == 1]
        fp = sum(it["p"] >= 0.5 for it in hum)
        det = sum(it["p"] >= 0.5 for it in ai)
        near = sum(0.35 <= it["p"] < 0.65 for it in b)
        fps = f"{fp}/{len(hum)}" if hum else "-"
        dets = f"{det}/{len(ai)}" if ai else "-"
        print(f"{str(k):24s} {len(b):4d} {len(hum):8d} {fps:>9s} {len(ai):5d} {dets:>9s} {near:16d}")


def bucket_words(it):
    w = it["feats"]["_words"]
    return "<200" if w < 200 else "200-249" if w < 250 else "250-299" if w < 300 else "300+"


def bucket_sent(it):
    s = it["feats"]["_sentences"]
    return "a) <5 (sin burstiness)" if s < 5 else "b) 5-8" if s <= 8 else "c) 9-12" if s <= 12 else "d) 13+"


def bucket_msl(it):
    m = it["feats"].get("_mean_sentence_len")
    if m is None:
        return "z) sin dato"
    return "a) <18" if m < 18 else "b) 18-24" if m < 24 else "c) 24-30" if m < 30 else "d) 30+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROD))
    args = ap.parse_args()
    weights = json.load(open(args.weights))

    rows = load_corpus()
    for r in rows:
        r["feats"] = analyze(r["text"])
    oof = oof_probs(rows)
    for r, p in zip(rows, oof):
        r["p"] = float(p)

    print(f"Corpus 2.1: {len(rows)} textos; predicciones fuera de fold (GroupKFold(5), pesos unitarios)")
    summarize("Por procedencia", rows, lambda it: it["origin"])
    summarize("Por longitud en palabras", rows, bucket_words)
    summarize("Por número de oraciones", rows, bucket_sent)
    summarize("Por longitud media de oración (palabras)", rows, bucket_msl)

    # Held-out Fase 3 con los pesos de producción
    held = []
    for _, label, text, raw in iter_hc3(DATA / "es_eval.jsonl"):
        f = analyze(text)
        held.append({"label": label, "feats": f, "p": logit_prob(f, weights),
                     "origin": "muse_spark" if label else "gutenberg"})
    summarize("Held-out Fase 3 (pesos de producción)", held, lambda it: it["origin"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
