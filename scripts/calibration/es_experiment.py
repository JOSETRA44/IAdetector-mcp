#!/usr/bin/env python3
"""Experimento: ¿qué mejora de verdad el perfil español fuera del corpus?

Dos palancas, medidas por separado y juntas, siempre con umbral 0,5 y sobre
held-out que NO se usan para ajustar nada (ni pesos, ni C, ni umbral):
  * DATOS: registros humanos nuevos (noticias FakeDeS, medios del grupo A) y
    generadores nuevos (pool de entrenamiento ALIA, disjunto del de evaluación).
  * RASGOS: señal estilométrica (es_stylometry.py) apilada sobre las 7 señales.

Variantes:
  V0  producción (EnsembleWeightsEs.json tal cual).
  V1  7 señales; corpus 2.1 + noticias A.
  V2  7 señales + estilometría; corpus 2.1.
  V3  7 señales + estilometría; corpus 2.1 + noticias A.
  V4  7 señales + estilometría; corpus 2.1 + noticias A + ALIA-train (4 gen.).
  V5  7 señales (sin estilometría); mismos datos que V4 (¿los datos solos bastan?).
  V6  ELEGIDA en dev (es_tune_dev.py; regla: máxima detección LOGO con FP dev
      ≤ 5 %): V4 con class_weight='balanced' y aumento por longitud (cada texto
      de entrenamiento suma una copia recortada a 60-150 palabras, mismo grupo).
Sección LOGO: V4 dejando fuera de entrenamiento un generador ALIA cada vez y
evaluando SOLO en ese generador → generalización a un generador no visto cuando
el entrenamiento sí tiene diversidad.

Held-out humanos: Fase 3 Gutenberg; FakeDeS grupo B (medios no usados);
SciELO Perú (académico); tesis UCSM (pregrado, Arequipa); FakeDeS cortos.
Held-out IA: Fase 3 Muse Spark (no visto en ninguna variante); ALIA-eval por
generador (no visto en V0-V3; visto con muestras disjuntas en V4/V5); sondas.

La señal estilométrica es un modelo propio (StandardScaler + LR L2; C elegido
por GroupKFold interno SOLO sobre entrenamiento) y se apila con su predicción
FUERA DE FOLD, para que el ensemble no herede su sobreajuste.

Uso: python es_experiment.py <dir_heldout> [--write-candidate <dir>] [--json <salida>]
"""
import argparse
import json
import random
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
from es_error_analysis import PROD, load_corpus  # noqa: E402
from es_features import SIGNALS, analyze, iter_hc3, logit_prob, split_sentences, split_words  # noqa: E402
from es_stylometry import features, has_data, model_document  # noqa: E402

DATA = HERE / "data" / "es"
CS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
ALIA_GENS = ["phi-4", "Qwen3.6-35B-A3B", "kimi-k2.6", "gemma-4-31B-it"]


def load(path, origin_key=None, default_origin=None):
    if not Path(path).exists():
        return []
    out = []
    for _, label, text, raw in iter_hc3(path):
        meta = raw.get("meta", {})
        out.append({"group": raw["question"], "label": label, "text": text, "meta": meta,
                    "origin": meta.get(origin_key) if origin_key else default_origin})
    return out


def prep(rows):
    for r in rows:
        if "feats" not in r:
            r["feats"] = analyze(r["text"])
            r["base"] = [r["feats"][s][0] for s in SIGNALS]
            r["style"] = features(r["text"])


def style_model(c, cw=None):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight=cw))


def choose_c(x, y, g, cw=None):
    best = None
    for c in CS:
        p = cross_val_predict(style_model(c, cw), x, y, cv=GroupKFold(5), groups=g,
                              method="predict_proba")[:, 1]
        ll = -np.mean(np.log(np.where(np.array(y) == 1, p, 1 - p).clip(1e-9)))
        if best is None or ll < best[1]:
            best = (c, ll)
    return best[0]


def truncated_copy(r, rng):
    """Copia recortada a las primeras oraciones (60-150 palabras), mismo grupo."""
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


def with_short(rows, seed=9):
    rng = random.Random(seed)
    extra = [t for t in (truncated_copy(r, rng) for r in rows) if t]
    prep(extra)
    return rows + extra


def fit(train, use_style, c=None, cw=None):
    y = [r["label"] for r in train]
    g = [r["group"] for r in train]
    xb = np.array([r["base"] for r in train])
    model = {"style": None, "C": None}
    if use_style:
        xs = np.array([r["style"] for r in train])
        model["C"] = c or choose_c(xs, y, g, cw)
        oof_style = cross_val_predict(style_model(model["C"], cw), xs, y, cv=GroupKFold(5),
                                      groups=g, method="predict_proba")[:, 1]
        model["style"] = style_model(model["C"], cw).fit(xs, y)
        xb = np.column_stack([xb, oof_style])
    ens = LogisticRegression(max_iter=2000, class_weight=cw)
    model["oof"] = cross_val_predict(ens, xb, y, cv=GroupKFold(5), groups=g,
                                     method="predict_proba")[:, 1]
    model["ens"] = ens.fit(xb, y)
    model["y"] = np.array(y)
    return model


def predict(model, rows, prod):
    if not rows:
        return []
    if model is None:
        return [logit_prob(r["feats"], prod) for r in rows]
    xb = np.array([r["base"] for r in rows])
    if model["style"] is not None:
        ps = model["style"].predict_proba(np.array([r["style"] for r in rows]))[:, 1]
        ps = np.where([has_data(r["text"]) for r in rows], ps, 0.5)
        xb = np.column_stack([xb, ps])
    return list(model["ens"].predict_proba(xb)[:, 1])


def rate(rows, probs, label):
    v = [p for r, p in zip(rows, probs) if r["label"] == label]
    k = int(sum(p >= 0.5 for p in v))
    return k, len(v)


def fmt(k, n):
    return f"{k:3d}/{n:3d} = {k / n:6.1%}" if n else "-"


def write_candidate(d, m, train, results):
    """Escribe SpanishStylometry.json, EnsembleWeightsEs.json y el rango humano de la señal."""
    d.mkdir(parents=True, exist_ok=True)
    scaler = m["style"].named_steps["standardscaler"]
    lr = m["style"].named_steps["logisticregression"]
    tot = results["V6 ELEGIDA: V4 balanceada + aumento corto"]["TOTAL"]
    style_doc = model_document(scaler.mean_, scaler.scale_, lr.coef_[0], lr.intercept_[0],
                               version="2.2-experimento-2026-12-18",
                               extra={"trainedOn": {"samples": int(len(m["y"])), "C": m["C"],
                                                    "classWeight": "balanced",
                                                    "script": "scripts/calibration/es_experiment.py"}})
    json.dump(style_doc, open(d / "SpanishStylometry.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    names = SIGNALS + ["es-stylometry"]
    acc = float(np.mean((m["oof"] >= 0.5) == m["y"]))
    weights_doc = {
        "intercept": float(m["ens"].intercept_[0]),
        "weights": {n: float(c) for n, c in zip(names, m["ens"].coef_[0])},
        "trainedOn": {"samples": int(len(m["y"])), "cvAccuracy": acc},
        "evaluation": {
            "method": ("GroupKFold(5) por grupo, fuera de fold; estilometría apilada fuera de fold; "
                       "class_weight=balanced; aumento por longitud (copias de 60-150 palabras)"),
            "groupedByQuestion": {"accuracy": acc, "auroc": float(roc_auc_score(m["y"], m["oof"]))},
            "heldOut": {"humanFalsePositives": f"{tot['fp']}/{tot['n_h']}",
                        "aiDetected": f"{tot['det']}/{tot['n_ai']}", "auroc": round(tot["auroc"], 4),
                        "note": "Python (réplica); ver INFORME del 2026-12-18 para el motor real"}},
    }
    json.dump(weights_doc, open(d / "EnsembleWeightsEs.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    # Rango humano de referencia de la señal: predicción FUERA DE FOLD sobre los humanos
    # de entrenamiento (la in-sample sería optimista).
    y = [r["label"] for r in train]
    g = [r["group"] for r in train]
    xs = np.array([r["style"] for r in train])
    oof = cross_val_predict(style_model(m["C"], "balanced"), xs, y, cv=GroupKFold(5), groups=g,
                            method="predict_proba")[:, 1]
    hum = np.sort([p for p, yy in zip(oof, y) if yy == 0])
    rng = {"p10": round(float(np.percentile(hum, 10)), 6), "median": round(float(np.percentile(hum, 50)), 6),
           "p90": round(float(np.percentile(hum, 90)), 6), "samples": int(len(hum))}
    json.dump(rng, open(d / "es-stylometry_human_range.json", "w"), indent=2)
    print(f"\nCandidato V6 escrito en {d} (rango humano es-stylometry: {rng})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout_dir")
    ap.add_argument("--write-candidate")
    ap.add_argument("--json")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    H = Path(args.heldout_dir)
    prod = json.load(open(PROD))

    corpus = load_corpus()
    fakedes = load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(args.seed).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    news_a = [r for r in fakedes if r["meta"]["source"] in group_a]
    news_b = [r for r in fakedes if r["meta"]["source"] not in group_a]
    alia_train = load(H / "train_alia.jsonl", origin_key="generator")
    alia_eval = load(H / "ai_alia.jsonl", origin_key="generator")
    f3 = load(DATA / "es_eval.jsonl", default_origin="f3")

    human_sets = {
        "Fase 3 Gutenberg (clásicos)": [r for r in f3 if r["label"] == 0],
        "FakeDeS grupo B (noticias)": news_b,
        "SciELO Perú (académico)": load(H / "human_scielo_pe.jsonl", default_origin="scielo"),
        "Tesis UCSM (pregrado, Arequipa)": load(H / "human_ucsm_tesis.jsonl", default_origin="ucsm"),
    }
    short_sets = {"FakeDeS cortos <200 pal.": load(H / "human_fakedes_cortos.jsonl", default_origin="short")}
    ai_sets = {"Fase 3 Muse Spark": [r for r in f3 if r["label"] == 1]}
    for gen in ALIA_GENS:
        ai_sets[f"ALIA {gen}"] = [r for r in alia_eval if r["origin"] == gen]
    probes = {f"sonda {p.stem[6:]}": load(p, default_origin=p.stem) for p in sorted(H.glob("probe_*.jsonl"))}

    for rows in [corpus, fakedes, alia_train, alia_eval, f3] + list(human_sets.values()) \
            + list(short_sets.values()) + list(probes.values()):
        prep(rows)
    print(f"Entrenamiento posible: corpus 2.1 = {len(corpus)}; noticias A = {len(news_a)} "
          f"({len(group_a)} medios); ALIA-train = {len(alia_train)}. Noticias B = {len(news_b)} "
          f"({len(outlets) - len(group_a)} medios).")
    print("Held-out: " + "; ".join(f"{k} n={len(v)}" for k, v in {**human_sets, **short_sets, **ai_sets}.items()))

    variants = {
        "V0 producción": None,
        "V1 7 señales | +noticias A": fit(corpus + news_a, False),
        "V2 +estilometría | corpus 2.1": fit(corpus, True),
        "V3 +estilometría | +noticias A": fit(corpus + news_a, True),
        "V4 +estilometría | +noticias A +ALIA": fit(corpus + news_a + alia_train, True),
        "V5 7 señales | +noticias A +ALIA": fit(corpus + news_a + alia_train, False),
        "V6 ELEGIDA: V4 balanceada + aumento corto": fit(with_short(corpus + news_a + alia_train), True, cw="balanced"),
    }
    results = {}
    for name, model in variants.items():
        res = {}
        hdr = f"\n## {name}"
        if model is not None:
            acc = np.mean((model["oof"] >= 0.5) == model["y"])
            hdr += (f"  [C={model['C']}] " if model["C"] else "  ") + \
                f"GroupKFold interno: acc={acc:.4f} AUROC={roc_auc_score(model['y'], model['oof']):.4f}"
        print(hdr)
        hum_all, ai_all, ph_all, pa_all = [], [], [], []
        for hname, rows in {**human_sets, **short_sets}.items():
            if not rows:
                continue
            p = predict(model, rows, prod)
            k, n = rate(rows, p, 0)
            res[hname] = {"fp": k, "n": n}
            print(f"  FP        {hname:34s} {fmt(k, n)}")
            if hname in human_sets:
                hum_all += rows
                ph_all += p
        for aname, rows in {**ai_sets, **probes}.items():
            if not rows:
                continue
            p = predict(model, rows, prod)
            lab = rows[0]["label"]
            k, n = rate(rows, p, lab)
            res[aname] = {("det" if lab else "fp"): k, "n": n}
            print(f"  {'detección' if lab else 'FP       '} {aname:34s} {fmt(k, n)}")
            if aname in ai_sets:
                ai_all += rows
                pa_all += p
        kf, nf = rate(hum_all, ph_all, 0)
        kd, nd = rate(ai_all, pa_all, 1)
        auc = roc_auc_score([0] * len(ph_all) + [1] * len(pa_all), ph_all + pa_all)
        res["TOTAL"] = {"fp": kf, "n_h": nf, "det": kd, "n_ai": nd, "auroc": float(auc)}
        print(f"  TOTAL held-out: FP {fmt(kf, nf)} | detección {fmt(kd, nd)} | AUROC {auc:.4f}")
        results[name] = res

    print("\n## LOGO: config. V6 (balanceada + aumento corto) sin un generador ALIA, evaluada solo en ese generador")
    logo = {}
    for gen in ALIA_GENS:
        for use_style in (False, True):
            m = fit(with_short(corpus + news_a + [r for r in alia_train if r["origin"] != gen]),
                    use_style, cw="balanced")
            rows = ai_sets[f"ALIA {gen}"]
            kd, nd = rate(rows, predict(m, rows, prod), 1)
            hum = [r for v in human_sets.values() for r in v]
            kf, nf = rate(hum, predict(m, hum, prod), 0)
            tag = "+estilometría" if use_style else "7 señales    "
            logo[f"{gen} {tag}"] = {"det": kd, "n": nd, "fp": kf, "n_h": nf}
            print(f"  fuera: {gen:16s} {tag} detección {fmt(kd, nd)} | FP humanos held-out {fmt(kf, nf)}")
    results["LOGO"] = logo

    if args.json:
        json.dump(results, open(args.json, "w"), indent=1, ensure_ascii=False)
    if args.write_candidate:
        write_candidate(Path(args.write_candidate), variants["V6 ELEGIDA: V4 balanceada + aumento corto"],
                        with_short(corpus + news_a + alia_train), results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
