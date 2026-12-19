#!/usr/bin/env python3
"""Fase pesos/resúmenes: ¿baja el FP en resúmenes académicos sin romper V6?

Orden (fijada antes de ver datos): fase-pesos/orden.md del 2026-12-18. Este script
la aplica tal cual; la rejilla y la regla están escritas aquí abajo y no se tocan.

Base de entrenamiento V6: corpus 2.1 + noticias FakeDeS grupo A + ALIA-train, con
aumento por longitud (copias de 60-150 palabras, mismo grupo) y class_weight
balanceado. Bloque nuevo «resúmenes»: los resúmenes humanos de train del corpus de
resúmenes (974) + los resúmenes de IA emparejados de train que existan. SIN aumento
por longitud (ya son cortos nativos).

Rejilla cerrada (9 variantes):
  modo  completo         estilometría y ensemble reajustados con el bloque
        solo_ensemble    estilometría = la instalada (SpanishStylometry.json), congelada;
                         se reajusta solo el ensemble
        solo_estilometria ensemble = el instalado (EnsembleWeightsEs.json), congelado;
                         se reentrena solo la señal es-stylometry con el bloque
  peso de muestra del bloque: 1,0 / 0,5 / 0,25

Pesos de muestra: fila base = 1, fila del bloque = w. El equilibrio de clases se
calcula con los pesos (w_c = W/(2·W_c)), lo que con el bloque vacío o w=1 coincide
con class_weight='balanced' de sklearn. El peso de fila (sin el equilibrio de clases,
como en V6) se usa en el escalado; el peso completo, en la
elección de C (log-loss fuera de fold ponderada por w), en el OOF de la estilometría
que se apila y en el ajuste del ensemble.

Grupos (GroupKFold(5)): cada resumen humano, grupo por título normalizado (fuente+id
salvo títulos repetidos); el resumen IA comparte grupo con su humano emparejado.

Apilado en «solo_ensemble»: la entrada es-stylometry de cada fila de entrenamiento es
siempre fuera de muestra: filas base → el OOF de la estilometría V6 (el mismo con el
que se ajustó el ensemble instalado); filas del bloque → la estilometría instalada,
que nunca vio el bloque.

LOGO: se deja fuera un generador ALIA del entrenamiento (base) y se evalúa solo en
él. El componente «congelado» se rehace en cada pliegue con el procedimiento V6 sin
ese generador (si no, la estilometría/ensemble instalados, que sí lo vieron, filtran).

Regla de elección (orden.md; selección SOLO con validación + banco + LOGO + noticias
dev). Aceptable si frente a V6 cumple TODO:
  1. FP resúmenes validación (n=320) baja ≥ 10 pp.
  2. FP banco V6 ≤ 9/393.
  3. Detección banco V6 ≥ 120/138.
  4. Detección LOGO media ≥ 82 %.
  5. Detección resúmenes IA de validación ≥ V6 − 5 pp.
  6. FP noticias cortas dev ≤ V6 + 1 pp.
Gana la de menor FP validación; desempate: mayor detección IA validación. Si
ninguna pasa: sin candidato. Test 189 y humanizado test solo si hay candidato.

Uso:
  python -I es_pesos_experiment.py <heldout_v6> <fase_hc_heldout> <corpus.jsonl> <ai_resumenes.jsonl>
         [--json salida.json] [--write-candidate <dir>]
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import PROD, load_corpus  # noqa: E402
from es_features import SIGNALS, iter_hc3  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_stylometry import has_data, model_document  # noqa: E402
from es_v6 import STYLE, V6, WEIGHTS  # noqa: E402

ALIA_GENS = X.ALIA_GENS
MODES = ["completo", "solo_ensemble", "solo_estilometria"]
BLOCK_WEIGHTS = [1.0, 0.5, 0.25]
NAMES = SIGNALS + ["es-stylometry"]
V6_BANK = (9, 393, 128, 138)


# ----------------------------------------------------------------------------- utilidades
def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k:3d}/{n:3d} = {k / n:6.1%} [{lo:5.1%}–{hi:5.1%}]" if n else "-"


class BalancedWLR(ClassifierMixin, BaseEstimator):
    """LR con peso de fila y equilibrio de clases PONDERADO calculado en cada fit (como
    class_weight='balanced' de sklearn, que lo calcula con los conteos de cada pliegue):
    w_c = W/(2·W_c) sobre los pesos de fila del conjunto que recibe. Con w ≡ 1 es
    exactamente LogisticRegression(class_weight='balanced'). Si scale=True, antepone un
    StandardScaler ponderado solo por el peso de fila (V6 escala sin ponderar)."""

    def __init__(self, C=1.0, max_iter=100, scale=False):
        self.C = C
        self.max_iter = max_iter
        self.scale = scale

    def fit(self, x, y, sample_weight=None):
        y = np.asarray(y)
        wr = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        tot = wr.sum()
        cw = {c: tot / (2 * wr[y == c].sum()) for c in (0, 1)}
        sw = wr * np.array([cw[c] for c in y])
        self.scaler_ = StandardScaler().fit(x, sample_weight=wr) if self.scale else None
        xs = self.scaler_.transform(x) if self.scale else x
        self.lr_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(xs, y, sample_weight=sw)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, x):
        return self.lr_.predict_proba(self.scaler_.transform(x) if self.scale else x)

    def predict(self, x):
        return self.classes_[(self.predict_proba(x)[:, 1] >= 0.5).astype(int)]


def style_est(c):
    return BalancedWLR(C=c, max_iter=5000, scale=True)


def fit_style(train, w_row):
    """Estilometría ponderada: C por log-loss OOF ponderada por w_row; OOF apilable; modelo final."""
    y = np.array([r["label"] for r in train])
    g = [r["group"] for r in train]
    xs = np.array([r["style"] for r in train])
    wr = np.asarray(w_row, dtype=float)
    best = None
    for c in X.CS:
        p = cross_val_predict(style_est(c), xs, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                              params={"sample_weight": wr})[:, 1]
        ll = float(np.sum(wr * -np.log(np.where(y == 1, p, 1 - p).clip(1e-9))) / wr.sum())
        if best is None or ll < best[1]:
            best = (c, ll)
    c = best[0]
    oof = cross_val_predict(style_est(c), xs, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                            params={"sample_weight": wr})[:, 1]
    model = style_est(c).fit(xs, y, sample_weight=wr)
    return {"pipe": model, "C": c, "oof": oof}


def style_pred(pipe, rows, raw=False):
    ps = pipe.predict_proba(np.array([r["style"] for r in rows]))[:, 1]
    if raw:
        return ps
    return np.where([has_data(r["text"]) for r in rows], ps, 0.5)


def fit_ens(train, w_row, style_col):
    y = np.array([r["label"] for r in train])
    g = [r["group"] for r in train]
    xb = np.column_stack([np.array([r["base"] for r in train]), style_col])
    wr = np.asarray(w_row, dtype=float)
    oof = cross_val_predict(BalancedWLR(max_iter=2000), xb, y, cv=GroupKFold(5), groups=g,
                            method="predict_proba", params={"sample_weight": wr})[:, 1]
    ens = BalancedWLR(max_iter=2000).fit(xb, y, sample_weight=wr)
    return {"int": float(ens.lr_.intercept_[0]), "coef": ens.lr_.coef_[0].astype(float), "oof": oof, "y": y,
            "w": wr}


def predict(model, rows):
    if not rows:
        return np.array([])
    xb = np.column_stack([np.array([r["base"] for r in rows]), style_pred(model["style"], rows)])
    z = model["int"] + xb @ model["coef"]
    return 1 / (1 + np.exp(-z))


def v6_procedure(base_aug):
    """Procedimiento V6 (X.fit, balanced) re-expresado con la API ponderada; w ≡ 1."""
    st = fit_style(base_aug, np.ones(len(base_aug)))
    en = fit_ens(base_aug, np.ones(len(base_aug)), st["oof"])
    return {"style": st["pipe"], "C": st["C"], "style_oof": st["oof"], "int": en["int"], "coef": en["coef"],
            "ens_oof": en["oof"], "y": en["y"]}


def fit_variant(mode, base_aug, block, w, frozen, style_cache, cache_key):
    """frozen = modelo del procedimiento V6 sobre la MISMA base (sin bloque)."""
    train = base_aug + block
    w_row = np.concatenate([np.ones(len(base_aug)), np.full(len(block), w)])
    if mode in ("completo", "solo_estilometria"):
        if cache_key not in style_cache:
            style_cache[cache_key] = fit_style(train, w_row)
        st = style_cache[cache_key]
    if mode == "completo":
        en = fit_ens(train, w_row, st["oof"])
        return {"style": st["pipe"], "C": st["C"], "int": en["int"], "coef": en["coef"], "ens_oof": en["oof"],
                "y": en["y"], "w": en["w"], "style_oof": st["oof"], "train_n": len(train)}
    if mode == "solo_estilometria":
        return {"style": st["pipe"], "C": st["C"], "int": frozen["int"], "coef": frozen["coef"].copy(),
                "style_oof": st["oof"], "train_n": len(train), "y": np.array([r["label"] for r in train]),
                "w": w_row}
    # solo_ensemble: estilometría congelada; entrada apilada fuera de muestra
    col = np.concatenate([frozen["style_oof"], style_pred(frozen["style"], block, raw=True)])
    en = fit_ens(train, w_row, col)
    return {"style": frozen["style"], "C": frozen["C"], "int": en["int"], "coef": en["coef"], "ens_oof": en["oof"],
            "y": en["y"], "w": en["w"], "train_n": len(train)}


# ----------------------------------------------------------------------------- datos
def load_block(corpus_path, ai_path):
    hum, ai = [], []
    group_of = {}
    for _, label, text, raw in iter_hc3(corpus_path):
        m = raw["meta"]
        g = "titulo:" + m["title_norm_sha1"]
        group_of[raw["question"]] = g
        hum.append({"id": raw["question"], "group": g, "label": 0, "text": text, "meta": m,
                    "origin": "resumen-humano", "split": m["split"]})
    for _, label, text, raw in iter_hc3(ai_path):
        m = raw["meta"]
        assert label == 1
        ai.append({"id": raw["question"], "group": group_of[m["paired_with"]], "label": 1, "text": text,
                   "meta": m, "origin": "resumen-ia:" + m["generator"].split()[0], "split": m["split"]})
    return hum, ai


def rate(p, label):
    """Conteo de p ≥ 0,5: FP si label=0, detecciones si label=1."""
    p = np.asarray(p)
    return int(np.sum(p >= 0.5)), len(p)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout")
    ap.add_argument("fase_hc")
    ap.add_argument("corpus")
    ap.add_argument("ai")
    ap.add_argument("--json")
    ap.add_argument("--write-candidate")
    args = ap.parse_args()
    t0 = time.time()
    H, F = Path(args.heldout), Path(args.fase_hc)
    prod = json.load(open(PROD))

    # --- base V6 y banco, idéntico a es_hc_experiment.py
    corpus = load_corpus()
    fakedes = X.load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    news_a = [r for r in fakedes if r["meta"]["source"] in group_a]
    news_b = [r for r in fakedes if r["meta"]["source"] not in group_a]
    alia_train = X.load(H / "train_alia.jsonl", origin_key="generator")
    alia_eval = X.load(H / "ai_alia.jsonl", origin_key="generator")
    f3 = X.load(X.DATA / "es_eval.jsonl", default_origin="f3")
    bank_h = {"Gutenberg": [r for r in f3 if r["label"] == 0], "FakeDeS B": news_b,
              "SciELO Perú": X.load(H / "human_scielo_pe.jsonl"), "Tesis UCSM": X.load(H / "human_ucsm_tesis.jsonl")}
    bank_a = {"Muse Spark": [r for r in f3 if r["label"] == 1]}
    for gen in ALIA_GENS:
        bank_a[f"ALIA {gen}"] = [r for r in alia_eval if r["origin"] == gen]
    news_dev = X.load(H / "human_fakedes_cortos.jsonl", default_origin="short")
    for rows in [corpus, news_a, alia_train, news_dev] + list(bank_h.values()) + list(bank_a.values()):
        X.prep(rows)

    # --- bloque resúmenes
    hum, ai = load_block(args.corpus, args.ai)
    X.prep(hum)
    X.prep(ai)
    block = [r for r in hum + ai if r["split"] == "train"]
    val_h = [r for r in hum if r["split"] == "validacion"]
    val_a = [r for r in ai if r["split"] == "validacion"]
    cnt = Counter((r["split"], "humano" if r["label"] == 0 else r["origin"]) for r in hum + ai)
    print("Bloque resúmenes (conteo por split):")
    for k in sorted(cnt):
        print(f"  {k[0]:10s} {k[1]:28s} {cnt[k]}")
    n_ai_expected = len(hum)
    print(f"  IA emparejada disponible: {len(ai)}/{n_ai_expected} (faltan {n_ai_expected - len(ai)}; sin relleno)")
    ai_by_split = Counter(r["split"] for r in ai)
    hum_by_split = Counter(r["split"] for r in hum)

    # --- réplica V6 (X.fit original) + comprobaciones contra el perfil instalado
    base_aug = X.with_short(corpus + news_a + alia_train)
    v6_orig = X.fit(base_aug, True, cw="balanced")
    inst = V6()
    allbank_h = [r for v in bank_h.values() for r in v]
    allbank_a = [r for v in bank_a.values() for r in v]
    allbank = allbank_h + allbank_a
    p_orig = np.array(X.predict(v6_orig, allbank, prod))
    p_inst = np.array([inst.prob(r["text"]) for r in allbank])
    d_inst = float(np.max(np.abs(p_orig - p_inst)))
    fp = int(np.sum(p_inst[: len(allbank_h)] >= 0.5))
    det = int(np.sum(p_inst[len(allbank_h):] >= 0.5))
    fp_r = int(np.sum(p_orig[: len(allbank_h)] >= 0.5))
    det_r = int(np.sum(p_orig[len(allbank_h):] >= 0.5))
    print(f"\nRéplica V6: instalado FP {fp}/{len(allbank_h)} det {det}/{len(allbank_a)}; "
          f"reajuste FP {fp_r}/{len(allbank_h)} det {det_r}/{len(allbank_a)}; máx |Δp| = {d_inst:.2e}")
    if (fp, len(allbank_h), det, len(allbank_a)) != V6_BANK or (fp_r, det_r) != (fp, det) or d_inst > 1e-9:
        print("ABORTO: el reajuste V6 no reproduce el banco exacto (9/393, 128/138).")
        return 2
    # misma réplica con la API ponderada (w ≡ 1): debe coincidir con X.fit
    v6 = v6_procedure(base_aug)
    d_api = float(np.max(np.abs(predict(v6, allbank) - p_orig)))
    st_json = json.load(open(STYLE, encoding="utf-8"))
    en_json = json.load(open(WEIGHTS, encoding="utf-8"))
    d_coef_st = float(np.max(np.abs(v6["style"].lr_.coef_[0] - np.array(st_json["coef"]))))
    d_coef_en = float(np.max(np.abs(v6["coef"] - np.array([en_json["weights"][n] for n in NAMES]))))
    print(f"API ponderada (w≡1) frente a X.fit: máx |Δp| banco = {d_api:.2e}; C = {v6['C']} "
          f"(instalado {st_json['trainedOn']['C']}); |Δcoef| estilometría {d_coef_st:.2e}, ensemble {d_coef_en:.2e}")
    if d_api > 1e-6 or v6["C"] != st_json["trainedOn"]["C"] or d_coef_st > 1e-6 or d_coef_en > 1e-6:
        print("ABORTO: la API ponderada no reproduce V6 con w ≡ 1.")
        return 2

    # --- evaluación permitida (validación + banco + noticias dev)
    def evaluate(model):
        res = {}
        ph = predict(model, allbank_h)
        pa = predict(model, allbank_a)
        i = 0
        for name, rows in bank_h.items():
            res[f"banco FP {name}"] = rate(ph[i:i + len(rows)], 0)
            i += len(rows)
        i = 0
        for name, rows in bank_a.items():
            res[f"banco det {name}"] = rate(pa[i:i + len(rows)], 1)
            i += len(rows)
        res["banco FP TOTAL"] = rate(ph, 0)
        res["banco det TOTAL"] = rate(pa, 1)
        res["banco AUROC"] = float(roc_auc_score([0] * len(ph) + [1] * len(pa), np.concatenate([ph, pa])))
        pvh = predict(model, val_h)
        pva = predict(model, val_a)
        res["val FP resúmenes"] = rate(pvh, 0)
        res["val det resúmenes IA"] = rate(pva, 1)
        if len(pva):
            res["val AUROC resumen H vs IA"] = float(roc_auc_score([0] * len(pvh) + [1] * len(pva),
                                                                   np.concatenate([pvh, pva])))
        by = defaultdict(list)
        for r, p in zip(val_h, pvh):
            by[r["meta"]["source"]].append(p)
            by["banda " + r["meta"]["length_band"]].append(p)
            by["estructurado" if r["meta"]["structured"] else "no estructurado"].append(p)
        for k in sorted(by):
            res[f"val FP {k}"] = rate(by[k], 0)
        res["dev FP noticias cortas"] = rate(predict(model, news_dev), 0)
        return res

    results = {"V6": evaluate(v6)}
    models = {}
    style_cache = {}
    for mode in MODES:
        for w in BLOCK_WEIGHTS:
            name = f"{mode} w={w}"
            ts = time.time()
            models[name] = fit_variant(mode, base_aug, block, w, v6, style_cache, ("all", w))
            results[name] = evaluate(models[name])
            print(f"  ajustada {name:28s} C={models[name]['C']} ({time.time() - ts:.0f} s)", flush=True)

    # --- LOGO
    print("\nLOGO (procedimiento completo por pliegue; congelado = procedimiento V6 sin el generador)", flush=True)
    logo_cache = {}
    for gen in ALIA_GENS:
        ts = time.time()
        base_g = X.with_short(corpus + news_a + [r for r in alia_train if r["origin"] != gen])
        v6g = v6_procedure(base_g)
        rows = bank_a[f"ALIA {gen}"]
        results["V6"].setdefault("LOGO", {})[gen] = rate(predict(v6g, rows), 1)
        for mode in MODES:
            for w in BLOCK_WEIGHTS:
                name = f"{mode} w={w}"
                m = fit_variant(mode, base_g, block, w, v6g, logo_cache, (gen, w))
                results[name].setdefault("LOGO", {})[gen] = rate(predict(m, rows), 1)
        print(f"  fuera {gen:18s} ({time.time() - ts:.0f} s)", flush=True)
    for name, res in results.items():
        k = sum(v[0] for v in res["LOGO"].values())
        n = sum(v[1] for v in res["LOGO"].values())
        res["LOGO media"] = float(np.mean([a / b for a, b in res["LOGO"].values()]))
        res["LOGO TOTAL"] = (k, n)

    # --- regla
    b = results["V6"]
    v6_val_k, v6_val_n = b["val FP resúmenes"]
    v6_det_k, v6_det_n = b["val det resúmenes IA"]
    v6_news_k, v6_news_n = b["dev FP noticias cortas"]
    eps = 1e-12
    checks = {}
    for name, res in results.items():
        if name == "V6":
            continue
        k, n = res["val FP resúmenes"]
        dk, dn = res["val det resúmenes IA"]
        nk, nn = res["dev FP noticias cortas"]
        c = {
            "1 FP val baja ≥10 pp": (v6_val_k / v6_val_n - k / n) >= 0.10 - eps,
            "2 FP banco ≤9/393": res["banco FP TOTAL"][0] <= 9,
            "3 det banco ≥120/138": res["banco det TOTAL"][0] >= 120,
            "4 LOGO media ≥82 %": res["LOGO media"] >= 0.82 - eps,
            "5 det IA val ≥ V6−5 pp": (dk / dn) >= v6_det_k / v6_det_n - 0.05 - eps,
            "6 FP noticias ≤ V6+1 pp": (nk / nn) <= v6_news_k / v6_news_n + 0.01 + eps,
        }
        checks[name] = c
    accepted = [n for n, c in checks.items() if all(c.values())]
    accepted.sort(key=lambda n: (results[n]["val FP resúmenes"][0], -results[n]["val det resúmenes IA"][0]))
    winner = accepted[0] if accepted else None

    # --- informe en texto
    print("\n# Tabla (selección: validación + banco + LOGO + noticias dev; IC95 % Wilson)")
    cols = ["V6"] + [n for n in results if n != "V6"]
    rows_show = ["val FP resúmenes", "val det resúmenes IA", "banco FP TOTAL", "banco det TOTAL",
                 "LOGO TOTAL", "dev FP noticias cortas"]
    for name in cols:
        res = results[name]
        print(f"\n## {name}" + ("" if name == "V6" else f"  [C={models[name]['C']}]"))
        for key in rows_show:
            print(f"  {key:28s} {fmt(*res[key])}")
        print(f"  {'LOGO media':28s} {res['LOGO media']:.1%}  (" +
              " / ".join(f"{g.split('-')[0]} {a}/{bb}" for g, (a, bb) in res["LOGO"].items()) + ")")
        print(f"  {'banco AUROC':28s} {res['banco AUROC']:.4f}")
        if "val AUROC resumen H vs IA" in res:
            print(f"  {'val AUROC resumen H vs IA':28s} {res['val AUROC resumen H vs IA']:.4f}")
        det = "; ".join(f"{k[7:]} {v[0]}/{v[1]}" for k, v in res.items()
                        if isinstance(v, tuple) and k.startswith("val FP ") and k != "val FP resúmenes")
        print(f"  desglose FP val: {det}")
        print(f"  banco: " + "; ".join(f"{k[6:]} {a}/{bb}" for k, v in res.items()
                                       if k.startswith("banco ") and isinstance(v, tuple) and "TOTAL" not in k
                                       for a, bb in [v]))
        if name in checks:
            print("  regla: " + " | ".join(f"{k} {'OK' if v else 'NO'}" for k, v in checks[name].items()))

    print("\n# Regla aplicada")
    print(f"V6: FP val {v6_val_k}/{v6_val_n}, det IA val {v6_det_k}/{v6_det_n}, noticias {v6_news_k}/{v6_news_n}, "
          f"banco {results['V6']['banco FP TOTAL']} / {results['V6']['banco det TOTAL']}, LOGO media {results['V6']['LOGO media']:.1%}")
    print(f"Aceptables: {accepted or 'ninguna'}")
    print(f"Elegida: {winner or 'SIN CANDIDATO (resultado negativo medido)'}")

    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "block_counts": {f"{a}|{b}": v for (a, b), v in cnt.items()},
           "ai_available": len(ai), "ai_expected": n_ai_expected, "ai_by_split": dict(ai_by_split),
           "human_by_split": dict(hum_by_split),
           "replica": {"bank_installed": [fp, len(allbank_h), det, len(allbank_a)], "max_dp_refit_vs_installed": d_inst,
                       "max_dp_weighted_api": d_api},
           "results": results, "checks": checks, "accepted": accepted, "winner": winner}

    # --- paso final: SOLO si hay candidato
    if winner:
        print("\n# Medición final (una vez): test 189 y humanizado test, V6 frente al candidato")
        ss = short_sets(F, H)
        test189 = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k]
                   if r["split"] == "test"]
        humt = [r for r in humanized_sets(F) if r["split"] == "test"]
        X.prep(test189)
        X.prep(humt)
        final = {}
        for name, m in (("V6", v6), (winner, models[winner])):
            f = {"test FP resúmenes 189": rate(predict(m, test189), 0),
                 "test det humanizado": rate(predict(m, humt), 1)}
            ph = predict(m, humt)
            cells = defaultdict(list)
            for r, p in zip(humt, ph):
                cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(p)
            for k in sorted(cells):
                f[f"test det humanizado {k}"] = rate(cells[k], 1)
            pt = predict(m, test189)
            is_scielo = np.array([r["id"].startswith("scielo-abs:") for r in test189])
            f["test FP resúmenes SciELO"] = rate(pt[is_scielo], 0)
            f["test FP resúmenes UCSM"] = rate(pt[~is_scielo], 0)
            final[name] = f
            print(f"\n## {name}")
            for k, v in f.items():
                print(f"  {k:40s} {fmt(*v)}")
        out["final"] = final
        if args.write_candidate:
            write_candidate(Path(args.write_candidate), winner, models[winner], base_aug, block, results, cnt,
                            len(ai), n_ai_expected)
    print(f"\nTiempo total: {time.time() - t0:.0f} s")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


def write_candidate(d, name, m, base_aug, block, results, cnt, n_ai, n_ai_exp):
    import shutil
    d.mkdir(parents=True, exist_ok=True)
    mode, w = name.split(" w=")
    w = float(w)
    blk = {"humanSummaries": sum(1 for r in block if r["label"] == 0),
           "aiSummaries": sum(1 for r in block if r["label"] == 1),
           "aiByGenerator": dict(Counter(r["origin"] for r in block if r["label"] == 1)),
           "blockSampleWeight": w, "aiPairedAvailable": f"{n_ai}/{n_ai_exp} (sin relleno)",
           "lengthAugmentation": "solo base V6"}
    trained = {"samples": int(len(base_aug) + len(block)), "baseV6Samples": int(len(base_aug)),
               "summariesBlock": blk, "variant": name, "script": "scripts/calibration/es_pesos_experiment.py",
               "rule": "fase-pesos/orden.md 2026-12-18 (selección solo validación+banco+LOGO+noticias dev)"}
    if mode == "solo_ensemble":
        shutil.copy(STYLE, d / "SpanishStylometry.json")
    else:
        sc = m["style"].scaler_
        lr = m["style"].lr_
        doc = model_document(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0],
                             version="2.3-experimento-pesos-2026-12-19",
                             extra={"trainedOn": {**trained, "C": m["C"], "classWeight": "balanced (ponderado)"}})
        json.dump(doc, open(d / "SpanishStylometry.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if mode == "solo_estilometria":
        shutil.copy(WEIGHTS, d / "EnsembleWeightsEs.json")
    else:
        y, oof, wr = m["y"], m["ens_oof"], m["w"]
        acc = float(np.mean((oof >= 0.5) == y))
        r = results[name]
        doc = {"intercept": m["int"], "weights": {n: float(c) for n, c in zip(NAMES, m["coef"])},
               "trainedOn": {**trained, "cvAccuracy": acc},
               "evaluation": {"method": ("GroupKFold(5) por grupo (resumen IA con su humano), fuera de fold; "
                                         "estilometría apilada fuera de muestra; class_weight balanceado ponderado; "
                                         "aumento por longitud solo en la base V6; peso de muestra del bloque "
                                         f"resúmenes {w}"),
                              "groupedByQuestion": {"accuracy": acc, "auroc": float(roc_auc_score(y, oof))},
                              "heldOut": {"humanFalsePositives": "{}/{}".format(*r["banco FP TOTAL"]),
                                          "aiDetected": "{}/{}".format(*r["banco det TOTAL"]),
                                          "auroc": round(r["banco AUROC"], 4),
                                          "summariesValidationFP": "{}/{}".format(*r["val FP resúmenes"]),
                                          "note": "Python (réplica); falta paridad con el motor real"}}}
        json.dump(doc, open(d / "EnsembleWeightsEs.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    # rango humano de la señal: OOF sobre los humanos de entrenamiento (base + bloque)
    if mode == "solo_ensemble":
        rng = json.load(open(STYLE.parent.parent / "Ensemble" / "HumanReferenceRangesEs.json"))["ranges"]["es-stylometry"]
    else:
        y = np.array([r["label"] for r in base_aug + block])
        hum = np.sort(m["style_oof"][y == 0])
        rng = {"p10": round(float(np.percentile(hum, 10)), 6), "median": round(float(np.percentile(hum, 50)), 6),
               "p90": round(float(np.percentile(hum, 90)), 6), "samples": int(len(hum))}
    json.dump(rng, open(d / "es-stylometry_human_range.json", "w"), indent=2)
    print(f"\nCandidato escrito en {d} (rango humano es-stylometry: {rng})")


if __name__ == "__main__":
    sys.exit(main())
