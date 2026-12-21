#!/usr/bin/env python3
"""Fase «noticias» (2026-12-21): noticias como clase formal explícita del enrutador de registro.

Regla, rejilla y particiones fijadas ANTES de escribir este script en fase-noticias/regla.md
(workspace, sha256 0d163425…451c; copia en es_noticias_regla.md). Este script la aplica tal cual.
Datos idénticos a la fase registro (es_registro_experiment.py).

Enrutadores nuevos (s = P(informal | x)):
  tres-clases       LR multinomial {formal-otro, noticias, informal}; clases a igual peso; humanos e IA
                    a igual peso dentro de formal-otro e informal (noticias es solo humana)
  binario-noticias  LR binaria formal/informal; formal = noticias (1/4) + formal-otro (1/4); informal 1/2
Clase noticias = noticias A (FakeDeS, medios del grupo A, + copias recortadas), agrupadas por medio.
Nada del banco, de las noticias cortas de dev ni de los test entra en el enrutador.

Variantes (4) con P_F = producción y P_I = P_I(h=2, i=1) de la fase registro:
  {tres-clases, binario-noticias} × {mezcla-suave, enrutado-duro (τ = 0,5)}
Referencia: «registro mezcla-suave h=2 i=1» (enrutador original), recalculada para la puerta 3.

Criterios 1–13 idénticos a fase-registro/regla.md + 14 (fuga de la clase noticias). El 12 se mide
y se informa tal cual; los niveles de veredicto (pleno / condicionado al 12 / sin candidato) están en
la regla.

Uso:
  python -I es_noticias_experiment.py <heldout_v6> <fase_hc_heldout> <corpus_resumenes.jsonl>
         <ai_resumenes.jsonl> <corpus_informal.jsonl> <corpus_ia_informal.jsonl>
         --registro-json <fase-registro/exp_registro.json> [--json out.json] [--write-candidate <dir>]
"""
import argparse
import json
import os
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
from es_error_analysis import load_corpus  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_informal_ia_experiment import fit_model, fold_of, mcnemar_exact  # noqa: E402
from es_pesos_experiment import fmt, load_block, predict, rate, style_est  # noqa: E402
from es_registro_experiment import fit_router, lr_doc, route  # noqa: E402
from es_stylometry import FEATURE_NAMES  # noqa: E402
from es_v6 import V6  # noqa: E402

ALIA_GENS = X.ALIA_GENS
H_PI, I_PI = 2.0, 1.0
ROUTERS = ["tres-clases", "binario-noticias"]
COMBOS = ["mezcla-suave", "enrutado-duro"]
REF = "registro mezcla-suave h=2 i=1"
NEW = [f"{r} {c}" for r in ROUTERS for c in COMBOS]
PROD_BANK = (8, 393, 125, 138)
NFOLD = 5
TAU = 0.5
CLS = ["formal-otro", "noticias", "informal"]
# puerta 3: la referencia debe reproducir fase-registro/exp_registro.json («mezcla-suave h=2.0 i=1.0»)
REG_NAME = "mezcla-suave h=2.0 i=1.0"
GATE_FULL = ["banco FP TOTAL", "banco det TOTAL", "int FP resúmenes", "int det resúmenes IA",
             "val FP resúmenes (puerta)", "dev FP noticias cortas", "inf FP validación", "inf det IA validación"]
GATE_LATE = ["int det humanizado (CV)", "LOGO TOTAL", "inf FP train (fuera de pliegue)"]


# ----------------------------------------------------------------------------- enrutadores nuevos
class WMultiLR(ClassifierMixin, BaseEstimator):
    """StandardScaler ponderado + LR multinomial con peso de fila (sin reequilibrio extra: los pesos
    de fila ya igualan las clases)."""

    def __init__(self, C=1.0, max_iter=5000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, x, y, sample_weight=None):
        wr = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.scaler_ = StandardScaler().fit(x, sample_weight=wr)
        self.lr_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(self.scaler_.transform(x), y,
                                                                              sample_weight=wr)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, x):
        return self.lr_.predict_proba(self.scaler_.transform(x))

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class InfView:
    """Adaptador para route(): predict_proba → [1 − P(inf), P(inf)]; proba3 → las tres clases."""

    def __init__(self, est):
        self.est = est

    def proba3(self, xs):
        return self.est.predict_proba(xs)

    def predict_proba(self, xs):
        p = self.est.predict_proba(xs)[:, 2]
        return np.column_stack([1 - p, p])


def is_news(r):
    return r.get("origin") == "fakedes"


def router_group(r):
    return "outlet:" + r["meta"]["source"] if is_news(r) else r["group"]


def fit_router_news(kind, formal, informal):
    """formal = base V6 aumentada (+ resúmenes train); noticias = sus filas de FakeDeS A."""
    other = [r for r in formal if not is_news(r)]
    news = [r for r in formal if is_news(r)]
    rows = other + news + informal
    n = len(rows)
    cls = np.array([0] * len(other) + [1] * len(news) + [2] * len(informal))
    share = {"tres-clases": (1 / 3, 1 / 3, 1 / 3), "binario-noticias": (1 / 4, 1 / 4, 1 / 2)}[kind]
    w = []
    for block, sh in ((other, share[0]), (news, share[1]), (informal, share[2])):
        cnt = Counter(r["label"] for r in block)
        nl = len(cnt)
        w += [n * sh / nl / cnt[r["label"]] for r in block]
    w = np.array(w)
    g = [router_group(r) for r in rows]
    xs = np.array([r["style"] for r in rows])
    if kind == "tres-clases":
        y, est = cls, (lambda c: WMultiLR(C=c))
    else:
        y, est = (cls == 2).astype(int), style_est
    best = None
    for c in X.CS:
        p = cross_val_predict(est(c), xs, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                              params={"sample_weight": w})
        ll = float(np.sum(w * -np.log(p[np.arange(len(y)), y].clip(1e-9))) / w.sum())
        if best is None or ll < best[1]:
            best = (c, ll)
    c = best[0]
    oofp = cross_val_predict(est(c), xs, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                             params={"sample_weight": w})
    fitted = est(c).fit(xs, y, sample_weight=w)
    pipe = InfView(fitted) if kind == "tres-clases" else fitted
    oof_inf = oofp[:, 2] if kind == "tres-clases" else oofp[:, 1]
    return {"pipe": pipe, "C": c, "kind": kind, "oof_news": oof_inf[cls == 1],
            "oof_news_argmax": (np.argmax(oofp[cls == 1], axis=1) if kind == "tres-clases" else None),
            "n": (len(other), len(news), len(informal))}


def fit_routers(formal, informal):
    rs = {"registro": fit_router(formal, informal)}
    for k in ROUTERS:
        rs[k] = fit_router_news(k, formal, informal)
    return rs


# ----------------------------------------------------------------------------- variantes
def pv(model, rows):
    if not rows:
        return np.array([])
    kind = model.get("kind")
    if kind is None:
        return predict(model, rows)
    s = route(model["router"], rows)
    pf, pi = predict(model["PF"], rows), predict(model["PI"], rows)
    if kind == "enrutado-duro":
        return np.where(s >= TAU, pi, pf)
    return (1 - s) * pf + s * pi


def build_variants(routers, prod_ref, base, summ, hum, inf, key):
    pi_m = fit_model("completo", base, summ, hum, H_PI, None, {}, key + ("PI",), inf, I_PI)
    out = {REF: {"kind": "mezcla-suave", "router": routers["registro"], "PF": prod_ref, "PI": pi_m}}
    for r in ROUTERS:
        for c in COMBOS:
            out[f"{r} {c}"] = {"kind": c, "router": routers[r], "PF": prod_ref, "PI": pi_m}
    return out


def router_of(name):
    return "registro" if name == REF else name.rsplit(" ", 1)[0]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    for a in ("heldout", "fase_hc", "corpus", "ai", "informal", "informal_ia"):
        ap.add_argument(a)
    ap.add_argument("--registro-json", required=True)
    ap.add_argument("--json")
    ap.add_argument("--write-candidate")
    args = ap.parse_args()
    t0 = time.time()
    H, F = Path(args.heldout), Path(args.fase_hc)
    REG = json.load(open(args.registro_json))["results"][REG_NAME]

    # --- base V6 y banco (idéntico a es_registro_experiment.py)
    corpus = load_corpus()
    fakedes = X.load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    news_a = [r for r in fakedes if r["meta"]["source"] in group_a]
    news_b = [r for r in fakedes if r["meta"]["source"] not in group_a]
    assert not ({r["meta"]["source"] for r in news_a} & {r["meta"]["source"] for r in news_b})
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
    for rows in [corpus, alia_train] + list(bank_h.values()) + list(bank_a.values()) + [news_dev]:
        assert not any(is_news(r) for r in rows) or rows is news_b, "origen fakedes fuera de noticias A"
    allbank_h = [r for v in bank_h.values() for r in v]
    allbank_a = [r for v in bank_a.values() for r in v]
    dev_in_a = np.array([r["meta"].get("source") in group_a for r in news_dev])

    hum_s, ai_s = load_block(args.corpus, args.ai)
    X.prep(hum_s)
    X.prep(ai_s)
    summ = [r for r in hum_s + ai_s if r["split"] == "train"]
    val_h = [r for r in hum_s if r["split"] == "validacion"]

    ss = short_sets(F, H)
    RH = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k] if r["split"] == "dev"]
    RH += X.load(F / "train_human_ucsm_resumenes.jsonl") + X.load(F / "train_human_scielo_resumenes.jsonl")
    RA = [r for r in ss["IA: resúmenes (mismo título)"] if r["split"] == "dev"] + X.load(F / "train_ai_resumenes.jsonl")
    X.prep(RH)
    X.prep(RA)

    src_group = {f"c21:{r['origin']}:{r['group']}": r["group"] for r in corpus if r["label"] == 1}
    src_group.update({r["group"]: r["group"] for r in alia_train})
    hum = []
    for r in humanized_sets(F):
        if r["split"] not in ("train", "dev"):
            continue
        sid = r["meta"]["source_id"]
        hum.append({"group": src_group[sid], "label": 1, "text": r["text"], "meta": r["meta"], "origin": "humanizado",
                    "fold": fold_of(sid), "gen": r["meta"]["source_generator"]})
    X.prep(hum)

    INF_TH, INF_V, INF_TA, INF_VA = [], [], [], []
    for line in open(args.informal, encoding="utf-8"):
        if line.strip():
            raw = json.loads(line)
            m = raw["meta"]
            r = {"id": raw["question"], "group": "wikidisc:" + m["base_page"], "label": 0,
                 "text": raw["human_answers"][0], "meta": m, "origin": "informal", "fold": fold_of(m["base_page"])}
            (INF_TH if m["split"] == "train" else INF_V).append(r)
    for line in open(args.informal_ia, encoding="utf-8"):
        if line.strip():
            raw = json.loads(line)
            m = raw["meta"]
            r = {"id": raw["question"], "group": "wikidisc:" + m["base_page"], "label": 1,
                 "text": raw["chatgpt_answers"][0], "meta": m, "origin": "informal_ia",
                 "fold": fold_of(m["base_page"]), "gen": m["generator"]}
            (INF_TA if m["split"] == "train" else INF_VA).append(r)
    for rows in (INF_TH, INF_V, INF_TA, INF_VA):
        X.prep(rows)
    INF_T = INF_TH + INF_TA
    is_h = np.array([r["label"] == 0 for r in INF_T])
    GENS = sorted({r["gen"] for r in INF_TA + INF_VA})
    assert not ({r["group"] for r in INF_T} & {r["group"] for r in INF_V}), "página a ambos lados"
    print(f"Informal train: {len(INF_TH)} H + {len(INF_TA)} IA | validación {len(INF_V)} H + {len(INF_VA)} IA")
    print(f"Humanizado {len(hum)} | resúmenes internos {len(RH)} H / {len(RA)} IA | val. resúmenes {len(val_h)} | "
          f"bloque resúmenes train {len(summ)} | noticias dev {len(news_dev)} ({int(dev_in_a.sum())} de medios A)")
    print(f"Noticias A: {len(news_a)} textos de {len({r['meta']['source'] for r in news_a})} medios | "
          f"FakeDeS B: {len(news_b)} textos de {len({r['meta']['source'] for r in news_b})} medios")

    # --- puertas 1 y 2
    base_aug = X.with_short(corpus + news_a + alia_train)
    inst = V6()
    p_inst = np.array([inst.prob(r["text"]) for r in allbank_h + allbank_a])
    fp_i = int(np.sum(p_inst[: len(allbank_h)] >= 0.5))
    det_i = int(np.sum(p_inst[len(allbank_h):] >= 0.5))
    prod = fit_model("completo", base_aug, summ, [], 0.0, None, {}, ("prod",))
    p_ref = predict(prod, allbank_h + allbank_a)
    d = float(np.max(np.abs(p_ref - p_inst)))
    fp_r = int(np.sum(p_ref[: len(allbank_h)] >= 0.5))
    det_r = int(np.sum(p_ref[len(allbank_h):] >= 0.5))
    print(f"Base V6 aumentada: {len(base_aug)} filas ({sum(is_news(r) for r in base_aug)} de noticias A)")
    print(f"\nPuerta 1-2: instalado FP {fp_i}/{len(allbank_h)} det {det_i}/{len(allbank_a)}; reajuste FP {fp_r} "
          f"det {det_r}; máx |Δp| = {d:.2e}; C = {prod['C']}", flush=True)
    smoke = bool(os.environ.get("NOTI_SMOKE"))  # solo prueba de humo del código: submuestra, sin validez
    if not smoke and ((fp_i, len(allbank_h), det_i, len(allbank_a)) != PROD_BANK or (fp_r, det_r) != (fp_i, det_i)
                      or d > 1e-6):
        print("ABORTO: no se replica producción (8/393, 125/138).")
        return 2
    if smoke:
        print("*** PRUEBA DE HUMO (NOTI_SMOKE): submuestra, C fijo; cifras SIN VALIDEZ ***")
        X.CS[:] = [0.03]
        base_aug = base_aug[::10]
        prod = fit_model("completo", base_aug, summ, [], 0.0, None, {}, ("prod",))

    def evaluate(model):
        res = {}
        ph, pa = pv(model, allbank_h), pv(model, allbank_a)
        j = 0
        for name, rows in bank_h.items():
            res[f"banco FP {name}"] = rate(ph[j:j + len(rows)], 0)
            j += len(rows)
        j = 0
        for name, rows in bank_a.items():
            res[f"banco det {name}"] = rate(pa[j:j + len(rows)], 1)
            j += len(rows)
        res["banco FP TOTAL"] = rate(ph, 0)
        res["banco det TOTAL"] = rate(pa, 1)
        res["banco AUROC"] = float(roc_auc_score([0] * len(ph) + [1] * len(pa), np.concatenate([ph, pa])))
        res["int FP resúmenes"] = rate(pv(model, RH), 0)
        res["int det resúmenes IA"] = rate(pv(model, RA), 1)
        res["val FP resúmenes (puerta)"] = rate(pv(model, val_h), 0)
        pn = pv(model, news_dev)
        res["dev FP noticias cortas"] = rate(pn, 0)
        res["dev FP noticias cortas (medios A)"] = rate(pn[dev_in_a], 0)
        res["dev FP noticias cortas (medios no-A)"] = rate(pn[~dev_in_a], 0)
        piv = pv(model, INF_V)
        res["inf FP validación"] = rate(piv, 0)
        res["inf FP train (en muestra)"] = rate(pv(model, INF_TH), 0)
        pva = pv(model, INF_VA)
        res["inf det IA validación"] = rate(pva, 1)
        for g in GENS:
            res[f"inf det IA validación {g}"] = rate(pva[np.array([r["gen"] == g for r in INF_VA])], 1)
        for pt in ("simple", "editor"):
            res[f"inf det IA validación prompt {pt}"] = rate(
                pva[np.array([r["meta"]["prompt_type"] == pt for r in INF_VA])], 1)
        res["inf AUROC validación"] = float(roc_auc_score([0] * len(INF_V) + [1] * len(INF_VA),
                                                          np.concatenate([piv, pva])))
        if model.get("kind"):
            for lab, rows, p in (("banco H", allbank_h, ph), ("FakeDeS B", news_b, None), ("res. int H", RH, None)):
                s = route(model["router"], rows)
                p = pv(model, rows) if p is None else p
                res[f"FP {lab} enrutados inf"] = (int(np.sum((s >= TAU) & (p >= 0.5))), int(np.sum(s >= TAU)))
        return res

    # --- contexto completo
    ts = time.time()
    routers = fit_routers(base_aug + summ, INF_T)
    print("\nEnrutadores completos: " + "; ".join(f"{k} C={v['C']}" for k, v in routers.items()) +
          f" ({time.time() - ts:.0f} s)", flush=True)
    models = build_variants(routers, prod, base_aug, summ, hum, INF_T, ("all",))
    results = {"producción": evaluate(prod)}
    results[REF] = evaluate(models[REF])

    # --- puerta 3 (contexto completo): réplica de la mejor variante registro
    gate3 = {k: (list(results[REF][k]), REG[k]) for k in GATE_FULL}
    bad = {k: v for k, v in gate3.items() if v[0] != list(v[1])}
    print("Puerta 3 (contexto completo, referencia vs fase registro): " +
          "; ".join(f"{k} {v[0][0]}/{v[0][1]} vs {v[1][0]}/{v[1][1]}" for k, v in gate3.items()), flush=True)
    if bad and not smoke:
        print(f"ABORTO: la referencia no reproduce la fase registro: {bad}")
        return 3
    for name in NEW:
        results[name] = evaluate(models[name])
    print(f"  variantes completas ajustadas ({time.time() - ts:.0f} s)", flush=True)

    # --- tasas de enrutado (enrutadores completos)
    rt = {rn: {} for rn in routers}
    a3 = {}
    sets = [("inf train H (en muestra)", INF_TH), ("inf train IA (en muestra)", INF_TA),
            ("inf val H", INF_V), ("inf val IA", INF_VA),
            *((f"inf val IA {g}", [r for r in INF_VA if r["gen"] == g]) for g in GENS),
            ("banco H", allbank_h), ("banco IA", allbank_a), ("res. int H", RH), ("res. int IA", RA),
            ("val res. H", val_h), ("noticias dev", news_dev),
            ("noticias dev (medios A)", [r for r, a in zip(news_dev, dev_in_a) if a]),
            ("noticias dev (medios no-A)", [r for r, a in zip(news_dev, dev_in_a) if not a]),
            ("noticias A (en muestra)", news_a),
            *((f"banco H {k}", v) for k, v in bank_h.items()),
            *((f"banco IA {k}", v) for k, v in bank_a.items()),
            ("humanizado (enrutador completo)", hum)]
    for rn, rr in routers.items():
        for lab, rows in sets:
            rt[rn][lab] = rate(route(rr, rows), 1)
        if rn != "registro":
            rt[rn]["noticias A+copias (fuera de pliegue por medio)"] = rate(rr["oof_news"], 1)
        if rn == "tres-clases":
            for lab, rows in sets:
                am = np.argmax(rr["pipe"].proba3(np.array([r["style"] for r in rows])), axis=1)
                a3[lab] = {c: int(np.sum(am == j)) for j, c in enumerate(CLS)}
            a3["noticias A+copias (fuera de pliegue por medio)"] = {
                c: int(np.sum(rr["oof_news_argmax"] == j)) for j, c in enumerate(CLS)}

    # --- CV humanizado + informal train
    print("\nCV humanizado + informal train (5 pliegues), enrutadores reajustados en cada pliegue", flush=True)
    names = list(results)
    cvp = {name: np.zeros(len(hum)) for name in names}
    cvi = {name: np.zeros(len(INF_T)) for name in names}
    cvp["producción"] = predict(prod, hum)
    cvi["producción"] = predict(prod, INF_T)
    s_cv_inf = {rn: np.zeros(len(INF_T)) for rn in routers}
    s_cv_hum = {rn: np.zeros(len(hum)) for rn in routers}
    a3_hum = np.zeros(len(hum), dtype=int)
    for k in range(NFOLD):
        ts = time.time()
        tr = [r for r in hum if r["fold"] != k]
        te_idx = [j for j, r in enumerate(hum) if r["fold"] == k]
        te = [hum[j] for j in te_idx]
        itr = [r for r in INF_T if r["fold"] != k]
        ite_idx = [j for j, r in enumerate(INF_T) if r["fold"] == k]
        ite = [INF_T[j] for j in ite_idx]
        rk = fit_routers(base_aug + summ, itr)
        for rn, rr in rk.items():
            s_cv_inf[rn][ite_idx] = route(rr, ite)
            s_cv_hum[rn][te_idx] = route(rr, te)
        a3_hum[te_idx] = np.argmax(rk["tres-clases"]["pipe"].proba3(np.array([r["style"] for r in te])), axis=1)
        mk = build_variants(rk, prod, base_aug, summ, tr, itr, (k,))
        for name, m in mk.items():
            cvp[name][te_idx] = pv(m, te)
            cvi[name][ite_idx] = pv(m, ite)
        del mk
        print(f"  pliegue {k}: humanizado {len(tr)}/{len(te)}, informal {len(itr)}/{len(ite)}, C_enr=" +
              ",".join(str(v["C"]) for v in rk.values()) + f" ({time.time() - ts:.0f} s)", flush=True)
    gen_t = np.array([r.get("gen", "") for r in INF_T])
    for rn in routers:
        rt[rn]["inf train H (fuera de pliegue)"] = rate(s_cv_inf[rn][is_h], 1)
        rt[rn]["inf train IA (fuera de pliegue)"] = rate(s_cv_inf[rn][~is_h], 1)
        rt[rn]["inf train (fuera de pliegue)"] = rate(s_cv_inf[rn], 1)
        rt[rn]["inf val (H+IA)"] = rate(route(routers[rn], INF_V + INF_VA), 1)
        rt[rn]["humanizado (CV)"] = rate(s_cv_hum[rn], 1)
        for g in GENS:
            rt[rn][f"inf train IA {g} (fuera de pliegue)"] = rate(s_cv_inf[rn][gen_t == g], 1)
        cells_r = defaultdict(list)
        for r, s in zip(hum, s_cv_hum[rn]):
            cells_r[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(s)
        for kk, v in sorted(cells_r.items()):
            rt[rn][f"humanizado (CV) {kk}"] = rate(v, 1)
    a3["humanizado (CV)"] = {c: int(np.sum(a3_hum == j)) for j, c in enumerate(CLS)}

    for name, p in cvi.items():
        results[name]["inf FP train (fuera de pliegue)"] = rate(p[is_h], 0)
        results[name]["inf det IA train (fuera de pliegue)"] = rate(p[~is_h], 1)
        for g in GENS:
            results[name][f"inf det IA train (fuera de pliegue) {g}"] = rate(p[gen_t == g], 1)
    prod_hit = cvp["producción"] >= 0.5
    for name, p in cvp.items():
        hit = p >= 0.5
        res = results[name]
        res["int det humanizado (CV)"] = (int(hit.sum()), len(hum))
        b, c = int(np.sum(~prod_hit & hit)), int(np.sum(prod_hit & ~hit))
        res["mcnemar"] = (b, c, mcnemar_exact(b, c))
        cells = defaultdict(list)
        for r, x in zip(hum, hit):
            cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(x)
        res["cv celdas"] = {kk: (int(sum(v)), len(v)) for kk, v in sorted(cells.items())}
        if name != "producción":
            sel = s_cv_hum[router_of(name)] >= TAU
            res["humanizado CV enrutado inf: det"] = (int(np.sum(hit & sel)), int(sel.sum()))
            res["humanizado CV enrutado formal: det"] = (int(np.sum(hit & ~sel)), int((~sel).sum()))

    # --- LOGO ALIA
    print("\nLOGO ALIA (producción, enrutadores y P_I rehechos sin el generador)", flush=True)
    for gen in ALIA_GENS:
        ts = time.time()
        base_g = X.with_short(corpus + news_a + [r for r in alia_train if r["origin"] != gen])
        if smoke:
            base_g = base_g[::10]
        prod_g = fit_model("completo", base_g, summ, [], 0.0, None, {}, ("prod",))
        rows = bank_a[f"ALIA {gen}"]
        results["producción"].setdefault("LOGO", {})[gen] = rate(predict(prod_g, rows), 1)
        hum_g = [r for r in hum if r["gen"] != gen]
        rg = fit_routers(base_g + summ, INF_T)
        mg = build_variants(rg, prod_g, base_g, summ, hum_g, INF_T, (gen,))
        for name, m in mg.items():
            results[name].setdefault("LOGO", {})[gen] = rate(pv(m, rows), 1)
        del mg
        print(f"  fuera {gen:18s} (humanizado {len(hum_g)}) ({time.time() - ts:.0f} s)", flush=True)
    for res in results.values():
        res["LOGO media"] = float(np.mean([a / b for a, b in res["LOGO"].values()]))
        res["LOGO TOTAL"] = (sum(v[0] for v in res["LOGO"].values()), sum(v[1] for v in res["LOGO"].values()))

    # --- LOGO-informal por generador
    print("\nLOGO informal por generador (enrutadores y P_I sin la IA informal de G)", flush=True)
    for g in GENS:
        ts = time.time()
        inf_g = [r for r in INF_T if r.get("gen") != g]
        rows = [r for r in INF_VA if r["gen"] == g]
        results["producción"].setdefault("LOGO informal", {})[g] = rate(predict(prod, rows), 1)
        rg = fit_routers(base_aug + summ, inf_g)
        for rn, rr in rg.items():
            rt[rn][f"LOGO-inf {g}: val IA {g} enrutada inf"] = rate(route(rr, rows), 1)
        mg = build_variants(rg, prod, base_aug, summ, hum, inf_g, ("logoinf", g))
        for name, m in mg.items():
            results[name].setdefault("LOGO informal", {})[g] = rate(pv(m, rows), 1)
        del mg
        print(f"  fuera IA {g:8s} (bloque informal {len(inf_g)}) ({time.time() - ts:.0f} s)", flush=True)

    # --- puerta 3 (CV y LOGO)
    late = {k: (list(results[REF][k]), list(REG[k])) for k in GATE_LATE}
    late.update({f"LOGO informal {g}": (list(results[REF]["LOGO informal"][g]), list(REG["LOGO informal"][g]))
                 for g in GENS})
    gate3_late_ok = all(a == b for a, b in late.values())
    gate3.update(late)

    # --- regla (regla.md)
    P = results["producción"]
    pk, pn = P["int det humanizado (CV)"]
    eps = 1e-12

    def fr(t):
        return t[0] / t[1]

    checks = {}
    for name in NEW:
        res = results[name]
        rtn = rt[router_of(name)]
        k, n = res["int det humanizado (CV)"]
        checks[name] = {
            "1 humanizado CV ≥ +10 pp y McNemar p<0,05": (k / n - pk / pn) >= 0.10 - eps and res["mcnemar"][2] < 0.05,
            "2 FP banco ≤ 8/393": res["banco FP TOTAL"][0] <= 8,
            "3 det banco ≥ 123/138": res["banco det TOTAL"][0] >= 123,
            "4 LOGO media ≥ 82 %": res["LOGO media"] >= 0.82 - eps,
            "5 FP resúmenes int ≤ 52/295": res["int FP resúmenes"][0] <= 52,
            "6 FP validación ≤ 39/320": res["val FP resúmenes (puerta)"][0] <= 39,
            "7 FP noticias ≤ prod + 1 pp": fr(res["dev FP noticias cortas"]) <= fr(P["dev FP noticias cortas"]) + 0.01 + eps,
            "8 det resúmenes IA int ≥ prod − 3 pp": fr(res["int det resúmenes IA"]) >= fr(P["int det resúmenes IA"]) - 0.03 - eps,
            "9 FP informal val ≤ prod + 1 pp": fr(res["inf FP validación"]) <= fr(P["inf FP validación"]) + 0.01 + eps,
            "10 FP informal train OOF ≤ prod + 1 pp": (fr(res["inf FP train (fuera de pliegue)"])
                                                       <= fr(P["inf FP train (fuera de pliegue)"]) + 0.01 + eps),
            "11 det IA informal val ≥ prod": fr(res["inf det IA validación"]) >= fr(P["inf det IA validación"]) - eps,
            "12 sesgo generador (LOGO-inf ≥ prod y ≥ completo − 20 pp, cada G)": all(
                fr(res["LOGO informal"][g]) >= fr(P["LOGO informal"][g]) - eps and
                fr(res["LOGO informal"][g]) >= fr(res[f"inf det IA validación {g}"]) - 0.20 - eps for g in GENS),
            "13 fuga enrutado (val ≥ train OOF − 10 pp)": (fr(rtn["inf val (H+IA)"])
                                                          >= fr(rtn["inf train (fuera de pliegue)"]) - 0.10 - eps),
            "14 fuga noticias (FakeDeS B ≤ noticias A OOF + 10 pp)": (
                fr(rtn["banco H FakeDeS B"]) <= fr(rtn["noticias A+copias (fuera de pliegue por medio)"]) + 0.10 + eps),
        }

    def order(ns):
        return sorted(ns, key=lambda n: (-results[n]["int det humanizado (CV)"][0], results[n]["banco FP TOTAL"][0],
                                         results[n]["int FP resúmenes"][0], results[n]["inf FP validación"][0]))
    full = order([n for n, c in checks.items() if all(c.values())])
    cond = order([n for n, c in checks.items() if not all(c.values()) and
                  all(v for kk, v in c.items() if not kk.startswith("12 "))])
    if not gate3_late_ok and not smoke:
        full, cond = [], []
    winner = (full or cond or [None])[0]
    level = "pleno" if full else ("condicionado al 12" if cond else None)

    print("\n# Puerta 3 (referencia recalculada vs fase registro)")
    for kk, (a, b) in gate3.items():
        print(f"  {kk:36s} {a[0]}/{a[1]} vs {b[0]}/{b[1]} {'OK' if a == list(b) else 'NO'}")
    print(f"  puerta 3 CV/LOGO: {'OK' if gate3_late_ok else 'FALLA'}")

    print("\n# Enrutado (tasa s ≥ 0,5 → perfil informal), por enrutador")
    for kk in rt["tres-clases"]:
        print(f"  {kk:48s} " + " | ".join(f"{rn} {fmt(*rt[rn][kk])}" if kk in rt[rn] else f"{rn} -" for rn in rt))
    print("\n# tres-clases: argmax (formal-otro / noticias / informal)")
    for kk, v in a3.items():
        print(f"  {kk:48s} " + " / ".join(f"{c} {v[c]}" for c in CLS))

    print("\n# Tabla (IC95 % Wilson)")
    show = ["int det humanizado (CV)", "humanizado CV enrutado inf: det", "humanizado CV enrutado formal: det",
            "banco FP TOTAL", "banco det TOTAL", "LOGO TOTAL", "int FP resúmenes", "val FP resúmenes (puerta)",
            "dev FP noticias cortas", "dev FP noticias cortas (medios A)", "dev FP noticias cortas (medios no-A)",
            "int det resúmenes IA", "inf FP validación", "inf FP train (fuera de pliegue)",
            "inf FP train (en muestra)", "inf det IA validación"] + [f"inf det IA validación {g}" for g in GENS] + \
        ["inf det IA validación prompt simple", "inf det IA validación prompt editor",
         "inf det IA train (fuera de pliegue)"] + [f"inf det IA train (fuera de pliegue) {g}" for g in GENS] + \
        ["FP banco H enrutados inf", "FP FakeDeS B enrutados inf", "FP res. int H enrutados inf"]
    for name, res in results.items():
        print(f"\n## {name}" + (f"  [C_enrutador={routers[router_of(name)]['C']}]" if name != "producción" else ""))
        for key in show:
            if key in res:
                print(f"  {key:36s} {fmt(*res[key])}")
        print(f"  {'LOGO media':36s} {res['LOGO media']:.1%}  (" +
              " / ".join(f"{g.split('-')[0]} {a}/{bb}" for g, (a, bb) in res["LOGO"].items()) + ")")
        print(f"  {'banco AUROC':36s} {res['banco AUROC']:.4f}")
        print(f"  {'inf AUROC validación':36s} {res['inf AUROC validación']:.4f}")
        print("  LOGO informal: " + " / ".join(f"{g} {a}/{bb} = {a / bb:.1%}" for g, (a, bb) in res["LOGO informal"].items()))
        b, c, p = res["mcnemar"]
        print(f"  McNemar vs producción: +{b} / −{c}, p = {p:.2e}")
        print("  CV por celda: " + "; ".join(f"{kk} {a}/{bb}" for kk, (a, bb) in res["cv celdas"].items()))
        print("  banco: " + "; ".join(f"{kk[6:]} {v[0]}/{v[1]}" for kk, v in res.items()
                                      if kk.startswith("banco ") and isinstance(v, tuple) and "TOTAL" not in kk))
        if name in checks:
            print("  regla: " + " | ".join(f"{kk} {'OK' if v else 'NO'}" for kk, v in checks[name].items()))
    print("\n# Regla aplicada")
    for name, c in checks.items():
        print(f"  {name:34s} falla: {', '.join(kk.split()[0] for kk, v in c.items() if not v) or '—'}")
    print(f"Plenas: {full or 'ninguna'} | condicionadas al 12: {cond or 'ninguna'}")
    print(f"Elegida: {winner + ' (' + level + ')' if winner else 'SIN CANDIDATO (resultado negativo medido)'}")

    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "gate": {"installed": [fp_i, det_i], "refit": [fp_r, det_r],
                                                                  "max_dp": d, "gate3": gate3,
                                                                  "gate3_late_ok": gate3_late_ok},
           "routers": {rn: {"C": rr["C"], "tasas": rt[rn]} for rn, rr in routers.items()}, "argmax3": a3,
           "results": results, "checks": checks, "full": full, "cond": cond, "winner": winner, "level": level,
           "cv_pred": {k: v.tolist() for k, v in cvp.items()},
           "cv_route_humanizado": {k: v.tolist() for k, v in s_cv_hum.items()},
           "smoke": smoke}

    if winner:
        print("\n# Medición final (una vez): humanizado test 290 y test 189, producción frente a la ganadora")
        test189 = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k]
                   if r["split"] == "test"]
        humt = [r for r in humanized_sets(F) if r["split"] == "test"]
        X.prep(test189)
        X.prep(humt)
        final = {}
        for name, m in (("producción", prod), (winner, models[winner])):
            ph = pv(m, humt)
            pt = pv(m, test189)
            f = {"test det humanizado": rate(ph, 1), "test FP resúmenes 189": rate(pt, 0)}
            cells = defaultdict(list)
            for r, p in zip(humt, ph):
                cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(p)
            for kk in sorted(cells):
                f[f"test det humanizado {kk}"] = rate(cells[kk], 1)
            final[name] = f
            print(f"\n## {name}")
            for kk, v in f.items():
                print(f"  {kk:40s} {fmt(*v)}")
        if winner:
            s_t = route(models[winner]["router"], humt)
            final[winner]["test humanizado enrutado inf"] = rate(s_t, 1)
            print(f"  test humanizado enrutado inf           {fmt(*rate(s_t, 1))}")
        out["final"] = final
        if args.write_candidate and not smoke:
            write_candidate(Path(args.write_candidate), winner, level, models[winner])
    print(f"\nTiempo total: {time.time() - t0:.0f} s")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


def write_candidate(d, name, level, m):
    """Parámetros crudos del candidato (staging, fuera del repo)."""
    d.mkdir(parents=True, exist_ok=True)
    rr = m["router"]
    if rr.get("kind") == "tres-clases":
        est = rr["pipe"].est
        router = {"type": "multinomial", "classes": CLS, "features": list(FEATURE_NAMES),
                  "mean": est.scaler_.mean_.tolist(), "scale": est.scaler_.scale_.tolist(),
                  "coef": est.lr_.coef_.tolist(), "intercept": est.lr_.intercept_.tolist(), "C": rr["C"],
                  "s": "softmax(...)[informal]"}
    else:
        router = {"type": "binary", **lr_doc(rr["pipe"], FEATURE_NAMES), "C": rr["C"], "s": "sigmoid"}
    doc = {"variant": name, "level": level, "rule": "fase-noticias/regla.md 2026-12-21 (sha256 0d163425…451c)",
           "combine": m["kind"], "tau": TAU, "router": router,
           "PI": {"h": H_PI, "i": I_PI, "stylometry": {**lr_doc(m["PI"]["style"], FEATURE_NAMES), "C": m["PI"]["C"]},
                  "ensemble": {"intercept": m["PI"]["int"], "coef": [float(c) for c in m["PI"]["coef"]]}},
           "PF": "producción (src/ intacto)"}
    json.dump(doc, open(d / "candidato_noticias.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nCandidato (parámetros crudos) escrito en {d}")


if __name__ == "__main__":
    sys.exit(main())
