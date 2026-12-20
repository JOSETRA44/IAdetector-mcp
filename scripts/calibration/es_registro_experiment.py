#!/usr/bin/env python3
"""Fase «registro» (2026-12-20): señal condicionada al registro formal/informal.

Regla, rejilla y particiones fijadas ANTES de escribir este script en fase-registro/regla.md
(workspace, sha256 f358736f…67d3). Este script la aplica tal cual. Datos idénticos a la fase
«informal-ia» (es_informal_ia_experiment.py): producción V6 + resúmenes (0,5), humanizado (160),
informal emparejado train (1.092 humanos + 691 IA), validación informal (601 + 187).

Enrutador de registro: LR ponderada sobre los 127 rasgos estilométricos, etiqueta = registro
(1 = informal: bloque informal train; 0 = formal: base V6 aumentada + resúmenes train), con pesos
tales que dentro de cada registro humanos e IA pesan igual y los dos registros pesan igual. El
humanizado nunca entra. s(x) = P(informal | x).

Variantes (6):
  enrutado-duro h,i   p = P_I(h,i) si s ≥ 0,5; si no, P_F (= producción intacta)
  mezcla-suave  h,i   p = (1 − s)·P_F + s·P_I(h,i)
  interaccion   h,i   estilometría con rasgos [x, s, s·x] (s fuera de pliegue en train) entrenada con
                      base + resúmenes (0,5) + humanizado (h) + informal (i); ensemble «completo»
con (h, i) ∈ {(1, 0,5), (2, 1)}. P_I(h,i) = modelo «completo» de la fase anterior.

El enrutador se reajusta en cada contexto (CV, LOGO ALIA, LOGO-informal) sin los datos que se le
quitan al perfil: todo lo informal y humanizado es fuera de muestra también para el enrutador.
Criterios 1–12 idénticos a fase-informal-ia/regla.md + 13 (fuga del enrutado).

Uso:
  python -I es_registro_experiment.py <heldout_v6> <fase_hc_heldout> <corpus_resumenes.jsonl>
         <ai_resumenes.jsonl> <corpus_informal.jsonl> <corpus_ia_informal.jsonl>
         [--json out.json] [--write-candidate <dir fuera del repo>]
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import load_corpus  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_informal_ia_experiment import fit_model, fold_of, mcnemar_exact  # noqa: E402
from es_pesos_experiment import BalancedWLR, fit_ens, fmt, load_block, predict, rate, style_est  # noqa: E402
from es_stylometry import FEATURE_NAMES, has_data  # noqa: E402
from es_v6 import V6  # noqa: E402

ALIA_GENS = X.ALIA_GENS
PI_GRID = [(1.0, 0.5), (2.0, 1.0)]
KINDS = ["enrutado-duro", "mezcla-suave", "interaccion"]
VARIANTS = [(k, h, i) for k in KINDS for h, i in PI_GRID]
SUMM_W = 0.5
PROD_BANK = (8, 393, 125, 138)
NFOLD = 5
TAU = 0.5


def vname(kind, h, i):
    return f"{kind} h={h} i={i}"


# ----------------------------------------------------------------------------- enrutador
def router_weights(formal, informal):
    """Dentro de cada registro humanos e IA suman lo mismo; los dos registros suman lo mismo."""
    n = len(formal) + len(informal)
    w = []
    for rows in (formal, informal):
        cnt = Counter(r["label"] for r in rows)
        w += [n / 4 / cnt[r["label"]] for r in rows]
    return np.array(w)


def fit_router(formal, informal):
    rows = formal + informal
    y = np.array([0] * len(formal) + [1] * len(informal))
    g = [r["group"] for r in rows]
    xs = np.array([r["style"] for r in rows])
    wr = router_weights(formal, informal)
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
    pipe = style_est(c).fit(xs, y, sample_weight=wr)
    return {"pipe": pipe, "C": c, "oof": oof, "n_formal": len(formal), "n_informal": len(informal)}


def route(router, rows):
    if not rows:
        return np.array([])
    return router["pipe"].predict_proba(np.array([r["style"] for r in rows]))[:, 1]


# ----------------------------------------------------------------------------- interacción
def ext(xs, s):
    xs = np.asarray(xs, dtype=float)
    s = np.asarray(s, dtype=float)[:, None]
    return np.hstack([xs, s, s * xs])


def fit_style_mat(xm, y, g, wr):
    """Como es_pesos_experiment.fit_style pero sobre una matriz de rasgos dada."""
    best = None
    for c in X.CS:
        p = cross_val_predict(style_est(c), xm, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                              params={"sample_weight": wr})[:, 1]
        ll = float(np.sum(wr * -np.log(np.where(y == 1, p, 1 - p).clip(1e-9))) / wr.sum())
        if best is None or ll < best[1]:
            best = (c, ll)
    c = best[0]
    oof = cross_val_predict(style_est(c), xm, y, cv=GroupKFold(5), groups=g, method="predict_proba",
                            params={"sample_weight": wr})[:, 1]
    return {"pipe": style_est(c).fit(xm, y, sample_weight=wr), "C": c, "oof": oof}


def fit_interaction(router, base, summ, hum, h, inf, i):
    """s de entrenamiento: fuera de pliegue para las filas que vio el enrutador (base+resúmenes+informal,
    en ese orden = el de fit_router); enrutador completo para el humanizado (nunca lo vio)."""
    nb = len(base) + len(summ)
    assert router["n_formal"] == nb and router["n_informal"] == len(inf)
    s_tr = np.concatenate([router["oof"][:nb], route(router, hum), router["oof"][nb:]])
    train = base + summ + hum + inf
    w = np.concatenate([np.ones(len(base)), np.full(len(summ), SUMM_W), np.full(len(hum), h),
                        np.full(len(inf), i)])
    y = np.array([r["label"] for r in train])
    g = [r["group"] for r in train]
    st = fit_style_mat(ext([r["style"] for r in train], s_tr), y, g, w)
    en = fit_ens(train, w, st["oof"])
    return {"kind": "interaccion", "router": router, "style": st["pipe"], "C": st["C"], "int": en["int"],
            "coef": en["coef"], "ens_oof": en["oof"], "y": y, "style_oof": st["oof"], "train_n": len(train)}


# ----------------------------------------------------------------------------- predicción
def pv(model, rows):
    """Probabilidad de IA para cualquier variante (o producción: modelo sin 'kind')."""
    if not rows:
        return np.array([])
    kind = model.get("kind")
    if kind is None:
        return predict(model, rows)
    s = route(model["router"], rows)
    if kind == "interaccion":
        ps = model["style"].predict_proba(ext([r["style"] for r in rows], s))[:, 1]
        ps = np.where([has_data(r["text"]) for r in rows], ps, 0.5)
        xb = np.column_stack([np.array([r["base"] for r in rows]), ps])
        return 1 / (1 + np.exp(-(model["int"] + xb @ model["coef"])))
    pf, pi = predict(model["PF"], rows), predict(model["PI"], rows)
    if kind == "enrutado-duro":
        return np.where(s >= TAU, pi, pf)
    return (1 - s) * pf + s * pi


def build_variants(router, prod_ref, base, summ, hum, inf, cache, key):
    """Las 6 variantes de un contexto. prod_ref = producción del MISMO contexto (P_F)."""
    out = {}
    for h, i in PI_GRID:
        pi_m = fit_model("completo", base, summ, hum, h, None, cache, key + ("PI", h, i), inf, i)
        for kind in ("enrutado-duro", "mezcla-suave"):
            out[vname(kind, h, i)] = {"kind": kind, "router": router, "PF": prod_ref, "PI": pi_m}
        out[vname("interaccion", h, i)] = fit_interaction(router, base, summ, hum, h, inf, i)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    for a in ("heldout", "fase_hc", "corpus", "ai", "informal", "informal_ia"):
        ap.add_argument(a)
    ap.add_argument("--json")
    ap.add_argument("--write-candidate")
    args = ap.parse_args()
    t0 = time.time()
    H, F = Path(args.heldout), Path(args.fase_hc)

    # --- base V6 y banco (idéntico a es_informal_ia_experiment.py)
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
    allbank_h = [r for v in bank_h.values() for r in v]
    allbank_a = [r for v in bank_a.values() for r in v]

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
    assert {r["group"] for r in INF_TA} <= {r["group"] for r in INF_TH}
    assert {r["group"] for r in INF_VA} <= {r["group"] for r in INF_V}
    assert not ({r["group"] for r in INF_T} & {r["group"] for r in INF_V}), "página a ambos lados"
    print(f"Informal train: {len(INF_TH)} humanos + {len(INF_TA)} IA {dict(Counter(r['gen'] for r in INF_TA))} | "
          f"validación {len(INF_V)} humanos + {len(INF_VA)} IA {dict(Counter(r['gen'] for r in INF_VA))}")
    print(f"Humanizado {len(hum)} | resúmenes internos {len(RH)} H / {len(RA)} IA | val. resúmenes {len(val_h)} | "
          f"bloque resúmenes train {len(summ)} | noticias dev {len(news_dev)}")

    # --- puerta: instalado + reajuste de producción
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
    print(f"Base V6 aumentada: {len(base_aug)} filas")
    print(f"\nPuerta: instalado FP {fp_i}/{len(allbank_h)} det {det_i}/{len(allbank_a)}; reajuste FP {fp_r} det {det_r}; "
          f"máx |Δp| = {d:.2e}; C = {prod['C']}", flush=True)
    smoke = bool(os.environ.get("REG_SMOKE"))  # solo prueba de humo del código: submuestra, sin validez
    if not smoke and ((fp_i, len(allbank_h), det_i, len(allbank_a)) != PROD_BANK or (fp_r, det_r) != (fp_i, det_i)
                      or d > 1e-6):
        print("ABORTO: no se replica producción (8/393, 125/138).")
        return 2
    if smoke:
        print("*** PRUEBA DE HUMO (REG_SMOKE): submuestra, C fijo; cifras SIN VALIDEZ ***")
        X.CS[:] = [0.1]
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
        res["dev FP noticias cortas"] = rate(pv(model, news_dev), 0)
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
        if model.get("kind"):  # dónde van los errores formales: enrutados a informal o no
            for lab, rows, p in (("banco H", allbank_h, ph), ("res. int H", RH, None)):
                s = route(model["router"], rows)
                p = pv(model, rows) if p is None else p
                res[f"FP {lab} enrutados inf"] = (int(np.sum((s >= TAU) & (p >= 0.5))), int(np.sum(s >= TAU)))
        return res

    # --- contexto completo
    ts = time.time()
    router = fit_router(base_aug + summ, INF_T)
    print(f"\nEnrutador completo: C={router['C']} formal {router['n_formal']} / informal {router['n_informal']} "
          f"({time.time() - ts:.0f} s)", flush=True)
    models = build_variants(router, prod, base_aug, summ, hum, INF_T, {}, ("all",))
    results = {"producción": evaluate(prod)}
    for name in models:
        results[name] = evaluate(models[name])
    print(f"  variantes completas ajustadas ({time.time() - ts:.0f} s)", flush=True)

    # --- fuga del enrutado (enrutador completo) — tasa s ≥ 0,5 por conjunto
    rt = {}
    for lab, rows in (("inf train H (en muestra)", INF_TH), ("inf train IA (en muestra)", INF_TA),
                      ("inf val H", INF_V), ("inf val IA", INF_VA),
                      *((f"inf val IA {g}", [r for r in INF_VA if r["gen"] == g]) for g in GENS),
                      ("banco H", allbank_h), ("banco IA", allbank_a), ("res. int H", RH), ("res. int IA", RA),
                      ("val res. H", val_h), ("noticias dev", news_dev),
                      *((f"banco H {k}", v) for k, v in bank_h.items()),
                      *((f"banco IA {k}", v) for k, v in bank_a.items()),
                      ("humanizado (enrutador completo)", hum)):
        rt[lab] = rate(route(router, rows), 1)
    s_val = route(router, INF_V + INF_VA)
    s_frm = route(router, allbank_h + allbank_a + RH + RA + val_h + news_dev)
    rt_auc = float(roc_auc_score([1] * len(s_val) + [0] * len(s_frm), np.concatenate([s_val, s_frm])))

    # --- CV humanizado + informal train (5 pliegues), enrutador reajustado en cada pliegue
    print("\nCV humanizado + informal train (5 pliegues: fuente / página base)", flush=True)
    cvp = {name: np.zeros(len(hum)) for name in results}
    cvi = {name: np.zeros(len(INF_T)) for name in results}
    cvp["producción"] = predict(prod, hum)
    cvi["producción"] = predict(prod, INF_T)
    s_cv_inf, s_cv_hum = np.zeros(len(INF_T)), np.zeros(len(hum))
    for k in range(NFOLD):
        ts = time.time()
        tr = [r for r in hum if r["fold"] != k]
        te_idx = [j for j, r in enumerate(hum) if r["fold"] == k]
        te = [hum[j] for j in te_idx]
        itr = [r for r in INF_T if r["fold"] != k]
        ite_idx = [j for j, r in enumerate(INF_T) if r["fold"] == k]
        ite = [INF_T[j] for j in ite_idx]
        rk = fit_router(base_aug + summ, itr)
        s_cv_inf[ite_idx] = route(rk, ite)
        s_cv_hum[te_idx] = route(rk, te)
        mk = build_variants(rk, prod, base_aug, summ, tr, itr, {}, (k,))
        for name, m in mk.items():
            cvp[name][te_idx] = pv(m, te)
            cvi[name][ite_idx] = pv(m, ite)
        del mk
        print(f"  pliegue {k}: humanizado {len(tr)}/{len(te)}, informal {len(itr)}/{len(ite)}, C_enr={rk['C']} "
              f"({time.time() - ts:.0f} s)", flush=True)
    rt["inf train H (fuera de pliegue)"] = rate(s_cv_inf[is_h], 1)
    rt["inf train IA (fuera de pliegue)"] = rate(s_cv_inf[~is_h], 1)
    rt["inf train (fuera de pliegue)"] = rate(s_cv_inf, 1)
    rt["inf val (H+IA)"] = rate(s_val, 1)
    rt["humanizado (CV)"] = rate(s_cv_hum, 1)
    gen_t = np.array([r.get("gen", "") for r in INF_T])
    for g in GENS:
        rt[f"inf train IA {g} (fuera de pliegue)"] = rate(s_cv_inf[gen_t == g], 1)
    cells_r = defaultdict(list)
    for r, s in zip(hum, s_cv_hum):
        cells_r[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(s)
    for kk, v in sorted(cells_r.items()):
        rt[f"humanizado (CV) {kk}"] = rate(v, 1)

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
        sel = s_cv_hum >= TAU
        res["humanizado CV enrutado inf: det"] = (int(np.sum(hit & sel)), int(sel.sum()))
        res["humanizado CV enrutado formal: det"] = (int(np.sum(hit & ~sel)), int((~sel).sum()))

    # --- LOGO ALIA: P_F = producción sin el generador; P_I, interacción y enrutador también sin él
    print("\nLOGO ALIA (producción, enrutador y perfiles rehechos sin el generador)", flush=True)
    for gen in ALIA_GENS:
        ts = time.time()
        base_g = X.with_short(corpus + news_a + [r for r in alia_train if r["origin"] != gen])
        if smoke:
            base_g = base_g[::10]
        prod_g = fit_model("completo", base_g, summ, [], 0.0, None, {}, ("prod",))
        rows = bank_a[f"ALIA {gen}"]
        results["producción"].setdefault("LOGO", {})[gen] = rate(predict(prod_g, rows), 1)
        hum_g = [r for r in hum if r["gen"] != gen]
        rg = fit_router(base_g + summ, INF_T)
        mg = build_variants(rg, prod_g, base_g, summ, hum_g, INF_T, {}, (gen,))
        for name, m in mg.items():
            results[name].setdefault("LOGO", {})[gen] = rate(pv(m, rows), 1)
        del mg
        print(f"  fuera {gen:18s} (humanizado {len(hum_g)}) ({time.time() - ts:.0f} s)", flush=True)
    for res in results.values():
        res["LOGO media"] = float(np.mean([a / b for a, b in res["LOGO"].values()]))
        res["LOGO TOTAL"] = (sum(v[0] for v in res["LOGO"].values()), sum(v[1] for v in res["LOGO"].values()))

    # --- LOGO-informal por generador (sesgo)
    print("\nLOGO informal por generador (enrutador y perfiles sin la IA informal de G)", flush=True)
    for g in GENS:
        ts = time.time()
        inf_g = [r for r in INF_T if r.get("gen") != g]
        rows = [r for r in INF_VA if r["gen"] == g]
        results["producción"].setdefault("LOGO informal", {})[g] = rate(predict(prod, rows), 1)
        rg = fit_router(base_aug + summ, inf_g)
        rt[f"LOGO-inf {g}: val IA {g} enrutada inf"] = rate(route(rg, rows), 1)
        mg = build_variants(rg, prod, base_aug, summ, hum, inf_g, {}, ("logoinf", g))
        for name, m in mg.items():
            results[name].setdefault("LOGO informal", {})[g] = rate(pv(m, rows), 1)
        del mg
        print(f"  fuera IA {g:8s} (bloque informal {len(inf_g)}) ({time.time() - ts:.0f} s)", flush=True)

    # --- regla (regla.md)
    P = results["producción"]
    pk, pn = P["int det humanizado (CV)"]
    eps = 1e-12
    oof_rate = rt["inf train (fuera de pliegue)"][0] / rt["inf train (fuera de pliegue)"][1]
    val_rate = rt["inf val (H+IA)"][0] / rt["inf val (H+IA)"][1]

    def fr(t):
        return t[0] / t[1]

    checks = {}
    for name, res in results.items():
        if name == "producción":
            continue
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
            "13 fuga enrutado (val ≥ train OOF − 10 pp)": val_rate >= oof_rate - 0.10 - eps,
        }
    accepted = [n for n, c in checks.items() if all(c.values())]
    accepted.sort(key=lambda n: (-results[n]["int det humanizado (CV)"][0], results[n]["banco FP TOTAL"][0],
                                 results[n]["int FP resúmenes"][0], results[n]["inf FP validación"][0]))
    winner = accepted[0] if accepted else None

    print("\n# Enrutado (tasa s ≥ 0,5 → perfil informal)")
    print(f"  AUROC registro (validación informal frente a todo lo formal evaluado): {rt_auc:.4f}")
    for kk, v in rt.items():
        print(f"  {kk:44s} {fmt(*v)}")

    print("\n# Tabla (IC95 % Wilson)")
    show = ["int det humanizado (CV)", "humanizado CV enrutado inf: det", "humanizado CV enrutado formal: det",
            "banco FP TOTAL", "banco det TOTAL", "LOGO TOTAL", "int FP resúmenes", "val FP resúmenes (puerta)",
            "dev FP noticias cortas", "int det resúmenes IA", "inf FP validación", "inf FP train (fuera de pliegue)",
            "inf FP train (en muestra)", "inf det IA validación"] + [f"inf det IA validación {g}" for g in GENS] + \
        ["inf det IA validación prompt simple", "inf det IA validación prompt editor",
         "inf det IA train (fuera de pliegue)"] + [f"inf det IA train (fuera de pliegue) {g}" for g in GENS] + \
        ["FP banco H enrutados inf", "FP res. int H enrutados inf"]
    for name, res in results.items():
        m = models.get(name, prod)
        extra = f"C_estil={m['C']}" if "C" in m else f"C_PI={m['PI']['C']}"
        print(f"\n## {name}  [{extra}; C_enrutador={router['C']}]")
        for key in show:
            if key in res:
                print(f"  {key:36s} {fmt(*res[key])}")
        print(f"  {'LOGO media':36s} {res['LOGO media']:.1%}  (" +
              " / ".join(f"{g.split('-')[0]} {a}/{bb}" for g, (a, bb) in res["LOGO"].items()) + ")")
        print(f"  {'banco AUROC':36s} {res['banco AUROC']:.4f}")
        print(f"  {'inf AUROC validación':36s} {res['inf AUROC validación']:.4f}")
        print("  LOGO informal (validación IA de G, sin la IA de G en train): " +
              " / ".join(f"{g} {a}/{bb} = {a / bb:.1%}" for g, (a, bb) in res["LOGO informal"].items()))
        b, c, p = res["mcnemar"]
        print(f"  McNemar vs producción: +{b} / −{c}, p = {p:.2e}")
        print("  CV por celda: " + "; ".join(f"{kk} {a}/{bb}" for kk, (a, bb) in res["cv celdas"].items()))
        print("  banco: " + "; ".join(f"{kk[6:]} {v[0]}/{v[1]}" for kk, v in res.items()
                                      if kk.startswith("banco ") and isinstance(v, tuple) and "TOTAL" not in kk))
        if name in checks:
            print("  regla: " + " | ".join(f"{kk} {'OK' if v else 'NO'}" for kk, v in checks[name].items()))
    print("\n# Regla aplicada")
    for name, c in checks.items():
        print(f"  {name:28s} falla: {', '.join(kk.split()[0] for kk, v in c.items() if not v) or '—'}")
    print(f"Aceptables: {accepted or 'ninguna'}")
    print(f"Elegida: {winner or 'SIN CANDIDATO (resultado negativo medido)'}")

    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "gate": {"installed": [fp_i, det_i], "refit": [fp_r, det_r],
                                                                  "max_dp": d},
           "router": {"C": router["C"], "auroc_registro": rt_auc, "tasas": rt},
           "results": results, "checks": checks, "accepted": accepted, "winner": winner,
           "cv_pred": {k: v.tolist() for k, v in cvp.items()},
           "cv_pred_informal_train": {k: v.tolist() for k, v in cvi.items()},
           "cv_route_humanizado": s_cv_hum.tolist(), "cv_route_informal_train": s_cv_inf.tolist(),
           "informal_ids": {"train": [r["id"] for r in INF_T], "validacion": [r["id"] for r in INF_V],
                            "validacion_ia": [r["id"] for r in INF_VA]}}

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
            sc = np.array([r["id"].startswith("scielo-abs:") if "id" in r else False for r in test189])
            f["test FP resúmenes SciELO"] = rate(pt[sc], 0)
            f["test FP resúmenes UCSM"] = rate(pt[~sc], 0)
            final[name] = f
            print(f"\n## {name}")
            for kk, v in f.items():
                print(f"  {kk:40s} {fmt(*v)}")
        out["final"] = final
        if args.write_candidate:
            write_candidate(Path(args.write_candidate), winner, models[winner])
    print(f"\nTiempo total: {time.time() - t0:.0f} s")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


def lr_doc(pipe, names):
    sc, lr = pipe.scaler_, pipe.lr_
    return {"features": names, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def write_candidate(d, name, m):
    """Parámetros crudos del candidato (staging, fuera del repo). El empaquetado al contrato del motor
    se decide después del informe."""
    d.mkdir(parents=True, exist_ok=True)
    doc = {"variant": name, "rule": "fase-registro/regla.md 2026-12-20", "tau": TAU,
           "router": {**lr_doc(m["router"]["pipe"], FEATURE_NAMES), "C": m["router"]["C"]}}
    if m["kind"] == "interaccion":
        names = list(FEATURE_NAMES) + ["s"] + [f"s*{f}" for f in FEATURE_NAMES]
        doc["stylometry"] = {**lr_doc(m["style"], names), "C": m["C"]}
        doc["ensemble"] = {"intercept": m["int"], "coef": [float(c) for c in m["coef"]]}
    else:
        doc["PI"] = {"stylometry": {**lr_doc(m["PI"]["style"], FEATURE_NAMES), "C": m["PI"]["C"]},
                     "ensemble": {"intercept": m["PI"]["int"], "coef": [float(c) for c in m["PI"]["coef"]]}}
        doc["PF"] = "producción (src/ intacto)"
    json.dump(doc, open(d / "candidato_registro.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nCandidato (parámetros crudos) escrito en {d}")


if __name__ == "__main__":
    sys.exit(main())
