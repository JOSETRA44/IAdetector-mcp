#!/usr/bin/env python3
"""Fase «informal-ia» (2026-12-19): humanizado + bloque informal EMPAREJADO (humano + IA).

Regla, rejilla y particiones fijadas ANTES de experimentar en fase-informal-ia/regla.md
(workspace). Este script la aplica tal cual. Deriva de es_informal_experiment.py: el bloque
informal train pasa a ser humanos (etiqueta 0) + IA informal generada por Codex y Claude
(etiqueta 1, emparejada por página base y banda), mismo peso i y mismo grupo (página base).
Criterios nuevos: 11 (detección IA informal de validación ≥ producción) y 12 (sesgo de
generador: LOGO-informal por generador sobre la validación IA de ese generador).

Producción = V6 + «completo w=0,5» (bloque resúmenes). Variantes: producción + bloque
humanizado (160 reescrituras, peso h ∈ {1, 2}) + bloque informal train (comentarios de
discusiones de es.wikipedia pre-2022-11, peso i ∈ {0,5, 1}), modo completo /
solo_estilometria (ensemble de producción congelado). 8 variantes.

Humanizado CV: 5 pliegues por fuente (sha1(source_id) % 5); en cada pliegue sale también el
pliegue del bloque informal (sha1(página base) % 5) → FP informal train fuera de pliegue.
Validación informal (páginas base no vistas): puerta 9. Humanizado test (290) y test 189 solo al
final y solo si hay ganadora. Validación de resúmenes (320) solo como puerta.

Uso:
  python -I es_informal_experiment.py <heldout_v6> <fase_hc_heldout> <corpus_resumenes.jsonl>
         <ai_resumenes.jsonl> <corpus_informal.jsonl> <corpus_ia_informal.jsonl>
         [--json out.json] [--write-candidate <dir>]
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import PROD, load_corpus  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_pesos_experiment import NAMES, fit_ens, fit_style, fmt, load_block, predict, rate  # noqa: E402
from es_stylometry import model_document  # noqa: E402
from es_v6 import STYLE, V6, WEIGHTS  # noqa: E402

ALIA_GENS = X.ALIA_GENS
MODES = ["completo", "solo_estilometria"]
HUM_WEIGHTS = [1.0, 2.0]
INF_WEIGHTS = [0.5, 1.0]
GRID = [(h, i) for h in HUM_WEIGHTS for i in INF_WEIGHTS]
SUMM_W = 0.5
PROD_BANK = (8, 393, 125, 138)
NFOLD = 5


def fold_of(source_id):
    return int(hashlib.sha1(source_id.encode("utf-8")).hexdigest(), 16) % NFOLD


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def vname(mode, h, i):
    return f"{mode} h={h} i={i}"


def fit_model(mode, base, summ, hum, h, prod, cache, key, inf=(), i=0.0):
    """Producción (+ humanizado a peso h + informal a peso i). prod = producción de la MISMA base."""
    inf = list(inf)
    train = base + summ + hum + inf
    w = np.concatenate([np.ones(len(base)), np.full(len(summ), SUMM_W), np.full(len(hum), h),
                        np.full(len(inf), i)])
    if key not in cache:
        cache[key] = fit_style(train, w)
    st = cache[key]
    if mode == "completo":
        en = fit_ens(train, w, st["oof"])
        return {"style": st["pipe"], "C": st["C"], "int": en["int"], "coef": en["coef"], "ens_oof": en["oof"],
                "y": en["y"], "style_oof": st["oof"], "train_n": len(train)}
    return {"style": st["pipe"], "C": st["C"], "int": prod["int"], "coef": prod["coef"].copy(),
            "style_oof": st["oof"], "y": np.array([r["label"] for r in train]), "train_n": len(train)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout")
    ap.add_argument("fase_hc")
    ap.add_argument("corpus")
    ap.add_argument("ai")
    ap.add_argument("informal")
    ap.add_argument("informal_ia")
    ap.add_argument("--json")
    ap.add_argument("--write-candidate")
    args = ap.parse_args()
    t0 = time.time()
    H, F = Path(args.heldout), Path(args.fase_hc)
    prodjson = json.load(open(PROD))

    # --- base V6 y banco (idéntico a es_pesos_experiment.py)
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

    # --- bloque resúmenes (producción) y validación (solo puerta)
    hum_s, ai_s = load_block(args.corpus, args.ai)
    X.prep(hum_s)
    X.prep(ai_s)
    summ = [r for r in hum_s + ai_s if r["split"] == "train"]
    val_h = [r for r in hum_s if r["split"] == "validacion"]

    # --- resúmenes internos (nunca vistos por producción)
    ss = short_sets(F, H)
    RH = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k] if r["split"] == "dev"]
    RH += X.load(F / "train_human_ucsm_resumenes.jsonl") + X.load(F / "train_human_scielo_resumenes.jsonl")
    RA = [r for r in ss["IA: resúmenes (mismo título)"] if r["split"] == "dev"] + X.load(F / "train_ai_resumenes.jsonl")
    X.prep(RH)
    X.prep(RA)

    # --- bloque humanizado: grupo = grupo de su fuente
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
    # --- corpus informal: grupo = página base; pliegue = sha1(página base) % 5
    INF_T, INF_V = [], []
    for line in open(args.informal, encoding="utf-8"):
        if not line.strip():
            continue
        raw = json.loads(line)
        m = raw["meta"]
        r = {"id": raw["question"], "group": "wikidisc:" + m["base_page"], "label": 0,
             "text": raw["human_answers"][0], "meta": m, "origin": "informal", "fold": fold_of(m["base_page"])}
        (INF_T if m["split"] == "train" else INF_V).append(r)
    INF_TA, INF_VA = [], []
    for line in open(args.informal_ia, encoding="utf-8"):
        if not line.strip():
            continue
        raw = json.loads(line)
        m = raw["meta"]
        r = {"id": raw["question"], "group": "wikidisc:" + m["base_page"], "label": 1,
             "text": raw["chatgpt_answers"][0], "meta": m, "origin": "informal_ia", "fold": fold_of(m["base_page"]),
             "gen": m["generator"]}
        (INF_TA if m["split"] == "train" else INF_VA).append(r)
    for rows in (INF_T, INF_V, INF_TA, INF_VA):
        X.prep(rows)
    INF_TH = INF_T
    INF_T = INF_TH + INF_TA  # bloque informal train emparejado
    is_h = np.array([r["label"] == 0 for r in INF_T])
    GENS = sorted({r["gen"] for r in INF_TA + INF_VA})
    tr_pages, va_pages = {r["group"] for r in INF_TH}, {r["group"] for r in INF_V}
    assert {r["group"] for r in INF_TA} <= tr_pages and {r["group"] for r in INF_VA} <= va_pages, "IA fuera de su split"
    print(f"IA informal: train {len(INF_TA)} " + str(dict(Counter(r['gen'] for r in INF_TA))) +
          f" | validación {len(INF_VA)} " + str(dict(Counter(r['gen'] for r in INF_VA))))
    mins_ok = (len(INF_TA) >= 500 and all(sum(r["gen"] == g for r in INF_TA) >= 200 for g in GENS) and
               len(INF_VA) >= 100 and all(sum(r["gen"] == g for r in INF_VA) >= 40 for g in GENS) and len(GENS) == 2)
    if not mins_ok:
        print("PARADA: no se alcanzan los mínimos de corpus IA de la regla.")
        return 4
    print(f"Corpus informal humano: train {len(INF_TH)} ({len({r['group'] for r in INF_TH})} páginas base; pliegues "
          f"{dict(sorted(Counter(r['fold'] for r in INF_TH).items()))}) | validación {len(INF_V)} "
          f"({len({r['group'] for r in INF_V})} páginas base)")
    assert not ({r["group"] for r in INF_T} & {r["group"] for r in INF_V}), "página a ambos lados"
    print(f"Bloque humanizado: {len(hum)} reescrituras, {len({r['meta']['source_id'] for r in hum})} fuentes; "
          f"pliegues {dict(sorted(Counter(r['fold'] for r in hum).items()))}")
    print(f"Resúmenes internos: {len(RH)} humanos, {len(RA)} IA | validación (puerta) {len(val_h)} | "
          f"bloque resúmenes train {len(summ)}")

    # --- puerta: instalado + reajuste de producción
    base_aug = X.with_short(corpus + news_a + alia_train)
    inst = V6()
    p_inst = np.array([inst.prob(r["text"]) for r in allbank_h + allbank_a])
    fp_i = int(np.sum(p_inst[: len(allbank_h)] >= 0.5))
    det_i = int(np.sum(p_inst[len(allbank_h):] >= 0.5))
    cache = {}
    prod = fit_model("completo", base_aug, summ, [], 0.0, None, cache, ("prod",))
    p_ref = predict(prod, allbank_h + allbank_a)
    d = float(np.max(np.abs(p_ref - p_inst)))
    fp_r = int(np.sum(p_ref[: len(allbank_h)] >= 0.5))
    det_r = int(np.sum(p_ref[len(allbank_h):] >= 0.5))
    print(f"Base V6 aumentada: {len(base_aug)} filas; bloque resúmenes {len(summ)}")
    print(f"\nPuerta: instalado FP {fp_i}/{len(allbank_h)} det {det_i}/{len(allbank_a)}; reajuste FP {fp_r} det {det_r}; "
          f"máx |Δp| = {d:.2e}; C = {prod['C']}", flush=True)
    if (fp_i, len(allbank_h), det_i, len(allbank_a)) != PROD_BANK or (fp_r, det_r) != (fp_i, det_i) or d > 1e-6:
        print("ABORTO: no se replica producción (8/393, 125/138).")
        return 2

    def evaluate(model):
        res = {}
        ph, pa = predict(model, allbank_h), predict(model, allbank_a)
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
        prh, pra = predict(model, RH), predict(model, RA)
        res["int FP resúmenes"] = rate(prh, 0)
        res["int det resúmenes IA"] = rate(pra, 1)
        res["val FP resúmenes (puerta)"] = rate(predict(model, val_h), 0)
        res["dev FP noticias cortas"] = rate(predict(model, news_dev), 0)
        res["inf FP validación"] = rate(predict(model, INF_V), 0)
        res["inf FP train (en muestra)"] = rate(predict(model, INF_TH), 0)
        pva = predict(model, INF_VA)
        res["inf det IA validación"] = rate(pva, 1)
        for g in GENS:
            sel = np.array([r["gen"] == g for r in INF_VA])
            res[f"inf det IA validación {g}"] = rate(pva[sel], 1)
        for pt in ("simple", "editor"):
            sel = np.array([r["meta"]["prompt_type"] == pt for r in INF_VA])
            res[f"inf det IA validación prompt {pt}"] = rate(pva[sel], 1)
        res["inf AUROC validación"] = float(roc_auc_score([0] * len(INF_V) + [1] * len(INF_VA),
                                                          np.concatenate([predict(model, INF_V), pva])))
        return res

    results = {"producción": evaluate(prod)}
    models = {}
    for h, i in GRID:
        for mode in MODES:
            name = vname(mode, h, i)
            ts = time.time()
            models[name] = fit_model(mode, base_aug, summ, hum, h, prod, cache, ("all", h, i), INF_T, i)
            results[name] = evaluate(models[name])
            print(f"  ajustada {name:30s} C={models[name]['C']} ({time.time() - ts:.0f} s)", flush=True)

    # --- CV del humanizado por fuente
    print("\nCV humanizado + informal train (5 pliegues: fuente / página base)", flush=True)
    cvp = {name: np.zeros(len(hum)) for name in results}
    cvi = {name: np.zeros(len(INF_T)) for name in results}
    cvp["producción"] = predict(prod, hum)
    cvi["producción"] = predict(prod, INF_T)
    for k in range(NFOLD):
        ts = time.time()
        tr = [r for r in hum if r["fold"] != k]
        te_idx = [j for j, r in enumerate(hum) if r["fold"] == k]
        te = [hum[j] for j in te_idx]
        itr = [r for r in INF_T if r["fold"] != k]
        ite_idx = [j for j, r in enumerate(INF_T) if r["fold"] == k]
        ite = [INF_T[j] for j in ite_idx]
        cv_cache = {}
        for h, i in GRID:
            for mode in MODES:
                m = fit_model(mode, base_aug, summ, tr, h, prod, cv_cache, (k, h, i), itr, i)
                cvp[vname(mode, h, i)][te_idx] = predict(m, te)
                cvi[vname(mode, h, i)][ite_idx] = predict(m, ite)
        print(f"  pliegue {k}: humanizado {len(tr)}/{len(te)}, informal {len(itr)}/{len(ite)} "
              f"({time.time() - ts:.0f} s)", flush=True)
    gen_t = np.array([r.get("gen", "") for r in INF_T])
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
        b = int(np.sum(~prod_hit & hit))
        c = int(np.sum(prod_hit & ~hit))
        res["mcnemar"] = (b, c, mcnemar_exact(b, c))
        cells = defaultdict(list)
        for r, x in zip(hum, hit):
            cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(x)
        res["cv celdas"] = {kk: (int(sum(v)), len(v)) for kk, v in sorted(cells.items())}

    # --- LOGO (también fuera las reescrituras de fuentes del generador)
    print("\nLOGO (producción rehecha sin el generador; humanizado sin sus reescrituras)", flush=True)
    for gen in ALIA_GENS:
        ts = time.time()
        base_g = X.with_short(corpus + news_a + [r for r in alia_train if r["origin"] != gen])
        lc = {}
        prod_g = fit_model("completo", base_g, summ, [], 0.0, None, lc, ("prod",))
        rows = bank_a[f"ALIA {gen}"]
        results["producción"].setdefault("LOGO", {})[gen] = rate(predict(prod_g, rows), 1)
        hum_g = [r for r in hum if r["gen"] != gen]
        for h, i in GRID:
            for mode in MODES:
                m = fit_model(mode, base_g, summ, hum_g, h, prod_g, lc, (gen, h, i), INF_T, i)
                results[vname(mode, h, i)].setdefault("LOGO", {})[gen] = rate(predict(m, rows), 1)
        print(f"  fuera {gen:18s} (humanizado {len(hum_g)}) ({time.time() - ts:.0f} s)", flush=True)
    for res in results.values():
        res["LOGO media"] = float(np.mean([a / b for a, b in res["LOGO"].values()]))
        res["LOGO TOTAL"] = (sum(v[0] for v in res["LOGO"].values()), sum(v[1] for v in res["LOGO"].values()))

    # --- LOGO por generador informal (sesgo): sin la IA informal de G; se mide la validación IA de G
    print("\nLOGO informal por generador (bloque informal sin la IA de G; detección en validación IA de G)", flush=True)
    for g in GENS:
        ts = time.time()
        inf_g = [r for r in INF_T if r.get("gen") != g]
        rows = [r for r in INF_VA if r["gen"] == g]
        results["producción"].setdefault("LOGO informal", {})[g] = rate(predict(prod, rows), 1)
        lc = {}
        for h, i in GRID:
            for mode in MODES:
                m = fit_model(mode, base_aug, summ, hum, h, prod, lc, ("logoinf", g, h, i), inf_g, i)
                results[vname(mode, h, i)].setdefault("LOGO informal", {})[g] = rate(predict(m, rows), 1)
        print(f"  fuera IA {g:8s} (bloque informal {len(inf_g)}) ({time.time() - ts:.0f} s)", flush=True)

    # --- regla (regla.md)
    P = results["producción"]
    pk, pn = P["int det humanizado (CV)"]
    eps = 1e-12
    checks = {}
    for name, res in results.items():
        if name == "producción":
            continue
        k, n = res["int det humanizado (CV)"]
        ak, an = res["int det resúmenes IA"]
        bk, bn = P["int det resúmenes IA"]
        nk, nn = res["dev FP noticias cortas"]
        qk, qn = P["dev FP noticias cortas"]
        checks[name] = {
            "1 humanizado CV ≥ +10 pp y McNemar p<0,05": (k / n - pk / pn) >= 0.10 - eps and res["mcnemar"][2] < 0.05,
            "2 FP banco ≤ 8/393": res["banco FP TOTAL"][0] <= 8,
            "3 det banco ≥ 123/138": res["banco det TOTAL"][0] >= 123,
            "4 LOGO media ≥ 82 %": res["LOGO media"] >= 0.82 - eps,
            "5 FP resúmenes int ≤ 52/295": res["int FP resúmenes"][0] <= 52,
            "6 FP validación ≤ 39/320": res["val FP resúmenes (puerta)"][0] <= 39,
            "7 FP noticias ≤ prod + 1 pp": nk / nn <= qk / qn + 0.01 + eps,
            "8 det resúmenes IA int ≥ prod − 3 pp": ak / an >= bk / bn - 0.03 - eps,
            "9 FP informal val ≤ prod + 1 pp": (res["inf FP validación"][0] / res["inf FP validación"][1]
                                                <= P["inf FP validación"][0] / P["inf FP validación"][1] + 0.01 + eps),
            "10 FP informal train OOF ≤ prod + 1 pp": (
                res["inf FP train (fuera de pliegue)"][0] / res["inf FP train (fuera de pliegue)"][1]
                <= P["inf FP train (fuera de pliegue)"][0] / P["inf FP train (fuera de pliegue)"][1] + 0.01 + eps),
            "11 det IA informal val ≥ prod": (res["inf det IA validación"][0] / res["inf det IA validación"][1]
                                              >= P["inf det IA validación"][0] / P["inf det IA validación"][1] - eps),
            "12 sesgo generador (LOGO-inf ≥ prod y ≥ completo − 20 pp, cada G)": all(
                res["LOGO informal"][g][0] / res["LOGO informal"][g][1]
                >= P["LOGO informal"][g][0] / P["LOGO informal"][g][1] - eps and
                res["LOGO informal"][g][0] / res["LOGO informal"][g][1]
                >= res[f"inf det IA validación {g}"][0] / res[f"inf det IA validación {g}"][1] - 0.20 - eps
                for g in GENS),
        }
    accepted = [n for n, c in checks.items() if all(c.values())]
    accepted.sort(key=lambda n: (-results[n]["int det humanizado (CV)"][0], results[n]["banco FP TOTAL"][0],
                                 results[n]["int FP resúmenes"][0], results[n]["inf FP validación"][0]))
    winner = accepted[0] if accepted else None

    print("\n# Tabla (selección: CV humanizado interno + banco + LOGO + resúmenes internos + noticias dev; "
          "validación solo puerta; IC95 % Wilson)")
    show = ["int det humanizado (CV)", "banco FP TOTAL", "banco det TOTAL", "LOGO TOTAL", "int FP resúmenes",
            "val FP resúmenes (puerta)", "dev FP noticias cortas", "int det resúmenes IA", "inf FP validación",
            "inf FP train (fuera de pliegue)", "inf FP train (en muestra)", "inf det IA validación"] + \
        [f"inf det IA validación {g}" for g in GENS] + \
        ["inf det IA validación prompt simple", "inf det IA validación prompt editor",
         "inf det IA train (fuera de pliegue)"] + [f"inf det IA train (fuera de pliegue) {g}" for g in GENS]
    for name, res in results.items():
        print(f"\n## {name}" + (f"  [C={models[name]['C']}]" if name in models else f"  [C={prod['C']}]"))
        for key in show:
            print(f"  {key:32s} {fmt(*res[key])}")
        print(f"  {'LOGO media':32s} {res['LOGO media']:.1%}  (" +
              " / ".join(f"{g.split('-')[0]} {a}/{bb}" for g, (a, bb) in res["LOGO"].items()) + ")")
        print(f"  {'banco AUROC':32s} {res['banco AUROC']:.4f}")
        print(f"  {'inf AUROC validación':32s} {res['inf AUROC validación']:.4f}")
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
    print(f"Aceptables: {accepted or 'ninguna'}")
    print(f"Elegida: {winner or 'SIN CANDIDATO (resultado negativo medido)'}")

    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "gate": {"installed": [fp_i, det_i], "refit": [fp_r, det_r],
                                                                  "max_dp": d},
           "results": results, "checks": checks, "accepted": accepted, "winner": winner,
           "cv_pred": {k: v.tolist() for k, v in cvp.items()},
           "cv_pred_informal_train": {k: v.tolist() for k, v in cvi.items()},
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
            f = {"test det humanizado": rate(predict(m, humt), 1),
                 "test FP resúmenes 189": rate(predict(m, test189), 0)}
            ph = predict(m, humt)
            cells = defaultdict(list)
            for r, p in zip(humt, ph):
                cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(p)
            for kk in sorted(cells):
                f[f"test det humanizado {kk}"] = rate(cells[kk], 1)
            pt = predict(m, test189)
            sc = np.array([r["id"].startswith("scielo-abs:") for r in test189])
            f["test FP resúmenes SciELO"] = rate(pt[sc], 0)
            f["test FP resúmenes UCSM"] = rate(pt[~sc], 0)
            final[name] = f
            print(f"\n## {name}")
            for kk, v in f.items():
                print(f"  {kk:40s} {fmt(*v)}")
        out["final"] = final
        if args.write_candidate:
            write_candidate(Path(args.write_candidate), winner, models[winner], base_aug, summ, hum, INF_T, results)
        out["candidate"] = args.write_candidate
    print(f"\nTiempo total: {time.time() - t0:.0f} s")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


def write_candidate(d, name, m, base_aug, summ, hum, inf, results):
    import shutil
    d.mkdir(parents=True, exist_ok=True)
    mode, rest = name.split(" h=")
    h, i = rest.split(" i=")
    trained = {"samples": int(len(base_aug) + len(summ) + len(hum) + len(inf)), "baseV6Samples": int(len(base_aug)),
               "informalBlock": {"rows": len(inf), "basePages": len({r["group"] for r in inf}),
                                 "humanRows": sum(1 for r in inf if r["label"] == 0),
                                 "aiRows": dict(Counter(r.get("gen") for r in inf if r["label"] == 1)),
                                 "source": "humanos: es.wikipedia discusiones pre-2022-11 (CC BY-SA); IA: Codex "
                                           "gpt-6-luna + Claude claude-sonnet-5-5, emparejada por página base y banda",
                                 "blockSampleWeight": float(i)},
               "summariesBlock": {"rows": len(summ), "blockSampleWeight": SUMM_W},
               "humanizedBlock": {"rows": len(hum), "sources": len({r["meta"]["source_id"] for r in hum}),
                                  "humanizers": dict(Counter(f"{r['meta']['humanizer']}/{r['meta']['strategy']}"
                                                             for r in hum)),
                                  "blockSampleWeight": float(h)},
               "variant": name, "script": "scripts/calibration/es_informal_ia_experiment.py",
               "rule": "fase-informal-ia/regla.md 2026-12-19"}
    sc, lr = m["style"].scaler_, m["style"].lr_
    doc = model_document(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0],
                         version="2.4-experimento-humanizado-informal-ia-2026-12-19",
                         extra={"trainedOn": {**trained, "C": m["C"], "classWeight": "balanced (ponderado)"}})
    json.dump(doc, open(d / "SpanishStylometry.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if mode == "solo_estilometria":
        shutil.copy(WEIGHTS, d / "EnsembleWeightsEs.json")
    else:
        y, oof = m["y"], m["ens_oof"]
        r = results[name]
        doc = {"intercept": m["int"], "weights": {n: float(c) for n, c in zip(NAMES, m["coef"])},
               "trainedOn": {**trained, "cvAccuracy": float(np.mean((oof >= 0.5) == y))},
               "evaluation": {"method": "GroupKFold(5) por grupo; estilometría apilada fuera de muestra; "
                                        "reescrituras humanizadas en el grupo de su fuente",
                              "groupedByQuestion": {"auroc": float(roc_auc_score(y, oof))},
                              "heldOut": {"humanFalsePositives": "{}/{}".format(*r["banco FP TOTAL"]),
                                          "aiDetected": "{}/{}".format(*r["banco det TOTAL"]),
                                          "auroc": round(r["banco AUROC"], 4),
                                          "note": "Python (réplica); falta paridad con el motor real"}}}
        json.dump(doc, open(d / "EnsembleWeightsEs.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    y = m["y"]
    hh = np.sort(m["style_oof"][y == 0])
    rng = {"p10": round(float(np.percentile(hh, 10)), 6), "median": round(float(np.percentile(hh, 50)), 6),
           "p90": round(float(np.percentile(hh, 90)), 6), "samples": int(len(hh))}
    json.dump(rng, open(d / "es-stylometry_human_range.json", "w"), indent=2)
    print(f"\nCandidato escrito en {d} (rango humano es-stylometry: {rng})")


if __name__ == "__main__":
    sys.exit(main())
