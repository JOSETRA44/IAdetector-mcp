#!/usr/bin/env python3
"""Fase «siguiente límite» (2026-12-19): ¿sube la detección de humanizado sin romper nada?

Regla, rejilla y particiones fijadas ANTES de ajustar ninguna variante en
fase-siguiente/regla.md (workspace). Este script la aplica tal cual.

Producción = V6 + «completo w=0,5» (es_pesos_experiment.py). Variantes: producción +
bloque humanizado (hum_train_*: 160 reescrituras de 40 textos IA del entrenamiento V6),
peso h ∈ {0,5, 1, 2}, modo completo / solo_estilometria (ensemble de producción congelado).

Detección de humanizado para elegir: CV de 5 pliegues por fuente (sha1(source_id) % 5)
sobre los 160. Humanizado test (290) y test 189 solo al final y solo si hay ganadora.
Validación de resúmenes (320) solo como puerta de no-rotura.

Uso:
  python -I es_siguiente_experiment.py <heldout_v6> <fase_hc_heldout> <corpus.jsonl> <ai_resumenes.jsonl>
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
HUM_WEIGHTS = [0.5, 1.0, 2.0]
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


def fit_model(mode, base, summ, hum, h, prod, cache, key):
    """Producción (+ bloque humanizado a peso h). prod = modelo de producción de la MISMA base."""
    train = base + summ + hum
    w = np.concatenate([np.ones(len(base)), np.full(len(summ), SUMM_W), np.full(len(hum), h)])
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
        return res

    results = {"producción": evaluate(prod)}
    models = {}
    for h in HUM_WEIGHTS:
        for mode in MODES:
            name = f"{mode} h={h}"
            ts = time.time()
            models[name] = fit_model(mode, base_aug, summ, hum, h, prod, cache, ("all", h))
            results[name] = evaluate(models[name])
            print(f"  ajustada {name:24s} C={models[name]['C']} ({time.time() - ts:.0f} s)", flush=True)

    # --- CV del humanizado por fuente
    print("\nCV humanizado (5 pliegues por fuente)", flush=True)
    cvp = {name: np.zeros(len(hum)) for name in results}
    cvp["producción"] = predict(prod, hum)
    for k in range(NFOLD):
        ts = time.time()
        tr = [r for r in hum if r["fold"] != k]
        te_idx = [i for i, r in enumerate(hum) if r["fold"] == k]
        te = [hum[i] for i in te_idx]
        cv_cache = {}
        for h in HUM_WEIGHTS:
            for mode in MODES:
                m = fit_model(mode, base_aug, summ, tr, h, prod, cv_cache, (k, h))
                cvp[f"{mode} h={h}"][te_idx] = predict(m, te)
        print(f"  pliegue {k}: {len(tr)} train / {len(te)} test ({time.time() - ts:.0f} s)", flush=True)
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
        for h in HUM_WEIGHTS:
            for mode in MODES:
                m = fit_model(mode, base_g, summ, hum_g, h, prod_g, lc, (gen, h))
                results[f"{mode} h={h}"].setdefault("LOGO", {})[gen] = rate(predict(m, rows), 1)
        print(f"  fuera {gen:18s} (humanizado {len(hum_g)}) ({time.time() - ts:.0f} s)", flush=True)
    for res in results.values():
        res["LOGO media"] = float(np.mean([a / b for a, b in res["LOGO"].values()]))
        res["LOGO TOTAL"] = (sum(v[0] for v in res["LOGO"].values()), sum(v[1] for v in res["LOGO"].values()))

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
        }
    accepted = [n for n, c in checks.items() if all(c.values())]
    accepted.sort(key=lambda n: (-results[n]["int det humanizado (CV)"][0], results[n]["banco FP TOTAL"][0],
                                 results[n]["int FP resúmenes"][0]))
    winner = accepted[0] if accepted else None

    print("\n# Tabla (selección: CV humanizado interno + banco + LOGO + resúmenes internos + noticias dev; "
          "validación solo puerta; IC95 % Wilson)")
    show = ["int det humanizado (CV)", "banco FP TOTAL", "banco det TOTAL", "LOGO TOTAL", "int FP resúmenes",
            "val FP resúmenes (puerta)", "dev FP noticias cortas", "int det resúmenes IA"]
    for name, res in results.items():
        print(f"\n## {name}" + (f"  [C={models[name]['C']}]" if name in models else f"  [C={prod['C']}]"))
        for key in show:
            print(f"  {key:30s} {fmt(*res[key])}")
        print(f"  {'LOGO media':30s} {res['LOGO media']:.1%}  (" +
              " / ".join(f"{g.split('-')[0]} {a}/{bb}" for g, (a, bb) in res["LOGO"].items()) + ")")
        print(f"  {'banco AUROC':30s} {res['banco AUROC']:.4f}")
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
           "cv_pred": {k: v.tolist() for k, v in cvp.items()}}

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
            write_candidate(Path(args.write_candidate), winner, models[winner], base_aug, summ, hum, results)
    print(f"\nTiempo total: {time.time() - t0:.0f} s")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


def write_candidate(d, name, m, base_aug, summ, hum, results):
    import shutil
    d.mkdir(parents=True, exist_ok=True)
    mode, h = name.split(" h=")
    trained = {"samples": int(len(base_aug) + len(summ) + len(hum)), "baseV6Samples": int(len(base_aug)),
               "summariesBlock": {"rows": len(summ), "blockSampleWeight": SUMM_W},
               "humanizedBlock": {"rows": len(hum), "sources": len({r["meta"]["source_id"] for r in hum}),
                                  "humanizers": dict(Counter(f"{r['meta']['humanizer']}/{r['meta']['strategy']}"
                                                             for r in hum)),
                                  "blockSampleWeight": float(h)},
               "variant": name, "script": "scripts/calibration/es_siguiente_experiment.py",
               "rule": "fase-siguiente/regla.md 2026-12-19"}
    sc, lr = m["style"].scaler_, m["style"].lr_
    doc = model_document(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0],
                         version="2.4-experimento-humanizado-2026-12-19",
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
