#!/usr/bin/env python3
"""Diagnóstico de la fase «registro» (fuera de la regla: NO elige nada ni escribe candidatos).

Modelos completos (sin CV ni LOGO), los mismos del contexto completo de es_registro_experiment.py.
Preguntas:
  A. ¿El enrutador separa registros o fuentes? Tasa enrutada a informal por fuente y su p_style.
  B. Enrutado ORÁCULO (registro por la fuente, no por el texto): formal → producción, informal →
     P_I. ¿Rompe el compromiso si el enrutado fuese perfecto? ¿Y el humanizado, que es de fuente
     formal pero estilo coloquial?
  C. Barrido descriptivo del umbral τ del enrutado duro (0,5 / 0,7 / 0,9 / 0,97): cuántos humanos
     formales se enrutan a informal frente a cuántos humanizados, y el FP/detección resultante.
     Solo describe la frontera; τ = 0,5 es el fijado en la regla y no se cambia.

Uso: python -I es_registro_diag.py <heldout_v6> <fase_hc_heldout> <corpus_res> <ai_res> <informal> <informal_ia>
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import load_corpus  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_informal_ia_experiment import fit_model, fold_of  # noqa: E402
from es_pesos_experiment import load_block, predict, rate  # noqa: E402
from es_registro_experiment import PI_GRID, fit_router, route  # noqa: E402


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
    alia_eval = X.load(H / "ai_alia.jsonl", origin_key="generator")
    f3 = X.load(X.DATA / "es_eval.jsonl", default_origin="f3")
    news_dev = X.load(H / "human_fakedes_cortos.jsonl", default_origin="short")
    bank_h = {"Gutenberg": [r for r in f3 if r["label"] == 0], "FakeDeS B": news_b,
              "SciELO Perú": X.load(H / "human_scielo_pe.jsonl"), "Tesis UCSM": X.load(H / "human_ucsm_tesis.jsonl")}
    bank_a = {"Muse Spark": [r for r in f3 if r["label"] == 1]}
    for gen in X.ALIA_GENS:
        bank_a[f"ALIA {gen}"] = [r for r in alia_eval if r["origin"] == gen]
    for rows in [corpus, news_a, alia_train, news_dev] + list(bank_h.values()) + list(bank_a.values()):
        X.prep(rows)
    hum_s, ai_s = load_block(sys.argv[3], sys.argv[4])
    X.prep(hum_s)
    X.prep(ai_s)
    summ = [r for r in hum_s + ai_s if r["split"] == "train"]
    val_h = [r for r in hum_s if r["split"] == "validacion"]
    ss = short_sets(F, H)
    RH = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k] if r["split"] == "dev"]
    RH += X.load(F / "train_human_ucsm_resumenes.jsonl") + X.load(F / "train_human_scielo_resumenes.jsonl")
    X.prep(RH)
    src_group = {f"c21:{r['origin']}:{r['group']}": r["group"] for r in corpus if r["label"] == 1}
    src_group.update({r["group"]: r["group"] for r in alia_train})
    hum = []
    for r in humanized_sets(F):
        if r["split"] in ("train", "dev"):
            sid = r["meta"]["source_id"]
            hum.append({"group": src_group[sid], "label": 1, "text": r["text"], "meta": r["meta"],
                        "origin": "humanizado", "fold": fold_of(sid)})
    X.prep(hum)
    INF_T, INF_V, INF_VA = [], [], []
    for path, key, lab in ((sys.argv[5], "human_answers", 0), (sys.argv[6], "chatgpt_answers", 1)):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                raw = json.loads(line)
                m = raw["meta"]
                r = {"group": "wikidisc:" + m["base_page"], "label": lab, "text": raw[key][0], "meta": m}
                if m["split"] == "train":
                    INF_T.append(r)
                else:
                    (INF_V if lab == 0 else INF_VA).append(r)
    for rows in (INF_T, INF_V, INF_VA):
        X.prep(rows)

    base_aug = X.with_short(corpus + news_a + alia_train)
    prod = fit_model("completo", base_aug, summ, [], 0.0, None, {}, ("prod",))
    router = fit_router(base_aug + summ, INF_T)
    PI = {hi: fit_model("completo", base_aug, summ, hum, hi[0], None, {}, ("PI",) + hi, INF_T, hi[1])
          for hi in PI_GRID}

    allh = [r for v in bank_h.values() for r in v]
    alla = [r for v in bank_a.values() for r in v]
    formal_h = {**{f"banco {k}": v for k, v in bank_h.items()}, "resúmenes int": RH, "val. resúmenes": val_h,
                "noticias dev": news_dev}

    print("# A. Enrutador completo: tasa s ≥ 0,5 y s media por fuente")
    for name, rows in list(formal_h.items()) + [(f"banco IA {k}", v) for k, v in bank_a.items()] + \
            [("humanizado", hum), ("inf val H", INF_V), ("inf val IA", INF_VA)]:
        s = route(router, rows)
        print(f"  {name:26s} enrutados inf {int(np.sum(s >= 0.5)):4d}/{len(s):4d} = {np.mean(s >= 0.5):6.1%} | "
              f"s media {np.mean(s):.3f} | mediana {np.median(s):.3f}")
    from es_stylometry import FEATURE_NAMES
    sc, lr = router["pipe"].scaler_, router["pipe"].lr_
    order = np.argsort(lr.coef_[0])
    print("  rasgos más «informales» (coef. estandarizado): " +
          ", ".join(f"{FEATURE_NAMES[j]} {lr.coef_[0][j]:+.2f}" for j in order[::-1][:10]))
    print("  rasgos más «formales»: " + ", ".join(f"{FEATURE_NAMES[j]} {lr.coef_[0][j]:+.2f}" for j in order[:10]))

    print("\n# B. Enrutado ORÁCULO por fuente (formal → producción, informal → P_I)")
    for hi, pim in PI.items():
        fp_bank = rate(predict(prod, allh), 0)
        print(f"  P_I h={hi[0]} i={hi[1]}: banco FP {fp_bank[0]}/{fp_bank[1]} (= producción) | "
              f"inf val FP {rate(predict(pim, INF_V), 0)} | inf val det IA {rate(predict(pim, INF_VA), 1)} | "
              f"humanizado (en muestra) → producción {rate(predict(prod, hum), 1)} / → P_I {rate(predict(pim, hum), 1)}")
        print(f"     P_I aplicado a TODO lo formal: banco FP {rate(predict(pim, allh), 0)} det {rate(predict(pim, alla), 1)}"
              f" | res. int FP {rate(predict(pim, RH), 0)} | val res. FP {rate(predict(pim, val_h), 0)} | "
              f"noticias dev FP {rate(predict(pim, news_dev), 0)}")

    print("\n# C. Barrido descriptivo de τ (enrutado duro), en muestra para el humanizado")
    s_h, s_a, s_hum = route(router, allh), route(router, alla), route(router, hum)
    s_rh, s_vh, s_nd = route(router, RH), route(router, val_h), route(router, news_dev)
    s_iv, s_iva = route(router, INF_V), route(router, INF_VA)
    for hi, pim in PI.items():
        pf = {k: predict(prod, v) for k, v in (("h", allh), ("a", alla), ("hum", hum), ("rh", RH), ("vh", val_h),
                                                ("nd", news_dev), ("iv", INF_V), ("iva", INF_VA))}
        pi = {k: predict(pim, v) for k, v in (("h", allh), ("a", alla), ("hum", hum), ("rh", RH), ("vh", val_h),
                                               ("nd", news_dev), ("iv", INF_V), ("iva", INF_VA))}
        for tau in (0.5, 0.7, 0.9, 0.97):
            def mix(k, s):
                return np.where(s >= tau, pi[k], pf[k])
            print(f"  h={hi[0]} i={hi[1]} τ={tau}: banco H enrutados {int(np.sum(s_h >= tau))}/{len(s_h)} → FP "
                  f"{rate(mix('h', s_h), 0)[0]} | det {rate(mix('a', s_a), 1)[0]} | humanizado enrutados "
                  f"{int(np.sum(s_hum >= tau))}/{len(s_hum)} → det {rate(mix('hum', s_hum), 1)[0]} | res. int FP "
                  f"{rate(mix('rh', s_rh), 0)[0]} | val res. FP {rate(mix('vh', s_vh), 0)[0]} | noticias FP "
                  f"{rate(mix('nd', s_nd), 0)[0]} | inf val FP {rate(mix('iv', s_iv), 0)[0]} det IA "
                  f"{rate(mix('iva', s_iva), 1)[0]}/{len(s_iva)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
