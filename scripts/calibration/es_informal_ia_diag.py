#!/usr/bin/env python3
"""Diagnóstico de la fase informal-ia (fuera de la regla, NO elige nada ni escribe candidatos).

Deriva de es_informal_diag.py. Ablación con modelos completos (sin CV ni LOGO): producción |
+informal humano solo i=1 (fase anterior) | +informal EMPAREJADO i=0,5 / i=1 (sin humanizado) |
+solo IA informal i=1 (sin humanos informales) | +humanizado h=1 | completo h=1 i=0,5 emparejado.
Rasgos: Δ contribución en resúmenes humanos internos, producción → +emparejado i=1.
Uso: python -I es_informal_ia_diag.py <heldout_v6> <fase_hc_heldout> <corpus_res> <ai_res> <informal> <informal_ia>

--- (docstring original) ---

Pregunta: ¿por qué todas las variantes suben el FP formal (banco, resúmenes) aunque bajen el
FP informal? Ablación con modelos completos (sin CV ni LOGO):
  producción | +informal i=0,5 | +informal i=1,0 (sin humanizado) | +humanizado h=1 (sin informal)
  | completo h=1 i=0,5 (variante de la rejilla)
Para cada uno: FP por fuente del banco, resúmenes internos, validación de resúmenes,
validación informal y p_style media de los humanos formales. Además, rasgos estilométricos
cuya contribución al logit en los resúmenes humanos internos sube más de producción a
«+informal i=1,0» (Δ coef·x estandarizado, media).

Uso: python -I es_informal_diag.py <heldout_v6> <fase_hc_heldout> <corpus_res.jsonl> <ai_res.jsonl> <informal.jsonl>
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
from es_informal_experiment import fit_model, fold_of  # noqa: E402
from es_pesos_experiment import load_block, predict, rate, style_pred  # noqa: E402
from es_stylometry import FEATURE_NAMES  # noqa: E402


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
    bank = {"Gutenberg": [r for r in f3 if r["label"] == 0], "FakeDeS B": news_b,
            "SciELO Perú": X.load(H / "human_scielo_pe.jsonl"), "Tesis UCSM": X.load(H / "human_ucsm_tesis.jsonl")}
    hs, ai = load_block(sys.argv[3], sys.argv[4])
    summ = [r for r in hs + ai if r["split"] == "train"]
    val_h = [r for r in hs if r["split"] == "validacion"]
    ss = short_sets(F, H)
    RH = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k] if r["split"] == "dev"]
    RH += X.load(F / "train_human_ucsm_resumenes.jsonl") + X.load(F / "train_human_scielo_resumenes.jsonl")
    src_group = {f"c21:{r['origin']}:{r['group']}": r["group"] for r in corpus if r["label"] == 1}
    src_group.update({r["group"]: r["group"] for r in alia_train})
    hum = [{"group": src_group[r["meta"]["source_id"]], "label": 1, "text": r["text"], "meta": r["meta"]}
           for r in humanized_sets(F) if r["split"] in ("train", "dev")]
    inf_t, inf_v = [], []
    for line in open(sys.argv[5], encoding="utf-8"):
        raw = json.loads(line)
        m = raw["meta"]
        r = {"group": "wikidisc:" + m["base_page"], "label": 0, "text": raw["human_answers"][0], "meta": m,
             "fold": fold_of(m["base_page"])}
        (inf_t if m["split"] == "train" else inf_v).append(r)
    ia_t, ia_v = [], []
    for line in open(sys.argv[6], encoding="utf-8"):
        raw = json.loads(line)
        m = raw["meta"]
        r = {"group": "wikidisc:" + m["base_page"], "label": 1, "text": raw["chatgpt_answers"][0], "meta": m,
             "fold": fold_of(m["base_page"])}
        (ia_t if m["split"] == "train" else ia_v).append(r)
    for rows in [corpus, news_a, alia_train, hs, ai, RH, hum, inf_t, inf_v, ia_t, ia_v] + list(bank.values()):
        X.prep(rows)
    base = X.with_short(corpus + news_a + alia_train)
    cache = {}
    prod = fit_model("completo", base, summ, [], 0.0, None, cache, ("prod",))
    pair = inf_t + ia_t
    models = {"producción": prod,
              "+informal humano solo i=1,0": fit_model("completo", base, summ, [], 0.0, prod, cache, ("ih", 1.0), inf_t, 1.0),
              "+informal emparejado i=0,5": fit_model("completo", base, summ, [], 0.0, prod, cache, ("i", 0.5), pair, 0.5),
              "+informal emparejado i=1,0": fit_model("completo", base, summ, [], 0.0, prod, cache, ("i", 1.0), pair, 1.0),
              "+solo IA informal i=1,0": fit_model("completo", base, summ, [], 0.0, prod, cache, ("ia", 1.0), ia_t, 1.0),
              "+humanizado h=1": fit_model("completo", base, summ, hum, 1.0, prod, cache, ("h", 1.0)),
              "completo h=1 i=0,5 (emparejado)": fit_model("completo", base, summ, hum, 1.0, prod, cache, ("hi",), pair, 0.5)}
    allb = [r for v in bank.values() for r in v]
    print("Ablación (modelos completos; diagnóstico, no elige):")
    for name, m in models.items():
        pb = predict(m, allb)
        parts, i = [], 0
        for k, v in bank.items():
            parts.append(f"{k} {rate(pb[i:i + len(v)], 0)[0]}/{len(v)}")
            i += len(v)
        ps = style_pred(m["style"], RH)
        print(f"\n## {name}\n  banco FP {rate(pb, 0)[0]}/{len(pb)} ({'; '.join(parts)})\n"
              f"  resúmenes int FP {rate(predict(m, RH), 0)[0]}/{len(RH)} | validación resúmenes FP "
              f"{rate(predict(m, val_h), 0)[0]}/{len(val_h)} | informal val FP {rate(predict(m, inf_v), 0)[0]}/"
              f"{len(inf_v)} | IA informal val det {rate(predict(m, ia_v), 1)[0]}/{len(ia_v)} | humanizado (en muestra si lo vio) {rate(predict(m, hum), 1)[0]}/{len(hum)}\n"
              f"  p_style media: resúmenes int humanos {ps.mean():.3f}; noticias FakeDeS B "
              f"{style_pred(m['style'], bank['FakeDeS B']).mean():.3f}; informal val "
              f"{style_pred(m['style'], inf_v).mean():.3f}\n"
              f"  pesos ensemble: int {m['int']:.3f}, coef {np.round(m['coef'], 3).tolist()}")

    def contrib(m, rows):
        x = np.array([r["style"] for r in rows])
        z = m["style"].scaler_.transform(x)
        return z * m["style"].lr_.coef_[0]
    d = contrib(models["+informal emparejado i=1,0"], RH).mean(0) - contrib(prod, RH).mean(0)
    zi = models["+informal emparejado i=1,0"]["style"].scaler_.transform(np.array([r["style"] for r in inf_t])).mean(0)
    zr = models["+informal emparejado i=1,0"]["style"].scaler_.transform(np.array([r["style"] for r in RH])).mean(0)
    order = np.argsort(-d)
    print("\nRasgos que más suben la contribución estilométrica (hacia IA) en resúmenes humanos internos, "
          "producción → +informal emparejado i=1,0 (Δ media coef·z; z medio informal humano train / resúmenes int):")
    for j in order[:10]:
        print(f"  {FEATURE_NAMES[j]:22s} Δ {d[j]:+.3f}   z informal {zi[j]:+.2f}  z resúmenes {zr[j]:+.2f}")
    print(f"  suma de Δ en todos los rasgos: {d.sum():+.3f}")


if __name__ == "__main__":
    main()
