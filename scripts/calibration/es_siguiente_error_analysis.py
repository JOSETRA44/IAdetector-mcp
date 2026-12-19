#!/usr/bin/env python3
"""Fase «siguiente límite» (2026-12-19): análisis de errores del perfil español INSTALADO.

Mide con los JSON de src/ (producción = V6 + completo w=0,5) dónde fallan:
  (a) el texto humanizado, y
  (b) los resúmenes académicos humanos (FP residual),
usando SOLO conjuntos que producción nunca vio y que NO son la validación de resúmenes
(320) ni el test de 189 ni el humanizado de test (290):

  * Resúmenes internos (nunca vistos por producción): dev de la fase hc (SciELO chl/col/arg
    56 + UCSM dev 53) y pool de registro (UCSM 150 + SciELO bol/pry/ecu 36) = 295 humanos;
    resúmenes IA de dev (46) + pool (96) = 142.
  * Humanizado interno: hum_train_* (160 reescrituras de textos IA del ENTRENAMIENTO de V6),
    emparejadas con su texto fuente (corpus 2.1 / ALIA-train).
  * Referencias humanas: noticias cortas dev (94).

Uso: python -I es_siguiente_error_analysis.py <heldout_v6> <fase_hc_heldout> [--json out.json]
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_error_analysis import load_corpus  # noqa: E402
from es_features import SIGNALS, split_words  # noqa: E402
from es_hc_eval import humanized_sets, short_sets  # noqa: E402
from es_stylometry import FEATURE_NAMES, MIN_WORDS  # noqa: E402
from es_v6 import STYLE, WEIGHTS  # noqa: E402

W = json.load(open(WEIGHTS, encoding="utf-8"))
S = json.load(open(STYLE, encoding="utf-8"))
NAMES = SIGNALS + ["es-stylometry"]
WV = np.array([W["weights"][n] for n in NAMES])
MEAN, SCALE, COEF = (np.array(S[k]) for k in ("mean", "scale", "coef"))


def score(r):
    """Descompone el logit del perfil instalado."""
    x = np.array(r["style"])
    zc = COEF * (x - MEAN) / SCALE
    has_style = r["feats"]["_words"] >= S["minWords"]
    ps = 1 / (1 + math.exp(-(S["intercept"] + zc.sum()))) if has_style else 0.5
    vals = np.array(r["base"] + [ps])
    contrib = WV * vals
    z = W["intercept"] + contrib.sum()
    r["p"] = 1 / (1 + math.exp(-z))
    r["p_style"] = ps
    r["contrib"] = dict(zip(NAMES, contrib))
    r["zc"] = zc if has_style else np.zeros_like(zc)
    r["words"] = r["feats"]["_words"]
    r["sents"] = r["feats"]["_sentences"]
    r["burst_has"] = r["feats"]["burstiness"][1]
    return r


def q(a, ps=(10, 25, 50, 75, 90)):
    a = np.asarray(a)
    return " ".join(f"p{p}={np.percentile(a, p):.2f}" for p in ps) if len(a) else "-"


def cnt(rows, cond):
    k = sum(1 for r in rows if cond(r))
    return f"{k}/{len(rows)} = {k / len(rows):.1%}" if rows else "-"


def section(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def contrib_table(groups):
    """Media de contribución al logit por señal en cada grupo."""
    print(f"  {'señal':22s}" + "".join(f"{g:>16s}" for g in groups))
    for n in NAMES:
        if W["weights"][n] == 0:
            continue
        print(f"  {n:22s}" + "".join(f"{np.mean([r['contrib'][n] for r in rows]):16.2f}" for rows in groups.values()))
    print(f"  {'p_style media':22s}" + "".join(f"{np.mean([r['p_style'] for r in rows]):16.2f}" for rows in groups.values()))
    print(f"  {'burstiness sin datos':22s}" + "".join(f"{np.mean([1 - r['burst_has'] for r in rows]):16.1%}" for rows in groups.values()))
    print(f"  {'palabras mediana':22s}" + "".join(f"{np.median([r['words'] for r in rows]):16.0f}" for rows in groups.values()))
    print(f"  {'oraciones mediana':22s}" + "".join(f"{np.median([r['sents'] for r in rows]):16.0f}" for rows in groups.values()))


def top_features(a_rows, b_rows, k=12, label=("A", "B")):
    """Rasgos estilométricos cuya contribución media (coef·z) más separa A de B."""
    za = np.mean([r["zc"] for r in a_rows], axis=0)
    zb = np.mean([r["zc"] for r in b_rows], axis=0)
    d = za - zb
    order = np.argsort(-np.abs(d))[:k]
    print(f"  {'rasgo':34s} {'contrib ' + label[0]:>14s} {'contrib ' + label[1]:>14s} {'Δ':>8s}")
    for i in order:
        print(f"  {FEATURE_NAMES[i]:34s} {za[i]:14.3f} {zb[i]:14.3f} {d[i]:8.3f}")
    return [(FEATURE_NAMES[i], float(za[i]), float(zb[i])) for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout")
    ap.add_argument("fase_hc")
    ap.add_argument("--json")
    a = ap.parse_args()
    H, F = Path(a.heldout), Path(a.fase_hc)
    out = {}

    ss = short_sets(F, H)
    rh = [r for k in ("humano: resúmenes SciELO", "humano: resúmenes tesis UCSM") for r in ss[k] if r["split"] == "dev"]
    ra = [r for r in ss["IA: resúmenes (mismo título)"] if r["split"] == "dev"]
    pool_h = X.load(F / "train_human_ucsm_resumenes.jsonl") + X.load(F / "train_human_scielo_resumenes.jsonl")
    pool_a = X.load(F / "train_ai_resumenes.jsonl")
    for r in rh:
        r["src"] = "scielo-dev" if r["id"].startswith("scielo-abs:") else "ucsm-dev"
    for r in pool_h:
        r["src"] = "scielo-pool" if "scielo" in r["group"] else "ucsm-pool"
        r["meta"] = r.get("meta", {})
    news = ss["humano: noticias FakeDeS cortas"]
    for r in news:
        r["src"] = "noticias-dev"
    RH = rh + pool_h
    RA = ra + pool_a
    hum = [r for r in humanized_sets(F) if r["split"] in ("train", "dev")]
    corpus = load_corpus()
    alia_train = X.load(H / "train_alia.jsonl", origin_key="generator")
    for rows in (RH, RA, news, hum, corpus, alia_train):
        X.prep(rows)
        for r in rows:
            score(r)

    # ------------------------------------------------------------------ (b) resúmenes
    section("(b) RESÚMENES HUMANOS INTERNOS (295, nunca vistos por producción)")
    fp = [r for r in RH if r["p"] >= 0.5]
    tn = [r for r in RH if r["p"] < 0.5]
    det = [r for r in RA if r["p"] >= 0.5]
    print(f"FP total {cnt(RH, lambda r: r['p'] >= 0.5)} | detección resúmenes IA {cnt(RA, lambda r: r['p'] >= 0.5)}")
    auc = roc_auc_score([0] * len(RH) + [1] * len(RA), [r["p"] for r in RH + RA])
    print(f"AUROC resumen humano vs IA (interno): {auc:.4f}")
    out["b_fp"] = [len(fp), len(RH)]
    out["b_det"] = [len(det), len(RA)]
    out["b_auc"] = auc
    by = defaultdict(list)
    for r in RH:
        by["fuente " + r["src"]].append(r)
        w = r["words"]
        by["banda " + ("060-099" if w < 100 else "100-139" if w < 140 else "140-200" if w <= 200 else "201+")].append(r)
        by["estructurado" if r["meta"].get("structured") else "no estructurado"].append(r)
        by["burstiness " + ("CON datos (≥5 oraciones)" if r["burst_has"] else "SIN datos (<5 oraciones)")].append(r)
    print("\nFP por segmento:")
    out["b_seg"] = {}
    for k in sorted(by):
        print(f"  {k:40s} {cnt(by[k], lambda r: r['p'] >= 0.5)}")
        out["b_seg"][k] = [sum(r["p"] >= 0.5 for r in by[k]), len(by[k])]
    ai_by = defaultdict(list)
    for r in RA:
        ai_by["burstiness " + ("CON datos" if r["burst_has"] else "SIN datos")].append(r)
    print("Detección IA por burstiness:")
    for k in sorted(ai_by):
        print(f"  {k:40s} {cnt(ai_by[k], lambda r: r['p'] >= 0.5)}")
    print("\nDistribución de p:")
    print(f"  humanos  {q([r['p'] for r in RH])}")
    print(f"  FP       {q([r['p'] for r in fp])}")
    print(f"  IA       {q([r['p'] for r in RA])}")
    near = sum(1 for r in fp if r["p"] < 0.6)
    print(f"  FP cerca del umbral (0,5–0,6): {near}/{len(fp)}; FP con p ≥ 0,8: {sum(1 for r in fp if r['p'] >= 0.8)}/{len(fp)}")
    print("\nContribución media al logit (intercepto " f"{W['intercept']:.2f}):")
    contrib_table({"FP humano": fp, "TN humano": tn, "IA resumen": RA, "noticias dev": news})
    print("\n¿Qué separa FP de TN en la estilometría? (coef·z medio)")
    out["b_feat_fp_tn"] = top_features(fp, tn, label=("FP", "TN"))
    print("\n¿En qué se parecen FP e IA? (rasgos donde FP está más cerca de IA que de TN)")
    za = np.mean([r["zc"] for r in fp], axis=0)
    zt = np.mean([r["zc"] for r in tn], axis=0)
    zi = np.mean([r["zc"] for r in RA], axis=0)
    sim = (zt - za) * np.sign(zt - zi)  # FP desplazado desde TN hacia IA
    for i in np.argsort(-sim)[:10]:
        print(f"  {FEATURE_NAMES[i]:34s} TN {zt[i]:7.3f}  FP {za[i]:7.3f}  IA {zi[i]:7.3f}")
    # contrafactual: ¿cuántos FP dejan de serlo si burstiness sin datos aportara 0 (señal ausente)?
    wb = W["weights"]["burstiness"]
    cf = [r for r in fp if not r["burst_has"] and r["p"] >= 0.5
          and 1 / (1 + math.exp(-(math.log(r["p"] / (1 - r["p"])) - wb * 0.5))) < 0.5]
    print(f"\nFP SIN datos de burstiness: {sum(1 for r in fp if not r['burst_has'])}/{len(fp)} "
          f"(base TN: {sum(1 for r in tn if not r['burst_has'])}/{len(tn)})")
    print(f"  diagnóstico (no es una variante): con burstiness ausente → 0 en vez de 0,5·{wb:.2f}, "
          f"saldrían de FP {len(cf)}/{len(fp)}; también bajaría la IA sin datos "
          f"({sum(1 for r in RA if not r['burst_has'])}/{len(RA)} resúmenes IA sin datos)")

    # ------------------------------------------------------------------ (a) humanizado
    section("(a) HUMANIZADO INTERNO (160 reescrituras de textos IA de ENTRENAMIENTO V6)")
    src_index = {}
    for r in corpus:
        if r["label"] == 1:
            src_index[f"c21:{r['origin']}:{r['group']}"] = r
    for r in alia_train:
        src_index[r["group"]] = r
    paired = [(h, src_index.get(h["meta"]["source_id"])) for h in hum]
    miss_src = sum(1 for _, s in paired if s is None)
    print(f"Fuentes encontradas: {len(paired) - miss_src}/{len(paired)} (ids de ejemplo: "
          f"{[h['meta']['source_id'] for h, s in paired if s is None][:3]})")
    paired = [(h, s) for h, s in paired if s is not None]
    print(f"Detección humanizado interno {cnt(hum, lambda r: r['p'] >= 0.5)}")
    srcs = {id(s): s for _, s in paired}
    print(f"Detección de sus fuentes (vistas en entrenamiento) {cnt(list(srcs.values()), lambda r: r['p'] >= 0.5)}")
    out["a_det"] = [sum(r["p"] >= 0.5 for r in hum), len(hum)]
    cells = defaultdict(list)
    for r in hum:
        cells[f"{r['meta']['humanizer']}/{r['meta']['strategy']}"].append(r)
        cells[f"fuente {r['meta']['source_generator']}"].append(r)
    for k in sorted(cells):
        print(f"  {k:30s} {cnt(cells[k], lambda r: r['p'] >= 0.5)}   p mediana {np.median([r['p'] for r in cells[k]]):.2f}")
    miss = [r for r in hum if r["p"] < 0.5]
    hit = [r for r in hum if r["p"] >= 0.5]
    print("\nDistribución de p:")
    print(f"  humanizado  {q([r['p'] for r in hum])}")
    print(f"  fallos      {q([r['p'] for r in miss])}")
    print(f"  fuentes     {q([r['p'] for r in srcs.values()])}")
    print(f"  resúmenes humanos internos {q([r['p'] for r in RH])}")
    print(f"  noticias dev {q([r['p'] for r in news])}")
    for t in (0.4, 0.3, 0.2):
        kh = sum(1 for r in hum if r["p"] >= t)
        kr = sum(1 for r in RH if r["p"] >= t)
        kn = sum(1 for r in news if r["p"] >= t)
        print(f"  umbral {t:.1f}: humanizado {kh}/{len(hum)} = {kh / len(hum):.1%} | FP resúmenes int "
              f"{kr}/{len(RH)} = {kr / len(RH):.1%} | FP noticias {kn}/{len(news)}")
    print(f"  fallos cerca del umbral (0,4–0,5): {sum(1 for r in miss if r['p'] >= 0.4)}/{len(miss)}; "
          f"lejos (<0,2): {sum(1 for r in miss if r['p'] < 0.2)}/{len(miss)}")
    print("\nContribución media al logit:")
    contrib_table({"fuente": list(srcs.values()), "humaniz. det": hit, "humaniz. fallo": miss,
                   "resumen hum int": RH, "noticias dev": news})
    print("\nRasgos que más cambian fuente → humanizado fallido (coef·z medio):")
    miss_src_rows = [s for h, s in paired if h["p"] < 0.5]
    miss_rows = [h for h, s in paired if h["p"] < 0.5]
    out["a_feat_shift"] = top_features(miss_rows, miss_src_rows, k=15, label=("fallo", "fuente"))
    print("\nRasgos que SIGUEN apuntando a IA en los fallos (contrib > 0 y > humanos de referencia):")
    zm = np.mean([r["zc"] for r in miss_rows], axis=0)
    zref = np.mean([r["zc"] for r in RH + news], axis=0)
    zs = np.mean([r["zc"] for r in miss_src_rows], axis=0)
    keep = np.argsort(-(zm - zref))[:12]
    print(f"  {'rasgo':34s} {'fuente':>8s} {'fallo':>8s} {'humanos ref':>12s}")
    for i in keep:
        print(f"  {FEATURE_NAMES[i]:34s} {zs[i]:8.3f} {zm[i]:8.3f} {zref[i]:12.3f}")
    # cuánto del logit estilométrico se pierde: fuente vs humanizado
    dz = [(h["p_style"], s["p_style"]) for h, s in paired]
    print(f"\np_style: fuente mediana {np.median([b for _, b in dz]):.2f} → humanizado mediana "
          f"{np.median([a for a, _ in dz]):.2f}; humanizado con p_style<0,5: "
          f"{sum(1 for a, _ in dz if a < 0.5)}/{len(dz)}")
    # separabilidad máxima con el modelo actual: humanizado vs humanos internos
    auc_h = roc_auc_score([0] * len(RH + news) + [1] * len(hum), [r["p"] for r in RH + news + hum])
    print(f"AUROC humanizado interno vs humanos de referencia (resúmenes int + noticias): {auc_h:.4f}")
    out["a_auc_vs_ref"] = auc_h

    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
