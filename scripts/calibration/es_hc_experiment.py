#!/usr/bin/env python3
"""Fase humanizado/cortos: ¿hay mejora demostrable sobre V6 sin romper lo ganado?

Línea base: V6 reajustado con el mismo procedimiento de es_experiment.py (se
comprueba que reproduce el perfil instalado). Candidatos, todos con umbral 0,5:

  L   desplazamiento del intercept para textos cortos (sin reentrenar):
      z' = z − δ·clip((Lw − n)/(Lw − 40), 0, 1), n = palabras. δ y Lw se eligen en dev.
  R   REGISTRO «resumen académico»: V6 + resúmenes humanos de un pool de
      entrenamiento disjunto (otras tesis UCSM; SciELO Bolivia/Paraguay/Ecuador) +
      resúmenes de IA para esos mismos títulos. Hipótesis de señal medida ANTES de
      añadir datos: la estilometría de V6 ya ordena resumen humano frente a resumen IA
      (AUROC dev 0,86) pero nunca vio el género, así que el umbral cae mal.
  H   HUMANIZADO: V6 + reescrituras humanizadas de textos IA del entrenamiento
      (mismo grupo que su fuente). Hipótesis: los 139 rasgos existentes conservan
      señal residual tras humanizar que el ajuste no aprendió a usar.
  RH  R + H.

Regla de elección FIJADA ANTES de mirar test (solo dev):
  aceptable si, frente a V6 en dev,  FP noticias cortas ≤ V6 + 1 pp,
  FP en el banco V6 (calculado aparte) no sube, y detección LOGO media ≥ V6 − 3 pp;
  entre los aceptables, el de menor FP dev en resúmenes (R/L) o mayor detección dev
  de humanizado (H). Si ninguno es aceptable o la mejora dev es < 5 pp → sin candidato.
Después, y solo después, se reporta test (resúmenes test, IA corta test, humanizado
test) y el banco V6 completo con LOGO.

Uso: python -I es_hc_experiment.py <dir_heldout_v6> <dir_fase_hc> [--json salida]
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
from es_error_analysis import PROD, load_corpus  # noqa: E402
from es_features import split_words  # noqa: E402
from es_hc_eval import humanized_sets, load, short_sets  # noqa: E402
from es_v6 import V6  # noqa: E402

ALIA_GENS = X.ALIA_GENS


def rows_from(items, group_key=None):
    out = []
    for r in items:
        g = r["meta"].get(group_key) if group_key else None
        out.append({"group": g if g is not None else r["id"], "label": r["label"], "text": r["text"],
                    "meta": r["meta"], "origin": r["meta"].get("source_generator") or r["meta"].get("generator"),
                    "split": r.get("split")})
    X.prep(out)
    return out


def nwords(r):
    return len(split_words(r["text"]))


def shifted(model, rows, prod, delta, lw):
    p = X.predict(model, rows, prod)
    out = []
    for r, pi in zip(rows, p):
        if delta == 0:
            out.append(pi)
            continue
        pi = min(max(pi, 1e-12), 1 - 1e-12)
        z = math.log(pi / (1 - pi)) - delta * min(max((lw - nwords(r)) / (lw - 40), 0), 1)
        out.append(1 / (1 + math.exp(-z)))
    return out


def rate(rows, p, label):
    v = [pi for r, pi in zip(rows, p) if r["label"] == label]
    return int(sum(pi >= 0.5 for pi in v)), len(v)


def pct(k, n):
    return f"{k:3d}/{n:3d} = {k / n:6.1%}" if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heldout")
    ap.add_argument("fase")
    ap.add_argument("--json")
    ap.add_argument("--skip-logo", action="store_true")
    args = ap.parse_args()
    H, F = Path(args.heldout), Path(args.fase)
    prod = json.load(open(PROD))
    import random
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
    for rows in [corpus, news_a, alia_train] + list(bank_h.values()) + list(bank_a.values()):
        X.prep(rows)

    # conjuntos de la fase
    ss = short_sets(F, H)
    short = {k: rows_from(v) for k, v in ss.items()}
    hum = rows_from(humanized_sets(F), group_key="source_group")
    # pool de entrenamiento de registro (disjunto de dev/test)
    tr_h = load(F / "train_human_ucsm_resumenes.jsonl") + load(F / "train_human_scielo_resumenes.jsonl")
    tr_a = load(F / "train_ai_resumenes.jsonl")
    reg_train = rows_from(tr_h) + rows_from(tr_a, group_key="paired_with")
    hum_train = [r for r in hum if r["split"] == "train"]
    print(f"Pool registro: {len(tr_h)} resúmenes humanos + {len(tr_a)} de IA | humanizado: "
          f"train {len(hum_train)}, dev {sum(r['split'] == 'dev' for r in hum)}, test {sum(r['split'] == 'test' for r in hum)}")

    base_train = X.with_short(corpus + news_a + alia_train)
    v6 = X.fit(base_train, True, cw="balanced")
    # comprobación: el reajuste reproduce el perfil instalado
    inst = V6()
    allbank = [r for v in list(bank_h.values()) + list(bank_a.values()) for r in v]
    diff = max(abs(a - inst.prob(r["text"])) for a, r in zip(X.predict(v6, allbank, prod), allbank))
    print(f"Reajuste V6 frente al perfil instalado: máx |Δp| en el banco = {diff:.2e}")

    models = {"V6": v6}
    if reg_train:
        models["R"] = X.fit(X.with_short(corpus + news_a + alia_train + reg_train), True, cw="balanced")
    if hum_train:
        models["H"] = X.fit(X.with_short(corpus + news_a + alia_train + hum_train), True, cw="balanced")
    if reg_train and hum_train:
        models["RH"] = X.fit(X.with_short(corpus + news_a + alia_train + reg_train + hum_train), True, cw="balanced")

    def evaluate(model, delta=0.0, lw=200):
        res = {}
        ph, pa = [], []
        for name, rows in bank_h.items():
            p = shifted(model, rows, prod, delta, lw)
            res[f"banco FP {name}"] = rate(rows, p, 0)
            ph += p
        for name, rows in bank_a.items():
            p = shifted(model, rows, prod, delta, lw)
            res[f"banco det {name}"] = rate(rows, p, 1)
            pa += p
        res["banco FP TOTAL"] = (sum(x >= 0.5 for x in ph), len(ph))
        res["banco det TOTAL"] = (sum(x >= 0.5 for x in pa), len(pa))
        res["banco AUROC"] = roc_auc_score([0] * len(ph) + [1] * len(pa), ph + pa)
        for split in ("dev", "test"):
            abs_h, abs_a = [], []
            for name, rows in short.items():
                rs = [r for r in rows if r["split"] == split]
                if not rs:
                    continue
                p = shifted(model, rs, prod, delta, lw)
                lab = rs[0]["label"]
                res[f"{split} {'det' if lab else 'FP'} {name}"] = rate(rs, p, lab)
                if name.startswith("humano: resúmenes"):
                    abs_h += p
                if name.startswith("IA: resúmenes"):
                    abs_a += p
                if name.startswith("humano: resúmenes"):
                    for b, lo, hi in (("<100", 0, 99), ("100-139", 100, 139), ("140-200", 140, 10**6)):
                        sub = [(r, pi) for r, pi in zip(rs, p) if lo <= nwords(r) <= hi]
                        key = f"{split} FP resúmenes humanos {b}"
                        k0, n0 = res.get(key, (0, 0))
                        res[key] = (k0 + sum(pi >= 0.5 for _, pi in sub), n0 + len(sub))
            if abs_h and abs_a:
                res[f"{split} AUROC resumen humano vs IA"] = roc_auc_score([0] * len(abs_h) + [1] * len(abs_a), abs_h + abs_a)
            hs = [r for r in hum if r["split"] == (split if split == "test" else "dev")]
            if hs:
                p = shifted(model, hs, prod, delta, lw)
                res[f"{split} det humanizado TOTAL"] = rate(hs, p, 1)
                cells = defaultdict(list)
                for r, pi in zip(hs, p):
                    cells[(r["meta"]["humanizer"], r["meta"]["strategy"])].append(pi)
                for (h, s), v in sorted(cells.items()):
                    res[f"{split} det humanizado {h}/{s}"] = (sum(x >= 0.5 for x in v), len(v))
        return res

    results = {}
    for name, m in models.items():
        results[name] = evaluate(m)
    # L: rejilla en dev sobre V6
    grid = {}
    for lw in (150, 200, 250):
        for delta in (0.5, 1.0, 1.5, 2.0, 3.0):
            grid[(delta, lw)] = evaluate(v6, delta, lw)
    results["L(rejilla)"] = {f"δ={d} Lw={lw}": r for (d, lw), r in grid.items()}

    if not args.skip_logo:
        for name in models:
            extra = {"V6": [], "R": reg_train, "H": hum_train, "RH": reg_train + hum_train}[name]
            logo = {}
            for gen in ALIA_GENS:
                tr = corpus + news_a + [r for r in alia_train if r["origin"] != gen] + \
                    [r for r in extra if r.get("origin") != gen]
                m = X.fit(X.with_short(tr), True, cw="balanced")
                rows = bank_a[f"ALIA {gen}"]
                logo[gen] = rate(rows, X.predict(m, rows, prod), 1)
                hh = [r for v in bank_h.values() for r in v]
                logo[gen + " FP"] = rate(hh, X.predict(m, hh, prod), 0)
            results[name]["LOGO"] = logo

    def show(name, res):
        print(f"\n## {name}")
        for k, v in res.items():
            if isinstance(v, tuple):
                print(f"  {k:52s} {pct(*v)}")
            elif isinstance(v, float):
                print(f"  {k:52s} {v:.4f}")
            elif isinstance(v, dict):
                print(f"  {k}: " + "; ".join(f"{g} {pct(*x)}" for g, x in v.items()))

    for name in models:
        show(name, results[name])
    print("\n## L: rejilla (solo dev + banco)")
    for key, r in results["L(rejilla)"].items():
        dev_fp = [r[k] for k in r if k.startswith("dev FP humano: resúmenes")]
        dev_det = [r[k] for k in r if k.startswith("dev det IA")]
        fk = sum(a for a, _ in dev_fp), sum(b for _, b in dev_fp)
        dk = sum(a for a, _ in dev_det), sum(b for _, b in dev_det)
        print(f"  {key:14s} dev FP resúmenes {pct(*fk)} | dev FP noticias cortas {pct(*r['dev FP humano: noticias FakeDeS cortas'])}"
              f" | dev det IA corta {pct(*dk)} | banco FP {pct(*r['banco FP TOTAL'])} det {pct(*r['banco det TOTAL'])}")
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else list(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
