#!/usr/bin/env python3
"""Empaqueta el perfil de enrutado de registro (fase noticias, tres-clases mezcla-suave) para el motor.

1. Lee los parámetros crudos que escribió es_noticias_experiment.py (--write-candidate, staging
   fuera del repo) y escribe src/IAdetector.Infrastructure/Ensemble/RegisterRoutingEs.json con el
   contrato que lee RegisterRoutedEnsembleScorer (solo números y nombres, sin texto). Adoptado en
   v1.3.0 (decisión de Rosy, 2026-12-23); antes vivía en scripts/calibration/candidato_noticias/.
2. Comprueba que el JSON exportado reproduce el experimento: re-puntúa el banco V6 con el candidato
   leído del JSON (enrutador + P_I) y producción instalada, y exige FP 8/393 y det 126/138.
3. Escribe el fixture de paridad tests/Fixtures/es-register-routing-parity.json con los textos
   del fixture ya commiteado
   tests/Fixtures/es-stylometry-parity.json (no añade texto nuevo): señales base, probabilidad de
   producción, s del enrutador, estilometría de P_I y probabilidad final. El fixture nuevo no copia
   los textos: los referencia por índice.

Uso: python -I es_noticias_candidato.py <candidato_staging.json> <heldout_v6>
"""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_experiment as X  # noqa: E402
from es_features import SIGNALS, analyze, detect_language  # noqa: E402
from es_stylometry import FEATURE_NAMES, features, has_data  # noqa: E402
from es_v6 import V6  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "src" / "IAdetector.Infrastructure" / "Ensemble" / "RegisterRoutingEs.json"
FIX_IN = ROOT / "tests" / "Fixtures" / "es-stylometry-parity.json"
FIX_OUT = ROOT / "tests" / "Fixtures" / "es-register-routing-parity.json"
STATUS = ("ADOPTADO en v1.3.0 (decisión de Rosy, 2026-12-23). El criterio 12 (sesgo de generador) pasa por "
          "un texto y sin mejora real; falta un tercer generador de IA informal: ver docs/SPANISH.md")
FORMAL_PROFILE = "perfil español instalado: EnsembleWeightsEs.json + SpanishStylometry.json (sin cambios en v1.3.0)"


def sig(z):
    return 1 / (1 + math.exp(-z))


class Candidate:
    def __init__(self, doc):
        self.d = doc
        r = doc["router"]
        self.rm, self.rs = np.array(r["mean"]), np.array(r["scale"])
        self.rc, self.ri = np.array(r["coef"]), np.array(r["intercept"])
        st = doc["informalProfile"]["stylometry"]
        self.sm, self.ss, self.sc, self.si = np.array(st["mean"]), np.array(st["scale"]), np.array(st["coef"]), st["intercept"]
        en = doc["informalProfile"]["ensemble"]
        self.ei, self.ew = en["intercept"], en["weights"]

    def route(self, vec):
        z = self.ri + self.rc @ ((np.asarray(vec) - self.rm) / self.rs)
        e = np.exp(z - z.max())
        return float(e[self.d["router"]["classes"].index("informal")] / e.sum())

    def pi_style(self, text, vec):
        if not has_data(text):
            return 0.5
        return sig(self.si + float(self.sc @ ((np.asarray(vec) - self.sm) / self.ss)))

    def pi(self, base, style):
        return sig(self.ei + sum(self.ew[s] * b for s, b in zip(SIGNALS, base)) + self.ew["es-stylometry"] * style)


def export(staging):
    raw = json.load(open(staging, encoding="utf-8"))
    assert raw["variant"] == "tres-clases mezcla-suave" and raw["router"]["type"] == "multinomial"
    assert raw["router"]["features"] == FEATURE_NAMES and raw["PI"]["stylometry"]["features"] == FEATURE_NAMES
    r, pi = raw["router"], raw["PI"]
    names = SIGNALS + ["es-stylometry"]
    doc = {
        "version": "noticias-2026-12-21",
        "status": STATUS,
        "variant": raw["variant"], "level": raw["level"], "rule": raw["rule"],
        "combine": "mezcla-suave: p = (1 - s) * P_produccion + s * P_informal; s = P(informal | rasgos)",
        "features": FEATURE_NAMES,
        "router": {"classes": r["classes"], "mean": r["mean"], "scale": r["scale"], "coef": r["coef"],
                   "intercept": r["intercept"], "C": r["C"]},
        "informalProfile": {
            "h": pi["h"], "i": pi["i"],
            "stylometry": {"mean": pi["stylometry"]["mean"], "scale": pi["stylometry"]["scale"],
                           "coef": pi["stylometry"]["coef"], "intercept": pi["stylometry"]["intercept"],
                           "C": pi["stylometry"]["C"]},
            "ensemble": {"intercept": pi["ensemble"]["intercept"],
                         "weights": dict(zip(names, pi["ensemble"]["coef"]))},
        },
        "formalProfile": FORMAL_PROFILE,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(doc, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Candidato escrito en {OUT.relative_to(ROOT)}")
    return Candidate(json.load(open(OUT, encoding="utf-8")))


def bank_check(cand, H):
    fakedes = X.load(H / "human_fakedes.jsonl", default_origin="fakedes")
    outlets = sorted({r["meta"]["source"] for r in fakedes})
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    f3 = X.load(X.DATA / "es_eval.jsonl", default_origin="f3")
    alia_eval = X.load(H / "ai_alia.jsonl", origin_key="generator")
    hum = [r for r in f3 if r["label"] == 0] + [r for r in fakedes if r["meta"]["source"] not in group_a] + \
        X.load(H / "human_scielo_pe.jsonl") + X.load(H / "human_ucsm_tesis.jsonl")
    ai = [r for r in f3 if r["label"] == 1] + [r for r in alia_eval if r["origin"] in X.ALIA_GENS]
    v6 = V6()

    def p(text):
        vec = features(text)
        base = [analyze(text)[s][0] for s in SIGNALS]
        s = cand.route(vec)
        return (1 - s) * v6.prob(text) + s * cand.pi(base, cand.pi_style(text, vec))

    fp = sum(p(r["text"]) >= 0.5 for r in hum)
    det = sum(p(r["text"]) >= 0.5 for r in ai)
    print(f"Banco con el candidato leído del JSON exportado: FP {fp}/{len(hum)} | det {det}/{len(ai)}")
    return (fp, len(hum), det, len(ai)) == (8, 393, 126, 138)


def fixture(cand):
    v6 = V6()
    cases = []
    for idx, c in enumerate(json.load(open(FIX_IN, encoding="utf-8"))["cases"]):
        t = c["text"]
        feats = analyze(t)
        vec = features(t)
        base = [feats[s][0] for s in SIGNALS]
        spanish = detect_language(t) == "es"
        s = cand.route(vec)
        pis = cand.pi_style(t, vec)
        pf = v6.prob(t)
        pi = cand.pi(base, pis)
        cases.append({"index": idx, "spanish": spanish, "hasData": bool(spanish and has_data(t)),
                      "baseSignals": dict(zip(SIGNALS, base)),
                      "productionStylometry": c["probability"] if c["hasData"] else 0.5,
                      "productionProbability": pf, "routerInformal": s, "informalStylometry": pis,
                      "informalProbability": pi, "probability": (1 - s) * pf + s * pi})
    FIX_OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"candidate": str(OUT.relative_to(ROOT)),
               "texts": "tests/Fixtures/es-stylometry-parity.json", "cases": cases},
              open(FIX_OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(cases)} casos de paridad escritos en {FIX_OUT.relative_to(ROOT)}")


def main():
    cand = export(sys.argv[1])
    ok = bank_check(cand, Path(sys.argv[2]))
    fixture(cand)
    print("Comprobación banco:", "OK (8/393, 126/138 = experimento)" if ok else "NO COINCIDE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
