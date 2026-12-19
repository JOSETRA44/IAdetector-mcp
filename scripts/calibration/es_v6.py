#!/usr/bin/env python3
"""Réplica del perfil español INSTALADO (v1.2.0 / V6) leída de los JSON del repo.

Puntúa un texto exactamente como el motor C# con el perfil español: las 5 señales
estadísticas de es_features.analyze, los ONNX ingleses a 0 (pesan 0 en español) y
es-stylometry calculada con el JSON-contrato SpanishStylometry.json (escalado +
modelo lineal; «sin datos» → 0,5 imputado por debajo de minWords). No ajusta
nada: sirve para medir el perfil adoptado en conjuntos nuevos.

  from es_v6 import V6
  v6 = V6()                       # pesos y modelo de src/
  p = v6.prob(texto)              # probabilidad de IA con el perfil español
  p = v6.prob(texto, route=True)  # None si el enrutado NO lo manda al perfil español

Comprobación: python3 -I es_v6.py <dir_heldout>  → reproduce FP 9/393 y detección
128/138 del banco V6 (INFORME del 2026-12-18, §B.3).
"""
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import SIGNALS, analyze, detect_language, iter_hc3  # noqa: E402
from es_stylometry import features  # noqa: E402

SRC = HERE.parent.parent / "src" / "IAdetector.Infrastructure"
WEIGHTS = SRC / "Ensemble" / "EnsembleWeightsEs.json"
STYLE = SRC / "Signals" / "SpanishStylometry.json"


class V6:
    def __init__(self, weights_path=WEIGHTS, style_path=STYLE):
        self.w = json.load(open(weights_path, encoding="utf-8"))
        self.s = json.load(open(style_path, encoding="utf-8"))

    def style_prob(self, text, words):
        if words < self.s["minWords"]:
            return 0.5, False
        x = features(text)
        z = self.s["intercept"] + sum(c * (v - m) / sc for v, m, sc, c in
                                      zip(x, self.s["mean"], self.s["scale"], self.s["coef"]))
        return 1 / (1 + math.exp(-z)), True

    def signals(self, text):
        f = analyze(text)
        ps, has = self.style_prob(text, f["_words"])
        out = {s: f[s] for s in SIGNALS}
        out["es-stylometry"] = (ps, int(has), ps)
        out["_words"] = f["_words"]
        out["_lang"] = f["_lang"]
        return out

    def logit(self, sig):
        names = [n for n in self.w["weights"] if n in sig]
        if not any(sig[n][1] for n in names):
            return None
        return self.w["intercept"] + sum(self.w["weights"][n] * sig[n][0] for n in names)

    def prob(self, text, route=False):
        if route and detect_language(text) != "es":
            return None
        z = self.logit(self.signals(text))
        return 0.5 if z is None else 1 / (1 + math.exp(-z))


def v6_bank(H, data=HERE / "data" / "es"):
    """El banco de test reservado de V6 (mismas particiones que es_experiment.py)."""
    def load(path):
        return [(label, text, raw) for _, label, text, raw in iter_hc3(path)]
    fakedes = load(H / "human_fakedes.jsonl")
    outlets = sorted({raw["meta"]["source"] for _, _, raw in fakedes})
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])
    f3 = load(data / "es_eval.jsonl")
    alia = load(H / "ai_alia.jsonl")
    human = {
        "Gutenberg (clásicos)": [t for l, t, _ in f3 if l == 0],
        "FakeDeS grupo B": [t for _, t, raw in fakedes if raw["meta"]["source"] not in group_a],
        "SciELO Perú": [t for _, t, _ in load(H / "human_scielo_pe.jsonl")],
        "Tesis UCSM": [t for _, t, _ in load(H / "human_ucsm_tesis.jsonl")],
    }
    ai = {"Muse Spark": [t for l, t, _ in f3 if l == 1]}
    for gen in ["phi-4", "Qwen3.6-35B-A3B", "kimi-k2.6", "gemma-4-31B-it"]:
        ai[f"ALIA {gen}"] = [t for _, t, raw in alia if raw["meta"]["generator"] == gen]
    return human, ai


def main():
    from sklearn.metrics import roc_auc_score
    H = Path(sys.argv[1])
    v6 = V6()
    human, ai = v6_bank(H)
    ph, pa = [], []
    for name, texts in human.items():
        p = [v6.prob(t) for t in texts]
        ph += p
        print(f"FP   {name:24s} {sum(x >= 0.5 for x in p):3d}/{len(p)}")
    for name, texts in ai.items():
        p = [v6.prob(t) for t in texts]
        pa += p
        print(f"det  {name:24s} {sum(x >= 0.5 for x in p):3d}/{len(p)}")
    auc = roc_auc_score([0] * len(ph) + [1] * len(pa), ph + pa)
    print(f"TOTAL FP {sum(x >= 0.5 for x in ph)}/{len(ph)} | detección {sum(x >= 0.5 for x in pa)}/{len(pa)} | AUROC {auc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
