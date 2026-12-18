#!/usr/bin/env python3
"""Genera tests/Fixtures/es-stylometry-parity.json: rasgos y probabilidad de la señal
es-stylometry calculados por la réplica Python para un puñado de textos del corpus
ya commiteado (Wikipedia ≤2021, Gutenberg, IA de la Fase 2.1 y de la Fase 3).

El test SpanishStylometryAnalyzerTests exige que C# reproduzca cada rasgo y la
probabilidad (tolerancia 1e-9): si alguien toca las listas o el cálculo en un
lado y no en el otro, el test falla.
Uso: python3 -I make_stylometry_parity_fixture.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import detect_language, iter_hc3  # noqa: E402
from es_stylometry import FEATURE_NAMES, features, has_data  # noqa: E402

ROOT = HERE.parent.parent
MODEL = ROOT / "src" / "IAdetector.Infrastructure" / "Signals" / "SpanishStylometry.json"
OUT = ROOT / "tests" / "Fixtures" / "es-stylometry-parity.json"


def main():
    model = json.load(open(MODEL, encoding="utf-8"))
    assert model["features"] == FEATURE_NAMES, "SpanishStylometry.json no corresponde a es_stylometry.py"
    texts = []
    data = HERE / "data" / "es"
    for name, take in (("train_es_part1_21.jsonl", 6), ("es_eval.jsonl", 4)):
        humans = ais = 0
        for _, label, text, _ in iter_hc3(data / name):
            if label == 0 and humans < take // 2:
                texts.append(text)
                humans += 1
            elif label == 1 and ais < take // 2:
                texts.append(text)
                ais += 1
    # Casos límite: corto (<40 palabras), con dígitos y comillas, y uno en inglés.
    texts.append("El 12 de mayo de 2019, «según el informe», la cifra subió un 3,5 %; sin embargo, nadie lo explicó.")
    texts.append("The detector only measures Spanish text, so this English sentence must return no data "
                 "for the stylometric signal and leave the English profile untouched by design.")
    cases = []
    for t in texts:
        vec = features(t)
        z = model["intercept"] + sum(c * ((x - m) / s) for x, m, s, c in
                                     zip(vec, model["mean"], model["scale"], model["coef"]))
        spanish = detect_language(t) == "es"
        cases.append({"text": t, "spanish": spanish, "hasData": bool(spanish and has_data(t)),
                      "features": vec, "probability": 1 / (1 + math.exp(-z))})
    json.dump({"model": "src/IAdetector.Infrastructure/Signals/SpanishStylometry.json",
               "cases": cases}, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(cases)} casos escritos en {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
