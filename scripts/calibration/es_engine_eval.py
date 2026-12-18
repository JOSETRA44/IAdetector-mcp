#!/usr/bin/env python3
"""Comprobación decisiva con el MOTOR REAL: FP y detección antes/después sobre los held-out.

Lee los CSV que produce tools/IAdetector.Calibration (motor C# completo, con los modelos
ONNX y la nueva señal es-stylometry) para cada held-out, y aplica, como en producción:
  * el enrutado por idioma (LanguageDetector, replicado en es_features.detect_language):
    perfil español solo si el texto se detecta como español; si no, el perfil inglés;
  * el perfil español de producción v1.1.0 (antes) o el candidato (después).
FakeDeS se filtra al grupo B de medios (misma partición, semilla 5, que es_experiment.py).

Uso: python3 -I es_engine_eval.py <dir_heldout> <dir_csv> <pesos_antes.json> <pesos_despues.json>
     (en <dir_csv>, un <nombre>.csv por cada <nombre>.jsonl del held-out y es_eval.csv;
      human_fakedes.csv puede ser del archivo completo o solo del grupo B)
"""
import csv
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import detect_language, iter_hc3  # noqa: E402

EN = json.load(open(HERE.parent.parent / "src" / "IAdetector.Infrastructure" / "Ensemble" / "EnsembleWeights.json"))


def prob(row, weights):
    signals = [s for s in weights["weights"] if s in row]
    if not any(row[f"{s}_hasdata"] == "1" for s in signals):
        return 0.5
    z = weights["intercept"] + sum(weights["weights"][s] * float(row[s]) for s in signals)
    return 1 / (1 + math.exp(-z))


def main():
    H, C = Path(sys.argv[1]), Path(sys.argv[2])
    before, after = json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
    fakedes_meta = [json.loads(l)["meta"]["source"] for l in open(H / "human_fakedes.jsonl")]
    outlets = sorted(set(fakedes_meta))
    random.Random(5).shuffle(outlets)
    group_a = set(outlets[: len(outlets) // 2])

    sets = [("es_eval", HERE / "data" / "es" / "es_eval.jsonl")] + \
        [(p.stem, p) for p in sorted(H.glob("*.jsonl")) if p.stem != "train_alia"]
    totals = {"before": [0, 0, 0, 0], "after": [0, 0, 0, 0]}  # fp, nh, det, nai
    print(f"{'conjunto':34s} {'n':>4s} {'no-ES':>5s} {'antes':>18s} {'después':>18s}")
    for name, path in sets:
        csv_path = C / f"{name}.csv"
        if not csv_path.exists():
            print(f"{name:34s} (sin CSV)")
            continue
        rows = list(csv.DictReader(open(csv_path)))
        items = list(iter_hc3(path))
        if name == "human_fakedes":
            # Se acepta el CSV completo o el de solo el grupo B (más barato de calcular).
            items_b = [it for it, src in zip(items, fakedes_meta) if src not in group_a]
            items = items if len(rows) == len(items) else items_b
            fakedes_rows_b_only = len(items) == len(items_b)
        assert len(rows) == len(items), (name, len(rows), len(items))
        groups = {}
        for i, (row, (_, label, text, raw)) in enumerate(zip(rows, items)):
            if name == "human_fakedes" and not fakedes_rows_b_only and fakedes_meta[i] in group_a:
                continue
            key = name
            if name == "es_eval":
                key = "es_eval (Muse Spark)" if label else "es_eval (Gutenberg)"
            elif name == "ai_alia":
                key = f"ALIA {raw['meta']['generator']}"
            elif name == "human_fakedes":
                key = "FakeDeS grupo B"
            lang = detect_language(text)
            pb = prob(row, before if lang == "es" else EN)
            pa = prob(row, after if lang == "es" else EN)
            g = groups.setdefault(key, {"label": label, "n": 0, "noes": 0, "b": 0, "a": 0})
            g["n"] += 1
            g["noes"] += lang != "es"
            g["b"] += pb >= 0.5
            g["a"] += pa >= 0.5
        for key, g in groups.items():
            kind = "det" if g["label"] else "FP "
            print(f"{key:34s} {g['n']:4d} {g['noes']:5d} {kind} {g['b']:3d} ({g['b'] / g['n']:6.1%})"
                  f" {kind} {g['a']:3d} ({g['a'] / g['n']:6.1%})")
            if name.startswith("probe") or name == "human_fakedes_cortos":
                continue
            for tag, k in (("before", "b"), ("after", "a")):
                t = totals[tag]
                if g["label"]:
                    t[2] += g[k]
                    t[3] += g["n"]
                else:
                    t[0] += g[k]
                    t[1] += g["n"]
    for tag, t in totals.items():
        print(f"TOTAL held-out ({'antes' if tag == 'before' else 'después'}, sin sondas ni cortos): "
              f"FP {t[0]}/{t[1]} = {t[0] / t[1]:.1%} | detección {t[2]}/{t[3]} = {t[2] / t[3]:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
