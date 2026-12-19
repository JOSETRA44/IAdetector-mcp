#!/usr/bin/env python3
"""FP base del perfil español instalado (V6/v1.2.0) sobre el corpus de resúmenes.

Diagnóstico, no ajuste: puntúa cada resumen humano del corpus con la réplica
exacta del perfil instalado (es_v6.V6) y reporta falsos positivos (p >= 0,5)
en total, por partición, familia, fuente, tramo de longitud y estructurados.

Uso (con el venv de calibración):
  ~/.local/iadetector-calib-venv/bin/python -I corpus/measure_v6.py <corpus.jsonl> [--out salida.txt]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import length_band  # noqa: E402
from es_v6 import V6  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.corpus, encoding="utf-8") if l.strip()]
    v6 = V6()
    groups = defaultdict(lambda: [0, 0])  # clave -> [fp, n]
    ps = []
    for r in rows:
        text = r["human_answers"][0]
        p = v6.prob(text)
        ps.append(p)
        m = r["meta"]
        keys = ["TOTAL", f"particion:{m.get('split')}", f"familia:{m.get('source_kind')}",
                f"fuente:{m.get('source')}", f"longitud:{length_band(m.get('words', 0))}",
                f"estructurado:{bool(m.get('structured'))}"]
        for k in keys:
            groups[k][1] += 1
            groups[k][0] += p >= 0.5
    lines = [f"Corpus: {args.corpus}  n={len(rows)}  umbral 0,5  perfil V6 instalado (réplica es_v6)"]
    order = ["TOTAL"] + sorted(k for k in groups if k != "TOTAL")
    for k in order:
        fp, n = groups[k]
        lines.append(f"{k:32s} FP {fp:4d}/{n:<4d} = {100*fp/n:5.1f} %")
    ps_sorted = sorted(ps)
    lines.append(f"p media {sum(ps)/len(ps):.3f}  mediana {ps_sorted[len(ps)//2]:.3f}")
    out = "\n".join(lines) + "\n"
    print(out, end="")
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
