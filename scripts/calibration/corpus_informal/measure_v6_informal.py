#!/usr/bin/env python3
"""FP base del perfil español instalado (producción) sobre el corpus informal.

Diagnóstico, no ajuste: réplica exacta del perfil instalado (es_v6.V6), umbral 0,5, por
partición, tramo de longitud y década de la firma.

Uso: ~/.local/iadetector-calib-venv/bin/python -I measure_v6_informal.py <corpus.jsonl> [--out f.txt]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "corpus"))
from common import length_band  # noqa: E402
from es_v6 import V6  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.corpus, encoding="utf-8") if l.strip()]
    v6 = V6()
    g = defaultdict(lambda: [0, 0])
    ps = defaultdict(list)
    for r in rows:
        p = v6.prob(r["human_answers"][0])
        m = r["meta"]
        for k in ("TOTAL", f"particion:{m['split']}", f"longitud:{length_band(m['words'])}",
                  f"{m['split']}×longitud:{length_band(m['words'])}", f"decada:{str(m['year'])[:3]}x"):
            g[k][0] += p >= 0.5
            g[k][1] += 1
        ps[m["split"]].append(p)
    lines = [f"Corpus informal: {a.corpus}  n={len(rows)}  umbral 0,5  perfil instalado (réplica es_v6)"]
    for k in ["TOTAL"] + sorted(x for x in g if x != "TOTAL"):
        fp, n = g[k]
        lines.append(f"{k:34s} FP {fp:4d}/{n:<4d} = {100 * fp / n:5.1f} %")
    for s, v in sorted(ps.items()):
        v = sorted(v)
        lines.append(f"p {s}: media {sum(v) / len(v):.3f}, mediana {v[len(v) // 2]:.3f}, "
                     f"p90 {v[int(0.9 * len(v))]:.3f}, ≥0,3: {sum(x >= 0.3 for x in v)}")
    out = "\n".join(lines) + "\n"
    print(out, end="")
    if a.out:
        Path(a.out).write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
