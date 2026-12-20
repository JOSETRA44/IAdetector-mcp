#!/usr/bin/env python3
"""Tabla markdown de la fase «registro» a partir del JSON de es_registro_experiment.py.

Uso: python3 -I es_registro_tabla.py <exp_registro.json>
"""
import json
import sys


def pct(t):
    return f"{t[0]}/{t[1]} = {t[0] / t[1]:.1%}"


def main():
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    R, C = d["results"], d["checks"]
    P = R["producción"]
    gens = sorted(P["LOGO informal"])
    head = ["Variante", "1 Hum. CV (+/−)", "2 FP banco ≤8", "3 Det. banco ≥123", "4 LOGO ALIA ≥82 %",
            "5 FP res. int ≤52", "6 FP val. res. ≤39",
            f"7 FP not. ≤ {P['dev FP noticias cortas'][0] / P['dev FP noticias cortas'][1] + 0.01:.1%}",
            f"8 Det. res. IA ≥ {P['int det resúmenes IA'][0] / P['int det resúmenes IA'][1] - 0.03:.1%}",
            f"9 FP inf. val ≤{P['inf FP validación'][0] / P['inf FP validación'][1] + 0.01:.1%}",
            f"10 FP inf. train OOF ≤{P['inf FP train (fuera de pliegue)'][0] / P['inf FP train (fuera de pliegue)'][1] + 0.01:.1%}",
            f"11 Det. IA inf. val ≥{P['inf det IA validación'][0] / P['inf det IA validación'][1]:.1%}",
            "12 LOGO-inf " + " / ".join(gens) + " (completo)", "13 fuga", "Falla"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    rt = d["router"]["tasas"]
    fuga = (f"val {pct(rt['inf val (H+IA)'])} vs OOF {pct(rt['inf train (fuera de pliegue)'])}")
    for name, r in R.items():
        b, c, _ = r["mcnemar"]
        k, n = r["int det humanizado (CV)"]
        l12 = " / ".join(f"{r['LOGO informal'][g][0] / r['LOGO informal'][g][1]:.1%} "
                         f"({r[f'inf det IA validación {g}'][0] / r[f'inf det IA validación {g}'][1]:.1%})"
                         for g in gens)
        fails = "—" if name == "producción" else (", ".join(kk.split()[0] for kk, v in C[name].items() if not v) or "ninguno")
        row = [name, f"{k} = {k / n:.1%} (+{b}/−{c})", str(r["banco FP TOTAL"][0]), str(r["banco det TOTAL"][0]),
               f"{r['LOGO media']:.1%}", str(r["int FP resúmenes"][0]), str(r["val FP resúmenes (puerta)"][0]),
               str(r["dev FP noticias cortas"][0]), pct(r["int det resúmenes IA"]),
               pct(r["inf FP validación"]), pct(r["inf FP train (fuera de pliegue)"]),
               pct(r["inf det IA validación"]), l12, "—" if name == "producción" else fuga, fails]
        print("| " + " | ".join(row) + " |")
    print(f"\nAceptables: {d['accepted'] or 'ninguna'} | Elegida: {d['winner'] or 'SIN CANDIDATO'}")


if __name__ == "__main__":
    sys.exit(main())
