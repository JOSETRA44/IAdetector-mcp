#!/usr/bin/env python3
"""Tabla de variantes de la fase noticias contra los 14 criterios, desde el JSON del experimento.

Uso: python -I es_noticias_tabla.py <exp_noticias.json>
"""
import json
import sys


def pct(t):
    return f"{t[0] / t[1]:.1%}"


def main():
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    res, checks = d["results"], d["checks"]
    P = res["producción"]
    gens = sorted(P["LOGO informal"])
    hdr = ["Variante", "1 Hum. CV (+/−)", "2 FP banco ≤8", "3 Det. banco ≥123", "4 LOGO ALIA ≥82 %",
           "5 FP res. int ≤52", "6 FP val. res. ≤39", "7 FP not. (A / no-A)", "8 Det. res. IA",
           "9 FP inf. val", "10 FP inf. train OOF", "11 Det. IA inf. val",
           "12 LOGO-inf " + " / ".join(gens) + " (completo)", "13 fuga", "14 fuga noticias", "Falla"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for name, r in res.items():
        k, n = r["int det humanizado (CV)"]
        b, c, _ = r["mcnemar"]
        rn = None if name == "producción" else ("registro" if name.startswith("registro") else name.rsplit(" ", 1)[0])
        t = d["routers"][rn]["tasas"] if rn else None
        f13 = (f"val {pct(t['inf val (H+IA)'])} vs OOF {pct(t['inf train (fuera de pliegue)'])}" if t else "—")
        f14 = (f"B {t['banco H FakeDeS B'][0]}/{t['banco H FakeDeS B'][1]} = {pct(t['banco H FakeDeS B'])} vs "
               f"A OOF {pct(t['noticias A+copias (fuera de pliegue por medio)'])}"
               if t and "noticias A+copias (fuera de pliegue por medio)" in t else
               (f"B {pct(t['banco H FakeDeS B'])}" if t else "—"))
        fails = ", ".join(kk.split()[0] for kk, v in checks[name].items() if not v) if name in checks else \
            ("referencia" if name != "producción" else "—")
        row = [name, f"{k} = {k / n:.1%} (+{b}/−{c})", str(r["banco FP TOTAL"][0]), str(r["banco det TOTAL"][0]),
               f"{r['LOGO media']:.1%}", str(r["int FP resúmenes"][0]), str(r["val FP resúmenes (puerta)"][0]),
               f"{r['dev FP noticias cortas'][0]} ({r['dev FP noticias cortas (medios A)'][0]} / "
               f"{r['dev FP noticias cortas (medios no-A)'][0]})",
               f"{r['int det resúmenes IA'][0]}/{r['int det resúmenes IA'][1]} = {pct(r['int det resúmenes IA'])}",
               f"{r['inf FP validación'][0]}/{r['inf FP validación'][1]} = {pct(r['inf FP validación'])}",
               f"{r['inf FP train (fuera de pliegue)'][0]}/1092 = {pct(r['inf FP train (fuera de pliegue)'])}",
               f"{r['inf det IA validación'][0]}/187 = {pct(r['inf det IA validación'])}",
               " / ".join(f"{pct(r['LOGO informal'][g])} ({pct(r[f'inf det IA validación {g}'])})" for g in gens),
               f13, f14, fails]
        print("| " + " | ".join(row) + " |")
    print(f"\nPlenas: {d['full'] or 'ninguna'} | condicionadas al 12: {d['cond'] or 'ninguna'} | "
          f"Elegida: {d['winner'] or 'SIN CANDIDATO'}" + (f" ({d['level']})" if d["winner"] else ""))


if __name__ == "__main__":
    main()
