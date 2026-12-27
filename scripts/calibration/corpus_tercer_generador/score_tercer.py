#!/usr/bin/env python3
"""Puerta de reproducción y medición única del tercer generador (agy) con producción V6 y el
candidato del PR #11 (tres-clases mezcla-suave), leído de su JSON exportado. Sin reentrenar.

  gate    <salida.json>                       banco V6 + validación informal congelada (Claude/Codex)
  measure <corpus_agy.jsonl> <salida.json>    una sola vez (se niega si la salida ya existe)

Reproduce exactamente la función de puntuación de es_noticias_candidato.py (Candidate + V6):
p = (1 − s)·P_V6 + s·P_I, s = P(informal | rasgos) del enrutador de 3 clases.
"""
import hashlib
import os
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

W = Path(os.environ.get("IADET_WORKSPACE", Path.home() / "workspace/iadetector-espanol-2026-12-18"))  # datos fuera del repo
CAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CAL))
import es_noticias_candidato as NC  # noqa: E402
from es_features import SIGNALS, analyze  # noqa: E402
from es_stylometry import features  # noqa: E402
from es_v6 import V6  # noqa: E402

# Perfil adoptado en v1.3.0 (mismos números que candidato_noticias.json de 11b66b0, sha256 dfa34a7c…2f44); solo lectura.
CAND = CAL.parent.parent / "src" / "IAdetector.Infrastructure" / "Ensemble" / "RegisterRoutingEs.json"
HUMAN = W / "fase-informal/data/build/corpus.jsonl"
FROZEN_IA = W / "fase-informal-ia/data/build/corpus_ia.jsonl"
FROZEN_SHA = "d35e59ca1e9ee15b76da424a3eca6f03d8deb74dcfcbba7d2119ea9b1d1dafa4"
# Cifras conocidas (fase-noticias/exp_noticias.json, results): producción y candidato (modelo completo).
KNOWN = {"prod": {"claude": (28, 84), "codex": (52, 103), "fp_val": (35, 601)},
         "cand": {"claude": (68, 84), "codex": (98, 103), "fp_val": (28, 601)}}
LOGO_CAND = {"claude": (52, 84), "codex": (92, 103)}  # candidato sin ese generador (LOGO-informal)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - hw), 1), round(100 * (c + hw), 1)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


class Scorer:
    def __init__(self):
        self.cand = NC.Candidate(json.load(open(CAND, encoding="utf-8")))
        self.v6 = V6()
        self.cand_sha = hashlib.sha256(CAND.read_bytes()).hexdigest()

    def score(self, text):
        vec = features(text)
        base = [analyze(text)[s][0] for s in SIGNALS]
        s = self.cand.route(vec)
        pf = self.v6.prob(text)
        pc = (1 - s) * pf + s * self.cand.pi(base, self.cand.pi_style(text, vec))
        return {"p_prod": pf, "p_cand": pc, "s_router": s}


def frac(k, n):
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "ic95": wilson(k, n)}


def frozen_val():
    assert hashlib.sha256(FROZEN_IA.read_bytes()).hexdigest() == FROZEN_SHA, "corpus IA congelado alterado"
    ia = [json.loads(l) for l in open(FROZEN_IA, encoding="utf-8") if l.strip()]
    ia = [r for r in ia if r["meta"]["split"] == "validacion"]
    hum = [json.loads(l) for l in open(HUMAN, encoding="utf-8") if l.strip()]
    hum = [r for r in hum if r["meta"]["split"] == "validacion"]
    return ia, hum


def cmd_gate(out):
    t0 = time.time()
    sc = Scorer()
    print(f"candidato {CAND.name} sha256 {sc.cand_sha}")
    ok_bank = NC.bank_check(sc.cand, W / "heldout")  # exige 8/393 y 126/138 desde el JSON
    ia, hum = frozen_val()
    res = {"bank_candidate_ok": ok_bank, "candidate_sha256": sc.cand_sha}
    got = defaultdict(lambda: [0, 0])
    for r in ia:
        p = sc.score(r["chatgpt_answers"][0])
        g = r["meta"]["generator"]
        for m in ("prod", "cand"):
            got[(m, g)][0] += p[f"p_{m}"] >= 0.5
            got[(m, g)][1] += 1
    for r in hum:
        p = sc.score(r["human_answers"][0])
        for m in ("prod", "cand"):
            got[(m, "fp_val")][0] += p[f"p_{m}"] >= 0.5
            got[(m, "fp_val")][1] += 1
    ok_val = True
    for m in ("prod", "cand"):
        for k, exp in KNOWN[m].items():
            obs = tuple(got[(m, k)])
            ok_val &= obs == exp
            res[f"{m} {k}"] = list(obs)
            print(f"  {m:5s} {k:7s} obtenido {obs[0]}/{obs[1]}  esperado {exp[0]}/{exp[1]}  "
                  f"{'OK' if obs == exp else 'NO COINCIDE'}")
    res["frozen_val_ok"] = ok_val
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    ok = ok_bank and ok_val
    print("PUERTA:", "OK" if ok else "FALLO", f"({res['seconds']} s)")
    return 0 if ok else 1


def cmd_measure(corpus, out):
    if Path(out).exists():
        print(f"{out} ya existe: la medición es única; no se repite.")
        return 2
    t0 = time.time()
    sc = Scorer()
    rows = [json.loads(l) for l in open(corpus, encoding="utf-8") if l.strip()]
    per = []
    for r in rows:
        p = sc.score(r["chatgpt_answers"][0])
        m = r["meta"]
        per.append({"id": m["id"], "split": m["split"], "length_band": m["length_band"],
                    "prompt_type": m["prompt_type"], "intent_idx": m["intent_idx"], "words": m["words"], **p})
    res = {"corpus": str(corpus), "corpus_sha256": hashlib.sha256(Path(corpus).read_bytes()).hexdigest(),
           "candidate_sha256": sc.cand_sha, "generated_utc": time.strftime("%F %T", time.gmtime()), "tables": {}}
    for split in sorted({x["split"] for x in per}):
        S = [x for x in per if x["split"] == split]
        tab = {}
        for key, sel in [("total", lambda x: True)] + \
                [(f"prompt {v}", (lambda v: lambda x: x["prompt_type"] == v)(v)) for v in ("simple", "editor")] + \
                [(f"banda {v}", (lambda v: lambda x: x["length_band"] == v)(v))
                 for v in sorted({x["length_band"] for x in S})]:
            T = [x for x in S if sel(x)]
            dp = sum(x["p_prod"] >= 0.5 for x in T)
            dc = sum(x["p_cand"] >= 0.5 for x in T)
            b = sum(x["p_prod"] >= 0.5 and x["p_cand"] < 0.5 for x in T)
            c = sum(x["p_prod"] < 0.5 and x["p_cand"] >= 0.5 for x in T)
            tab[key] = {"produccion": frac(dp, len(T)), "candidato": frac(dc, len(T)),
                        "solo_prod": b, "solo_cand": c, "mcnemar_p": mcnemar_exact(b, c),
                        "enrutado_informal": frac(sum(x["s_router"] >= 0.5 for x in T), len(T))}
        res["tables"][split] = tab
    res["comparacion_conocida"] = {
        "produccion (val)": {g: frac(*KNOWN["prod"][g]) for g in ("claude", "codex")},
        "candidato completo (val)": {g: frac(*KNOWN["cand"][g]) for g in ("claude", "codex")},
        "candidato LOGO-informal (val, generador no visto)": {g: frac(*LOGO_CAND[g]) for g in ("claude", "codex")}}
    res["per_text"] = per  # sin texto
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for split, tab in res["tables"].items():
        print(f"== {split} ==")
        for k, v in tab.items():
            pr, ca = v["produccion"], v["candidato"]
            print(f"  {k:16s} n={pr['n']:4d}  prod {pr['k']:4d} ({pr['pct']} %, IC95 {pr['ic95']})  "
                  f"cand {ca['k']:4d} ({ca['pct']} %, IC95 {ca['ic95']})  McNemar p={v['mcnemar_p']:.3g}  "
                  f"enrutado inf {v['enrutado_informal']['pct']} %")
    print(f"({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(cmd_gate(sys.argv[2]) if sys.argv[1] == "gate" else cmd_measure(sys.argv[2], sys.argv[3]))
