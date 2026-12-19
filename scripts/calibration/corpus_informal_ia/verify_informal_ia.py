#!/usr/bin/env python3
"""Verificación independiente de la clase IA informal. Sale con código 1 si hay cualquier fallo.

Relee corpus_ia.jsonl y comprueba texto a texto:
  - solape cero (hash normalizado + shingles de 5 palabras, Jaccard ≥ 0,5 / contención ≥ 0,6)
    contra el corpus humano informal y TODOS los conjuntos previos (prior_files_all + FakeDeS crudo);
  - casi-duplicados internos 0 (mismo criterio) y 0 similares entre IA train e IA validación;
  - partición: cada texto IA en el split de su página base en el corpus humano; ninguna página a
    ambos lados; emparejado con un humano existente de esa página;
  - longitud dentro de la banda ampliada fijada; español; patrones de firma/datos personales = 0;
  - generador y modelo declarados y coherentes (codex → gpt-6-luna, claude → claude-sonnet-5-5).

Uso: python3 -I verify_informal_ia.py <corpus_ia.jsonl> <corpus_humano.jsonl> --prior-workdir W
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "corpus_informal"))
sys.path.insert(0, str(HERE.parent / "corpus"))
from common import looks_spanish  # noqa: E402
from dedup import OverlapIndex  # noqa: E402
from informal_common import AT_RE, EMAIL_RE, IP_RE, fakedes_texts, iter_prior_texts, prior_files_all  # noqa: E402

MODELS = {"codex": "gpt-6-luna", "claude": "claude-sonnet-5-5"}
BANDS = {"060-099": (60, 99), "100-139": (100, 139), "140-200": (140, 200), "201-300": (201, 300)}
PII = {"ip": IP_RE, "email": EMAIL_RE, "arroba": AT_RE,
       "telefono": re.compile(r"\d{7,}|\d{3}[ -]\d{3}[ -]\d{3}"),
       "espacio_usuario": re.compile(r"Usuari[oa]\s*:|User\s*:|Especial:Contribuciones|Discusi[óo]n usuari", re.I),
       "firma_cruda": re.compile(r"~~~|\(UTC\)|\[\[|\]\]|\{\{"),
       "markdown": re.compile(r"\*\*|^\s*#|^\s*[-*•]\s", re.M)}


def words(t):
    return len(re.findall(r"[^\W_]+", t or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus_ia")
    ap.add_argument("human")
    ap.add_argument("--prior-workdir", required=True)
    a = ap.parse_args()
    ia = [json.loads(l) for l in open(a.corpus_ia, encoding="utf-8") if l.strip()]
    hum = [json.loads(l) for l in open(a.human, encoding="utf-8") if l.strip()]
    fail = False

    idx = OverlapIndex()
    for r in hum:
        idx.add("humano:" + r["question"], r["human_answers"][0])
    n_prior = 0
    files = prior_files_all(a.prior_workdir, HERE.parent)
    for f in files:
        for rid, text, _ in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text)
            n_prior += 1
    for rid, text, _ in fakedes_texts(a.prior_workdir):
        idx.add(rid, text)
        n_prior += 1
    hits, maxj, maxc = [], 0.0, 0.0
    for r in ia:
        reasons, j, c, _ = idx.check(r["chatgpt_answers"][0])
        maxj, maxc = max(maxj, j), max(maxc, c)
        if reasons:
            hits.append((r["question"], reasons))
    print(f"referencia: {len(hum)} humanos informales + {n_prior} textos previos ({len(files)} archivos + FakeDeS crudo)")
    print(f"IA informal: {len(ia)} textos; solapes: {len(hits)}; similitud máxima: Jaccard {maxj:.3f}, "
          f"contención {maxc:.3f} (umbrales 0,5 / 0,6)")
    for q, h in hits[:20]:
        print("  SOLAPE", q, h)
    fail |= bool(hits)

    internal, dups = OverlapIndex(), 0
    for r in ia:
        if internal.check(r["chatgpt_answers"][0])[0]:
            dups += 1
        internal.add(r["question"], r["chatgpt_answers"][0])
    tr = OverlapIndex()
    for r in ia:
        if r["meta"]["split"] == "train":
            tr.add(r["question"], r["chatgpt_answers"][0])
    cross = sum(1 for r in ia if r["meta"]["split"] != "train" and tr.check(r["chatgpt_answers"][0])[0])
    hsplit = {r["meta"]["base_page"]: r["meta"]["split"] for r in hum}
    hids = {r["question"]: r["meta"]["base_page"] for r in hum}
    bad_split = [r["question"] for r in ia if hsplit.get(r["meta"]["base_page"]) != r["meta"]["split"]]
    bad_pair = [r["question"] for r in ia if hids.get(r["meta"]["paired_with"]) != r["meta"]["base_page"]]
    both = {r["meta"]["base_page"] for r in ia if r["meta"]["split"] == "train"} & \
           {r["meta"]["base_page"] for r in ia if r["meta"]["split"] != "train"}
    print(f"duplicados internos: {dups}; IA validación↔train similares: {cross}; split distinto al de su página: "
          f"{len(bad_split)}; emparejamiento roto: {len(bad_pair)}; páginas a ambos lados: {len(both)}")
    fail |= bool(dups or cross or bad_split or bad_pair or both)

    def band_ok(r):
        lo, hi = BANDS[r["meta"]["length_band"]]
        n = words(r["chatgpt_answers"][0])
        return max(55, 0.85 * lo) <= n <= 1.15 * hi
    bad_len = [r["question"] for r in ia if not band_ok(r)]
    bad_es = [r["question"] for r in ia if not looks_spanish(r["chatgpt_answers"][0])]
    bad_gen = [r["question"] for r in ia if MODELS.get(r["meta"]["generator"]) != r["meta"]["model"]
               or r["meta"]["prompt_type"] not in ("simple", "editor")]
    print(f"fuera de banda: {len(bad_len)}; no español: {len(bad_es)}; generador/modelo/prompt incoherente: {len(bad_gen)}")
    fail |= bool(bad_len or bad_es or bad_gen)
    pii = {k: [r["question"] for r in ia if rx.search(r["chatgpt_answers"][0])] for k, rx in PII.items()}
    print("patrones personales/firma/formato residuales: " + ", ".join(f"{k}={len(v)}" for k, v in pii.items()))
    for k, v in pii.items():
        for q in v[:5]:
            print(f"  {k}: {q}")
    fail |= any(pii.values())
    c = Counter((r["meta"]["split"], r["meta"]["generator"], r["meta"]["model"]) for r in ia)
    print("recuento: " + "; ".join(f"{'/'.join(k)} {v}" for k, v in sorted(c.items())))
    print("RESULTADO:", "FALLO" if fail else "OK (solape cero, partición limpia, sin firmas ni datos personales)")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
