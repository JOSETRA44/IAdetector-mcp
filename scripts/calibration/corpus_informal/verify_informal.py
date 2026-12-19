#!/usr/bin/env python3
"""Verificación independiente del corpus informal: solape cero, partición y anonimización.

Relee el corpus construido y TODOS los conjuntos previos (los mismos que build_informal.py:
banco V6 y sondas, fase-hc dev/test/pool/bilingüe/humanizado, data/ del repo, corpus de
resúmenes y sus crudos, resúmenes IA de la fase pesos, FakeDeS crudo) y comprueba texto a
texto: hash normalizado y shingles de 5 palabras (Jaccard ≥ 0,5 / contención ≥ 0,6);
duplicados internos (mismo criterio) y, aparte, entre train y validación; que ninguna página
base esté a ambos lados; fechas < 2022-11; y patrones de datos personales residuales (IP,
correo, teléfono, @alias, enlaces/espacios de nombres de usuario, «~~~~»).
Sale con código 1 si hay cualquier fallo.

Uso: python3 -I verify_informal.py <corpus.jsonl> --prior-workdir <W>
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "corpus"))
from dedup import OverlapIndex  # noqa: E402
from informal_common import (AT_RE, EMAIL_RE, IP_RE, fakedes_texts, iter_prior_texts,  # noqa: E402
                             prior_files_all)

PII = {"ip": IP_RE, "email": EMAIL_RE, "arroba": AT_RE,
       "telefono": re.compile(r"\d{7,}|\d{3}[ -]\d{3}[ -]\d{3}"),
       "espacio_usuario": re.compile(r"Usuari[oa]\s*:|User\s*:|Especial:Contribuciones|Discusi[óo]n usuari", re.I),
       "firma_cruda": re.compile(r"~~~|\(UTC\)|\[\[|\]\]|\{\{")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--prior-workdir", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.corpus, encoding="utf-8") if l.strip()]
    fail = False

    idx = OverlapIndex()
    n_prior, files = 0, prior_files_all(a.prior_workdir, HERE.parent)
    for f in files:
        for rid, text, _ in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text)
            n_prior += 1
    for rid, text, _ in fakedes_texts(a.prior_workdir):
        idx.add(rid, text)
        n_prior += 1
    hits, maxj, maxc = [], 0.0, 0.0
    for r in rows:
        reasons, j, c, _ = idx.check(r["human_answers"][0])
        maxj, maxc = max(maxj, j), max(maxc, c)
        if reasons:
            hits.append((r["question"], reasons))
    print(f"previos: {len(files)} archivos + FakeDeS crudo = {n_prior} textos")
    print(f"corpus: {len(rows)} textos; solapes con previos: {len(hits)}; similitud máxima contra previos: "
          f"Jaccard {maxj:.3f}, contención {maxc:.3f} (umbrales 0,5 / 0,6)")
    for q, h in hits[:20]:
        print("  SOLAPE", q, h)
    fail |= bool(hits)

    internal = OverlapIndex()
    dups = 0
    for r in rows:
        if internal.check(r["human_answers"][0])[0]:
            dups += 1
        internal.add(r["question"], r["human_answers"][0])
    tr = OverlapIndex()
    for r in rows:
        if r["meta"]["split"] == "train":
            tr.add(r["question"], r["human_answers"][0])
    cross = [r["question"] for r in rows if r["meta"]["split"] != "train" and tr.check(r["human_answers"][0])[0]]
    btr = {r["meta"]["base_page"] for r in rows if r["meta"]["split"] == "train"}
    bva = {r["meta"]["base_page"] for r in rows if r["meta"]["split"] != "train"}
    late = [r["question"] for r in rows if r["meta"]["rev_timestamp"] >= "2022-11-01" or
            r["meta"]["comment_date"] >= "2022-11-01"]
    print(f"duplicados internos: {dups}; validación↔train similares: {len(cross)}; "
          f"páginas base a ambos lados: {len(btr & bva)}; fechas ≥ 2022-11: {len(late)}")
    fail |= bool(dups or cross or (btr & bva) or late)

    pii = {k: [r["question"] for r in rows if rx.search(r["human_answers"][0])] for k, rx in PII.items()}
    print("patrones personales/firma residuales: " + ", ".join(f"{k}={len(v)}" for k, v in pii.items()))
    for k, v in pii.items():
        for q in v[:5]:
            print(f"  {k}: {q}")
    fail |= any(pii.values())
    print("RESULTADO:", "FALLO" if fail else "OK (solape cero, partición limpia, sin patrones personales)")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
