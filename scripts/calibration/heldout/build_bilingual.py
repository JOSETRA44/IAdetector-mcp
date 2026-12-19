#!/usr/bin/env python3
"""Conjunto humano BILINGÜE para el enrutado de idioma: resumen en español + abstract en inglés.

Junta, de cada artículo de human_scielo_resumenes.jsonl que trae abstract en inglés,
el resumen y el abstract del mismo autor en un solo texto (como quien pega ambos en
un documento). Vigila que el arreglo del enrutado (texto mezclado → perfil español)
no cree falsos positivos en texto humano. Uso:
  python3 -I build_bilingual.py <human_scielo_resumenes.jsonl> <salida.jsonl>
"""
import json
import sys

out = open(sys.argv[2], "w", encoding="utf-8")
n = 0
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    en = r["meta"].get("abstract_en")
    if not en:
        continue
    meta = {k: v for k, v in r["meta"].items() if k != "abstract_en"}
    meta["register"] = "resumen_bilingue"
    out.write(json.dumps({"question": r["question"].replace("scielo-abs:", "bilingue:"),
                          "human_answers": [r["human_answers"][0] + "\n\nAbstract\n\n" + en],
                          "meta": meta}, ensure_ascii=False) + "\n")
    n += 1
print(f"{n} textos bilingües", file=sys.stderr)
