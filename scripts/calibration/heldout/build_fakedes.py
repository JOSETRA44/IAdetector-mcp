#!/usr/bin/env python3
"""Held-out humano de registro periodístico: FakeDeS (IberLEF 2021).

Fuente: mariagrandury/fake_news_corpus_spanish (Hugging Face, CC BY 4.0;
Gómez-Adorno et al., 2021), conjunto de test: 572 noticias en español de medios
de México y España, 2020-2021, anteriores a ChatGPT (nov. 2022). Tanto las
noticias verdaderas como las falsas son de autoría humana (la etiqueta del
corpus original es veracidad, no autoría); se conserva como `category`.

Se toma el comienzo de cada noticia recortado en límite de oración a 200-320
palabras (como el corpus de entrenamiento); las de <200 palabras se guardan
aparte, sin recortar, para el análisis por longitud.

Uso: python3 -I build_fakedes.py <test.csv> <salida.jsonl> <salida_cortos.jsonl>
(test.csv: https://huggingface.co/datasets/mariagrandury/fake_news_corpus_spanish/resolve/main/test.csv)
"""
import csv
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sample_alia import trim, words  # noqa: E402


def main():
    src, out_path, short_path = sys.argv[1:4]
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    n_main = n_short = 0
    with open(out_path, "w", encoding="utf-8") as out, open(short_path, "w", encoding="utf-8") as short:
        for r in rows:
            text = re.sub(r"[ \t]+", " ", r["TEXT"]).strip()
            meta = {"source": r["SOURCE"], "category": r["CATEGORY"], "topic": r["TOPICS"],
                    "url": r["LINK"], "license": "CC BY 4.0 (FakeDeS 2021)", "register": "periodistico"}
            rec = {"question": f"fakedes:{r['ID']}", "meta": meta}
            if words(text) < 200:
                if words(text) >= 40:
                    rec["human_answers"] = [text]
                    short.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_short += 1
                continue
            t = trim(text)
            if not t:
                continue
            rec["human_answers"] = [t]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_main += 1
    print(f"Principal (200-320 palabras): {n_main} | cortos (40-199): {n_short}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
