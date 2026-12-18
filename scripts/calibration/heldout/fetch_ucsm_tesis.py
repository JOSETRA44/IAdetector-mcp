#!/usr/bin/env python3
"""Held-out humano de registro estudiantil: tesis de pregrado de la UCSM (Arequipa), 2016-2021.

Para medir falsos positivos en el texto que de verdad escribe un estudiante
universitario peruano (introducciones de tesis de «Título Profesional», con sus
fórmulas: «el presente trabajo», «cabe resaltar», «en tal sentido»…), anteriores
a los LLM de uso masivo. Fuente: API REST pública DSpace 7 del Repositorio de la
Universidad Católica de Santa María (repositorio.ucsm.edu.pe). Licencia habitual
de las tesis: CC BY-NC-ND 4.0 → los textos NO se commitean; este script los
reconstruye (se registra el uuid y la licencia de cada tesis).

Extrae, del PDF, la sección INTRODUCCIÓN (la del cuerpo, no la del índice):
párrafos de prosa contiguos, recortados en límite de oración a 200-320 palabras.
Uso: python3 -I fetch_ucsm_tesis.py <salida.jsonl> [--n 40] [--seed 3]
Requiere pdftotext (poppler-utils).
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sample_alia import trim, words  # noqa: E402

API = "https://repositorio.ucsm.edu.pe/server/api"
UA = {"User-Agent": "IAdetector-research/1.0 (evaluacion de deteccion en espanol)"}


def get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def getj(url):
    return json.loads(get(url))


def pdf_intro(pdf_bytes):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.pdf")
        open(p, "wb").write(pdf_bytes)
        txt = subprocess.run(["pdftotext", "-f", "1", "-l", "40", p, "-"],
                             capture_output=True, text=True, timeout=120).stdout
    txt = re.sub(r"-\n(?=[a-záéíóúñ])", "", txt)          # des-guionado
    paras = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n", txt)]
    for i, p in enumerate(paras):
        if re.fullmatch(r"(CAP[IÍ]TULO\s+\w+\.?\s*)?INTRODUCCI[OÓ]N\.?", p, flags=re.I):
            body = []
            for q in paras[i + 1:]:
                if re.search(r"\.{4,}|…{2,}", q):        # renglón de índice
                    body = []
                    break
                if words(q) < 25 or re.fullmatch(r"[\dIVXivx]+", q):  # nº de página, títulos
                    if words(" ".join(body)) >= 200:
                        break
                    continue
                body.append(q)
                if words(" ".join(body)) >= 330:
                    break
            if words(" ".join(body)) >= 200:
                return trim(" ".join(body))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    q = "dc.date.issued:%5B2016%20TO%202021%5D"
    total_pages = getj(f"{API}/discover/search/objects?query={q}&dsoType=ITEM&size=20")[
        "_embedded"]["searchResult"]["page"]["totalPages"]
    pages = list(range(total_pages))
    rng.shuffle(pages)
    kept = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for page in pages:
            if kept >= args.n:
                break
            try:
                objs = getj(f"{API}/discover/search/objects?query={q}&dsoType=ITEM&size=20&page={page}")[
                    "_embedded"]["searchResult"]["_embedded"]["objects"]
            except Exception as e:  # timeouts del servidor: se salta la página
                print(f"  página {page}: {e}", file=sys.stderr)
                continue
            item = objs[rng.randrange(len(objs))]["_embedded"]["indexableObject"]
            md = item["metadata"]
            val = lambda k: (md.get(k) or [{"value": ""}])[0]["value"]
            if val("thesis.degree.level") not in ("Título Profesional", "Bachiller") or val("dc.language.iso") != "spa":
                continue
            try:
                bundles = getj(item["_links"]["bundles"]["href"])["_embedded"]["bundles"]
                orig = [b for b in bundles if b["name"] == "ORIGINAL"]
                if not orig:
                    continue
                bits = getj(orig[0]["_links"]["bitstreams"]["href"])["_embedded"]["bitstreams"]
                pdfs = [b for b in bits if b["name"].lower().endswith(".pdf") and b["sizeBytes"] < 25_000_000]
                if not pdfs:
                    continue
                text = pdf_intro(get(pdfs[0]["_links"]["content"]["href"], timeout=180))
                time.sleep(1.0)
            except Exception as e:
                print(f"  {item['uuid']}: {e}", file=sys.stderr)
                continue
            if not text:
                continue
            out.write(json.dumps({"question": f"ucsm:{item['uuid']}", "human_answers": [text],
                                  "meta": {"title": item["name"], "year": val("dc.date.issued")[:4],
                                           "degree": val("thesis.degree.level"),
                                           "license": val("dc.rights.uri"),
                                           "url": f"https://repositorio.ucsm.edu.pe/items/{item['uuid']}",
                                           "register": "tesis_pregrado"}}, ensure_ascii=False) + "\n")
            out.flush()
            kept += 1
            print(f"  [{kept}] {val('dc.date.issued')[:4]} {item['name'][:60]} | {words(text)} pal.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
