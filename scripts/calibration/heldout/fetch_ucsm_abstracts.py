#!/usr/bin/env python3
"""Held-out humano CORTO y nativo de registro estudiantil: resúmenes de tesis de la UCSM (2016-2021).

El resumen de una tesis de pregrado lo escribe el propio egresado (revisado por
su asesor) y es corto por naturaleza (~100-250 palabras): es lo más parecido a
un texto breve de estudiante peruano anterior a los LLM de uso masivo que se
puede obtener con procedencia clara. Fuente: metadato dc.description.abstract de
la API REST pública DSpace 7 del Repositorio UCSM (no se descargan PDF).
Licencia habitual: CC BY-NC-ND 4.0 → los textos NO se commitean; este script los
reconstruye. Se excluyen las tesis ya usadas en human_ucsm_tesis.jsonl.

Uso: python3 -I fetch_ucsm_abstracts.py <salida.jsonl> [--n 150] [--seed 5]
         [--exclude heldout/human_ucsm_tesis.jsonl]
Held-out (dev/test): --n 150 --seed 5 --exclude human_ucsm_tesis.jsonl.
Pool de ENTRENAMIENTO disjunto: --n 150 --seed 9 --exclude human_ucsm_tesis.jsonl
  --exclude human_ucsm_resumenes.jsonl.
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.request

API = "https://repositorio.ucsm.edu.pe/server/api"
UA = {"User-Agent": "IAdetector-research/1.0 (evaluacion de deteccion en espanol)"}
MIN_W, MAX_W = 60, 200


def get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read())


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def unwrap(t):
    """Deshace los saltos de línea del PDF (renglones) conservando los párrafos."""
    t = re.sub(r"-\n(?=[a-záéíóúñ])", "", t)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    if len(paras) == 1:  # sin líneas en blanco: un renglón que acaba en punto cierra párrafo
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"(?<=[.:])\s*\n", t)]
    return "\n\n".join(p for p in paras if p)


def looks_spanish(t):
    w = re.findall(r"[a-záéíóúñ]+", t.lower())
    es = sum(x in ("el", "la", "de", "que", "los", "las", "en", "del", "se", "y") for x in w)
    en = sum(x in ("the", "of", "and", "to", "is", "was", "in", "this", "that") for x in w)
    return es > 3 * max(en, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--exclude", action="append", default=[])
    args = ap.parse_args()
    excluded = set()
    for path in args.exclude:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                excluded.add(json.loads(line)["question"].split(":")[-1])
    rng = random.Random(args.seed)
    q = "dc.date.issued:%5B2016%20TO%202021%5D"
    total_pages = get(f"{API}/discover/search/objects?query={q}&dsoType=ITEM&size=20")[
        "_embedded"]["searchResult"]["page"]["totalPages"]
    pages = list(range(total_pages))
    rng.shuffle(pages)
    kept = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for page in pages:
            if kept >= args.n:
                break
            try:
                objs = get(f"{API}/discover/search/objects?query={q}&dsoType=ITEM&size=20&page={page}")[
                    "_embedded"]["searchResult"]["_embedded"]["objects"]
                time.sleep(0.5)
            except Exception as e:
                print(f"  página {page}: {e}", file=sys.stderr)
                continue
            rng.shuffle(objs)
            taken = 0
            for o in objs:
                if taken >= 2 or kept >= args.n:
                    break
                item = o["_embedded"]["indexableObject"]
                if item["uuid"] in excluded:
                    continue
                md = item["metadata"]
                val = lambda k: (md.get(k) or [{"value": ""}])[0]["value"]
                if val("thesis.degree.level") not in ("Título Profesional", "Bachiller") or val("dc.language.iso") != "spa":
                    continue
                abstracts = [unwrap(a["value"]) for a in md.get("dc.description.abstract", [])]
                es = next((a for a in abstracts if looks_spanish(a)), None)
                if not es or not (MIN_W <= words(es) <= MAX_W) or es.count(".") < 2:
                    continue
                structured = bool(re.search(r"\b(Objetivos?|M[ée]todos?|Resultados|Conclusi[óo]n(es)?)\s*:", es))
                out.write(json.dumps({"question": f"ucsm-abs:{item['uuid']}", "human_answers": [es],
                                      "meta": {"title": item["name"], "year": val("dc.date.issued")[:4],
                                               "degree": val("thesis.degree.level"),
                                               "discipline": val("thesis.degree.discipline"),
                                               "license": val("dc.rights.uri"), "structured": structured,
                                               "url": f"https://repositorio.ucsm.edu.pe/items/{item['uuid']}",
                                               "register": "resumen_tesis_pregrado"}},
                                     ensure_ascii=False) + "\n")
                out.flush()
                kept += 1
                taken += 1
        print(f"resúmenes UCSM: {kept}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
