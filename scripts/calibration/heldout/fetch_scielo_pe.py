#!/usr/bin/env python3
"""Held-out humano de registro académico: artículos de SciELO Perú publicados ≤2021.

Para medir falsos positivos en prosa académica formal moderna (el registro de un
trabajo universitario), que el corpus de entrenamiento no tiene. Usa la API
pública ArticleMeta de SciELO para listar artículos de la colección «per», se
queda con artículos en español publicados entre 2010 y 2021 (antes de los LLM de
uso masivo) y extrae de cada uno un fragmento contiguo de 200-320 palabras de la
introducción (párrafos de prosa; se descartan resumen, tablas y referencias).
Registra la licencia que declara cada página (enlace creativecommons.org).

Los textos NO se commitean (licencias por artículo, algunas NC): este script los
reconstruye. Uso:
  python3 -I fetch_scielo_pe.py <salida.jsonl> [--n 80] [--seed 7]
Salida: una línea por artículo {"question": pid, "human_answers": [texto],
"meta": {...}} (formato HC3, apto para tools/IAdetector.Calibration).
"""
import argparse
import html
import json
import random
import re
import sys
import time
import urllib.request

API = "http://articlemeta.scielo.org/api/v1"
UA = {"User-Agent": "IAdetector-research/1.0 (evaluacion de deteccion en espanol)"}


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_ids(limit_total):
    ids, offset = [], 0
    while len(ids) < limit_total:
        url = (f"{API}/article/identifiers/?collection=per&from=2012-01-01"
               f"&until=2022-03-31&limit=1000&offset={offset}")
        objs = json.loads(get(url))["objects"]
        if not objs:
            break
        ids += [o["code"] for o in objs]
        offset += 1000
    return ids


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def clean(p):
    p = re.sub(r"<[^>]+>", " ", p)
    p = html.unescape(p)
    return re.sub(r"\s+", " ", p).strip()


def extract(page):
    """Fragmento de la introducción + licencia declarada."""
    try:
        text = page.decode("utf-8")
    except UnicodeDecodeError:
        text = page.decode("iso-8859-1")
    lic = re.search(r"creativecommons\.org/licenses/([a-z\-]+)/([\d.]+)", text)
    license_ = f"CC {lic.group(1).upper()} {lic.group(2)}" if lic else "no declarada"
    paras = [clean(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", text, flags=re.S | re.I)]
    start = None
    for i, p in enumerate(paras):
        if re.fullmatch(r"(\d+\.?\s*)?(INTRODUCCI[ÓO]N|Introducci[óo]n)\.?", p.strip()):
            start = i + 1
            break
    if start is None:
        return None, license_
    chunk = []
    for p in paras[start:]:
        if words(p) < 35:  # títulos de sección, pies de tabla
            if chunk:
                break
            continue
        if re.search(r"https?://|doi\.org|\bet al\.,? \(\d{4}\)\.", p) and words(p) < 60:
            break
        chunk.append(p)
        if words(" ".join(chunk)) >= 200:
            break
    sample = " ".join(chunk)
    n = words(sample)
    if n < 200:
        return None, license_
    if n > 320:  # recortar en límite de oración
        sents = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡])", sample)
        acc = []
        for s in sents:
            if words(" ".join(acc + [s])) > 320 and words(" ".join(acc)) >= 200:
                break
            acc.append(s)
        sample = " ".join(acc)
    return sample, license_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    ids = list_ids(12000)
    print(f"Identificadores listados: {len(ids)}", file=sys.stderr)
    random.Random(args.seed).shuffle(ids)
    per_journal, kept = {}, 0
    with open(args.out, "w", encoding="utf-8") as out:
        for pid in ids:
            if kept >= args.n:
                break
            issn = pid[1:10]
            if per_journal.get(issn, 0) >= 3:
                continue
            try:
                meta = json.loads(get(f"{API}/article/?code={pid}&collection=per&format=xylose"))
                art = meta["article"]
                lang = art.get("v40", [{}])[0].get("_")
                year = int(str(meta.get("publication_year") or art.get("v65", [{}])[0].get("_", "0"))[:4])
                if lang != "es" or not (2010 <= year <= 2021):
                    continue
                url = (meta.get("fulltexts") or {}).get("html", {}).get("es")
                if not url:
                    continue
                sample, license_ = extract(get(url))
                time.sleep(0.5)
            except Exception as e:  # red, HTML raro: se salta
                print(f"  {pid}: {e}", file=sys.stderr)
                continue
            if not sample:
                continue
            journal = (meta.get("title", {}).get("v100") or [{"_": "?"}])[0]["_"]
            title = (art.get("v12") or [{"_": "?"}])[0]["_"]
            out.write(json.dumps({"question": pid, "human_answers": [sample],
                                  "meta": {"journal": journal, "title": title, "year": year,
                                           "url": url, "license": license_,
                                           "register": "academico"}},
                                 ensure_ascii=False) + "\n")
            out.flush()
            per_journal[issn] = per_journal.get(issn, 0) + 1
            kept += 1
            print(f"  [{kept}] {year} {journal[:40]} | {license_} | {words(sample)} palabras", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
