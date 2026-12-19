#!/usr/bin/env python3
"""Corpus de ENTRENAMIENTO: resúmenes en español de tesis (y artículos) de repositorios DSpace 7, 2000-2021.

Usa la API REST pública de búsqueda de DSpace 7 (/server/api/discover/search/objects)
de varios repositorios universitarios de Perú, Colombia, Ecuador, Chile y España,
filtrando en el servidor por dc.date.issued:[2000 TO 2021] (fecha de emisión registrada;
pre-2022 estricto). Toma páginas aleatorias y como mucho 2 ítems por página (para
repartir entre facultades/años), con tope por repositorio. Se queda con ítems en
español cuyo dc.description.abstract en español tiene 60-300 palabras de prosa.
Solo metadatos (no se descargan PDF). No se guardan nombres de autores.
La UCSM queda fuera a propósito: ya aporta 150 resúmenes al pool de registro.

Reanudable: si la salida existe, se conservan sus filas y se salta lo ya visto.
Uso:
  python3 -I fetch_dspace_corpus.py <salida.jsonl> [--repos pucp,udea,...] [--per-repo 90]
      [--seed 1218] [--prior-workdir ~/workspace/iadetector-espanol-2026-12-18]
Salida (HC3): {"question": "dspace-corpus:<repo>:<uuid>", "human_answers": [resumen], "meta": {...}}
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MAX_W, MIN_W, YEAR_MAX, YEAR_MIN, get, is_prose, looks_spanish,  # noqa: E402
                    prior_files, prior_ids, structured, tidy_abstract, words)

# repositorio: (API, país, institución, página pública de ítem)
REPOS = {
    "pucp": ("https://repositorio.pucp.edu.pe/server/api", "PE", "Pontificia Universidad Católica del Perú"),
    "upc": ("https://repositorioacademico.upc.edu.pe/server/api", "PE", "Universidad Peruana de Ciencias Aplicadas"),
    "uncp": ("https://repositorio.uncp.edu.pe/server/api", "PE", "Universidad Nacional del Centro del Perú"),
    "unc_pe": ("https://repositorio.unc.edu.pe/server/api", "PE", "Universidad Nacional de Cajamarca"),
    "upch": ("https://repositorio.upch.edu.pe/server/api", "PE", "Universidad Peruana Cayetano Heredia"),
    "uniandes": ("https://repositorio.uniandes.edu.co/server/api", "CO", "Universidad de los Andes"),
    "udea": ("https://bibliotecadigital.udea.edu.co/server/api", "CO", "Universidad de Antioquia"),
    "javeriana": ("https://repository.javeriana.edu.co/server/api", "CO", "Pontificia Universidad Javeriana"),
    "uis": ("https://noesis.uis.edu.co/server/api", "CO", "Universidad Industrial de Santander"),
    "unab": ("https://repository.unab.edu.co/server/api", "CO", "Universidad Autónoma de Bucaramanga"),
    "puce": ("https://repositorio.puce.edu.ec/server/api", "EC", "Pontificia Universidad Católica del Ecuador"),
    "ucuenca": ("https://dspace.ucuenca.edu.ec/server/api", "EC", "Universidad de Cuenca"),
    "udec": ("https://repositorio.udec.cl/server/api", "CL", "Universidad de Concepción"),
    "idus": ("https://idus.us.es/server/api", "ES", "Universidad de Sevilla"),
    "uam": ("https://repositorio.uam.es/server/api", "ES", "Universidad Autónoma de Madrid"),
    "uv_es": ("https://roderic.uv.es/server/api", "ES", "Universitat de València"),
}
TYPE_FIELDS = ("dc.type", "dc.type.local", "dc.type.coar", "dc.type.other", "dc.type.driver", "dc.type.spa",
               "thesis.degree.level", "thesis.degree.name", "dc.description.degree", "dc.description.degreelevel",
               "dc.description.degreename")
THESIS = re.compile(r"thesis|tesis|trabajo (de|final de) grado|trabajo fin|fin de (carrera|grado|m[áa]ster)|"
                    r"bachiller|licenciatur|maestr|master|doctor|pregrado|t[íi]tulo profesional|monograf|"
                    r"c_7a1f|c_bdcc|c_db06|c_46ec", re.I)
ARTICLE = re.compile(r"\barticle\b|art[íi]culo|c_6501|c_2df8fbb1|c_dcae04bc", re.I)
CONFERENCE = re.compile(r"conference|congreso|ponencia|c_5794|c_c94f", re.I)
REJECT = re.compile(r"book|libro|cap[íi]tulo|report|informe|working ?paper|documento de trabajo|rese[ñn]a|dataset|"
                    r"image|imagen|video|sound|audio|map|patent|lecture|presentation|c_18cf|c_93fc|c_3248", re.I)
LANG_OK = {"spa", "es", "es_es", "es_pe", "es_co", "es_ec", "es_cl", "español", "spanish"}


def search(api, page, size):
    q = urllib.parse.quote(f"dc.date.issued:[{YEAR_MIN} TO {YEAR_MAX}]")
    d = json.loads(get(f"{api}/discover/search/objects?query={q}&dsoType=ITEM&size={size}&page={page}"))
    sr = d["_embedded"]["searchResult"]
    return sr["page"]["totalPages"], [o["_embedded"]["indexableObject"] for o in sr["_embedded"]["objects"]]


def vals(md, k):
    return [x.get("value") or "" for x in md.get(k, [])]


def doc_type(md):
    raw = " | ".join(v for k in TYPE_FIELDS for v in vals(md, k))
    if THESIS.search(raw) or any(k.startswith("thesis.degree") for k in md):
        return "tesis", raw
    if CONFERENCE.search(raw):
        return "ponencia", raw
    if ARTICLE.search(raw):
        return "articulo", raw
    if REJECT.search(raw):
        return "rechazado", raw
    return "desconocido", raw


def year_of(md, key):
    ys = []
    for v in vals(md, key):
        ys += [int(y) for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", v)]
    return min(ys) if ys else None


def spanish_abstract(md):
    for a in md.get("dc.description.abstract", []):
        lang = (a.get("language") or "").lower()
        if lang.startswith("en") or lang.startswith("pt") or lang.startswith("ca"):
            continue
        t, trimmed = tidy_abstract(a.get("value") or "")
        if t and looks_spanish(t):
            return t, trimmed
    return "", False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repos", default=",".join(REPOS))
    ap.add_argument("--per-repo", type=int, default=90)
    ap.add_argument("--per-page", type=int, default=2)
    ap.add_argument("--page-size", type=int, default=20)
    ap.add_argument("--max-pages", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--prior-workdir")
    args = ap.parse_args()
    if args.prior_workdir:
        args.exclude += [str(f) for f in prior_files(args.prior_workdir, Path(__file__).resolve().parent.parent)]
    excluded = set()
    for p in args.exclude:
        excluded |= prior_ids(p)
    done, seen = [], set()
    if Path(args.out).exists():
        done = [json.loads(l) for l in open(args.out, encoding="utf-8") if l.strip()]
        seen = {r["question"].split(":")[-1] for r in done}
    out = open(args.out, "a", encoding="utf-8")
    log = open(args.out + ".log", "a", encoding="utf-8")
    for repo in args.repos.split(","):
        api, country, inst = REPOS[repo]
        rng = random.Random(f"{args.seed}:{repo}")
        kept = sum(1 for r in done if r["meta"]["repo"] == repo)
        if kept >= args.per_repo:
            print(f"{repo}: ya completo ({kept})", file=sys.stderr)
            continue
        try:
            total_pages, _ = search(api, 0, args.page_size)
        except Exception as e:  # noqa: BLE001
            print(f"{repo}: inaccesible ({e})", file=sys.stderr, flush=True)
            log.write(json.dumps({"repo": repo, "error": str(e)}) + "\n")
            continue
        pages = list(range(total_pages))
        rng.shuffle(pages)
        reasons, n_pages, errors = {}, 0, 0
        for page in pages[: args.max_pages]:
            if kept >= args.per_repo or errors >= 8:
                break
            try:
                _, items = search(api, page, args.page_size)
            except Exception as e:  # noqa: BLE001
                errors += 1
                reasons["error_http"] = reasons.get("error_http", 0) + 1
                time.sleep(args.sleep * 3)
                continue
            finally:
                time.sleep(args.sleep)
            n_pages += 1
            rng.shuffle(items)
            taken = 0
            for it in items:
                if taken >= args.per_page or kept >= args.per_repo:
                    break
                uid = it["uuid"]
                if uid in excluded or uid in seen:
                    continue
                seen.add(uid)
                md = it["metadata"]
                langs = {v.lower() for v in vals(md, "dc.language.iso") + vals(md, "dc.language")}
                year = year_of(md, "dc.date.issued")
                dtype, rawtype = doc_type(md)
                why = None
                if langs and not (langs & LANG_OK):
                    why = "idioma"
                elif year is None or not (YEAR_MIN <= year <= YEAR_MAX):
                    why = "año"
                elif dtype == "rechazado":
                    why = "tipo"
                es, trimmed = ("", False) if why else spanish_abstract(md)
                n = words(es)
                if not why and not es:
                    why = "sin_resumen_es"
                elif not why and not (MIN_W <= n <= MAX_W):
                    why = "longitud"
                elif not why and not is_prose(es):
                    why = "no_prosa"
                if why:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                lic = [v for k in ("dc.rights.uri", "dc.rights.license", "dc.rights.creativecommons", "dc.rights")
                       for v in vals(md, k) if v and "openAccess" not in v and "access_right" not in v]
                handle = it.get("handle")
                row = {"question": f"dspace-corpus:{repo}:{uid}", "human_answers": [es],
                       "meta": {"source_kind": "dspace", "source": f"dspace:{repo}", "repo": repo,
                                "institution": inst, "country": country, "group": f"repo:{repo}",
                                "title": it.get("name") or "", "year": year,
                                "date_basis": "dc.date.issued", "date_issued_raw": vals(md, "dc.date.issued")[:1],
                                "accessioned_year": year_of(md, "dc.date.accessioned"),
                                "doc_type": dtype, "type_raw": rawtype[:160],
                                "discipline": (vals(md, "thesis.degree.discipline") + vals(md, "dc.publisher.program")
                                               + [""])[0][:120],
                                "license": " | ".join(dict.fromkeys(lic))[:200] or "no declarada",
                                "url": f"https://hdl.handle.net/{handle}" if handle else f"{api}/core/items/{uid}",
                                "structured": structured(es), "trimmed": trimmed, "words": n,
                                "register": "resumen_tesis" if dtype == "tesis" else "resumen_academico"}}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                kept += 1
                taken += 1
        msg = {"repo": repo, "kept": kept, "pages": n_pages, "total_pages": total_pages, "rejected": reasons}
        log.write(json.dumps(msg, ensure_ascii=False) + "\n")
        log.flush()
        print(f"{repo}: {kept} (páginas {n_pages}/{total_pages}) rechazos={reasons}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
