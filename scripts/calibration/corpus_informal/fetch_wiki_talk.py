#!/usr/bin/env python3
"""Descarga páginas de discusión de artículos de es.wikipedia.org en su revisión anterior a 2022-11-01.

Fuente del corpus humano INFORMAL (fase informal, 2026-12-19). Textos CC BY-SA 3.0/4.0
(https://es.wikipedia.org/wiki/Wikipedia:Derechos_de_autor); se usan fuera del repo y con
atribución por página y revisión en el manifiesto.

Dos pasos, ambos con la API de MediaWiki, en serie (sin paralelismo), con pausa entre
peticiones, `maxlag=5` y User-Agent identificable:

  list   lista todas las páginas del espacio Discusión (ns=1), no redirecciones, de tamaño
         actual ≥ --min-size bytes (list=allpages, apminsize). Guarda títulos y pageid.
  fetch  ordena las páginas por sha1(semilla:página base) —una página base agrupa la discusión
         y sus archivos «/Archivo …»— y descarga, para las primeras --max-base páginas base,
         la última revisión con fecha < 2022-11-01T00:00:00Z (prop=revisions, rvstart, rvdir=older).
         Es reanudable: salta lo ya descargado.

El texto crudo contiene firmas con nombres de usuario: se guarda solo como caché local de
construcción (build_informal.py anonimiza y la caché puede borrarse; cada revisión se puede
volver a descargar por su revid).

Uso:
  python3 -I fetch_wiki_talk.py list  <out_dir> [--min-size 20000]
  python3 -I fetch_wiki_talk.py fetch <out_dir> [--max-base 700] [--seed 1219] [--pause 1.0]
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://es.wikipedia.org/w/api.php"
UA = {"User-Agent": "IAdetector-research/1.0 (corpus informal es, discusiones pre-2022; "
                    "https://github.com/JOSETRA44/IAdetector) python-urllib"}
CUTOFF = "2022-11-01T00:00:00Z"


def api(params, tries=5, pause=1.0):
    p = dict(params, format="json", formatversion="2", maxlag="5")
    url = API + "?" + urllib.parse.urlencode(p)
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                data = json.load(r)
            if "error" in data and data["error"].get("code") == "maxlag":
                time.sleep(5 * (i + 1))
                continue
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(pause * 5 * (i + 1))
    raise RuntimeError(f"fallo API tras {tries} intentos: {last}")


def base_of(title):
    t = title.split(":", 1)[1] if ":" in title else title
    return t.split("/")[0].strip()


def cmd_list(out, min_size, pause):
    path = out / "talk_pages.jsonl"
    n = 0
    cont = {}
    with open(path, "w", encoding="utf-8") as f:
        while True:
            d = api({"action": "query", "list": "allpages", "apnamespace": 1, "apminsize": min_size,
                     "aplimit": 500, "apfilterredir": "nonredirects", **cont})
            for x in d["query"]["allpages"]:
                f.write(json.dumps({"pageid": x["pageid"], "title": x["title"]}, ensure_ascii=False) + "\n")
                n += 1
            if "continue" not in d:
                break
            cont = {"apcontinue": d["continue"]["apcontinue"], "continue": d["continue"]["continue"]}
            print(f"  {n} páginas…", flush=True)
            time.sleep(pause)
    print(f"Listadas {n} páginas de discusión (ns=1, ≥{min_size} bytes) → {path}")


def cmd_fetch(out, max_base, seed, pause):
    pages = [json.loads(l) for l in open(out / "talk_pages.jsonl", encoding="utf-8")]
    by_base = {}
    for p in pages:
        by_base.setdefault(base_of(p["title"]), []).append(p)
    order = sorted(by_base, key=lambda b: hashlib.sha1(f"{seed}:{b}".encode("utf-8")).hexdigest())[:max_base]
    raw = out / "raw_revisions.jsonl"
    done = set()
    if raw.exists():
        done = {json.loads(l)["pageid"] for l in open(raw, encoding="utf-8") if l.strip()}
    todo = [p for b in order for p in sorted(by_base[b], key=lambda x: x["title"]) if p["pageid"] not in done]
    print(f"{len(by_base)} páginas base; seleccionadas {len(order)}; páginas a descargar {len(todo)} "
          f"(ya hechas {len(done)})", flush=True)
    with open(raw, "a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            try:
                d = api({"action": "query", "prop": "revisions", "pageids": p["pageid"],
                         "rvprop": "ids|timestamp|content", "rvslots": "main", "rvlimit": 1, "rvstart": CUTOFF,
                         "rvdir": "older"})
            except RuntimeError as e:  # se registra y se sigue; la página queda fuera del corpus
                print(f"  FALLO {p['title']}: {e}", flush=True)
                f.write(json.dumps({"pageid": p["pageid"], "title": p["title"], "base": base_of(p["title"]),
                                    "revid": None, "timestamp": None, "content": "", "error": str(e)},
                                   ensure_ascii=False) + "\n")
                f.flush()
                continue
            pg = d["query"]["pages"][0]
            revs = pg.get("revisions") or []
            rec = {"pageid": p["pageid"], "title": pg.get("title", p["title"]), "base": base_of(p["title"])}
            if revs:
                rv = revs[0]
                rec.update(revid=rv["revid"], timestamp=rv["timestamp"], content=rv["slots"]["main"].get("content", ""))
            else:
                rec.update(revid=None, timestamp=None, content="")  # página creada después del corte
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(pause)
    print("Descarga terminada.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "fetch"])
    ap.add_argument("out_dir")
    ap.add_argument("--min-size", type=int, default=20000)
    ap.add_argument("--max-base", type=int, default=700)
    ap.add_argument("--seed", type=int, default=1219)
    ap.add_argument("--pause", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "list":
        cmd_list(out, a.min_size, a.pause)
    else:
        cmd_fetch(out, a.max_base, a.seed, a.pause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
