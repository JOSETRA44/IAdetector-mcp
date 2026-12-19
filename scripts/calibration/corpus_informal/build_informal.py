#!/usr/bin/env python3
"""Construye el corpus humano INFORMAL: comentarios de discusiones de es.wikipedia pre-2022-11.

Pasos (deterministas, semilla --seed; criterios fijados antes de medir nada con modelos):
  1. Lee las revisiones crudas (fetch_wiki_talk.py): la última revisión de cada página
     de discusión con fecha < 2022-11-01. Todo su texto existía antes del corte.
  2. Separa comentarios firmados (marca de tiempo de firma «hh:mm d mes aaaa (UTC)») y
     corta la firma desde el último enlace de usuario. Sin firma reconocible → fuera.
     Fecha de firma 2001-01-01..2022-10-31.
  3. Limpia el wikitexto y ANONIMIZA descartando: cualquier mención a usuarios (enlaces
     de usuario, plantillas de ping, @usuario), nombres de usuario firmantes de la página
     que aparezcan en el cuerpo, IPs, correos y teléfonos. Se descarta en vez de sustituir
     para no dejar marcas artificiales («[usuario]») que el modelo podría aprender.
  4. Filtros: 60-300 palabras, español, ≥1 signo de fin de frase, ≥ 1 marcador
     conversacional (1.ª/2.ª persona, saludo, pregunta…) para excluir citas pegadas de
     libros/artículos, ≤ 40 % del texto entre comillas, sin citas en bloque/tablas/código,
     firmantes cuyo nombre termina en «bot» y mensajes automáticos fuera.
  5. Solape con TODOS los conjuntos previos (id, hash normalizado, shingles de 5 palabras:
     Jaccard ≥ 0,5 o contención ≥ 0,6; mismos umbrales que el corpus de resúmenes) y
     duplicados internos (mismo criterio) → fuera.
  6. Tope ≤ --per-base comentarios por página base (discusión + sus archivos), por hash.
  7. Partición POR PÁGINA BASE entera: validación = páginas base con
     sha1(semilla:base) en el --val-frac inferior; resto train.

Salida en <out_dir>: corpus.jsonl (HC3 + meta, CON texto, fuera del repo),
manifest.jsonl (sin texto), retirados_resumen.txt, build_report.txt.

Uso: python3 -I build_informal.py <out_dir> <raw_revisions.jsonl> --prior-workdir <W> [--seed 1219]
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "corpus"))
from common import length_band, looks_spanish, norm_hash, raw_hash, words  # noqa: E402
from dedup import CONTAIN_THR, JACCARD_THR, OverlapIndex  # noqa: E402
from informal_common import (BOT_TEXT_RE, CONVERSATIONAL_RE, CUTOFF, clean_wikitext, fakedes_texts,  # noqa: E402
                             iter_prior_texts, prior_files_all, split_comments, users_in)

LICENSE = "CC BY-SA 3.0/4.0 (Wikipedia en español; autoría: historial de la página)"
MIN_W, MAX_W = 60, 300


def h(seed, s):
    return hashlib.sha1(f"{seed}:{s}".encode("utf-8")).hexdigest()


def quoted_share(t):
    q = sum(len(x) for x in re.findall(r"«[^»]*»|\"[^\"]*\"|“[^”]*”", t))
    return q / max(len(t), 1)


def build_prior_index(workdir, repo_calib):
    idx = OverlapIndex()
    per_file = {}
    for f in prior_files_all(workdir, repo_calib):
        n = 0
        for rid, text, title in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text, None)
            n += 1
        per_file[f"{f.parent.name}/{f.name}"] = n
    fk = fakedes_texts(workdir)
    for rid, text, _ in fk:
        idx.add(rid, text, None)
    per_file["descargas/fakedes/test.csv"] = len(fk)
    return idx, per_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("raw")
    ap.add_argument("--prior-workdir", required=True)
    ap.add_argument("--seed", type=int, default=1219)
    ap.add_argument("--per-base", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.35)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = []

    def say(s=""):
        print(s, flush=True)
        rep.append(s)

    pages = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]
    pages = [p for p in pages if p.get("revid") and p["timestamp"] < "2022-11-01T00:00:00Z"]
    say(f"Revisiones crudas con fecha < 2022-11-01: {len(pages)} páginas de {len({p['base'] for p in pages})} "
        f"páginas base")
    drop = Counter()
    cands = []
    # alias de firmantes de TODAS las páginas con aspecto de alias (dígito, mayúscula interior,
    # guion bajo): si aparecen en cualquier cuerpo, fuera (menciones sin enlace a otros usuarios)
    handles = set()
    for p in pages:
        for _, _, _, sig, _ in split_comments(p["content"]):
            for u in users_in(sig or ""):
                if len(u) >= 4 and (re.search(r"\d", u) or re.search(r"[a-záéíóúñ][A-ZÁÉÍÓÚÑ]", u)):
                    handles.add(u)
    hs = sorted(handles, key=len, reverse=True)
    handle_re = re.compile(r"(?<!\w)(" + "|".join(re.escape(x) for x in hs) + r")(?!\w)", re.I) if hs else None
    say(f"Alias de firmantes (global) usados para filtrar menciones sin enlace: {len(hs)}")
    for p in pages:
        coms = split_comments(p["content"])
        signers = set()
        for _, _, body, sig, _ in coms:
            if sig:
                signers |= users_in(sig)
        names = sorted({s for s in signers if len(s) >= 4}, key=len, reverse=True)
        name_re = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.I) if names else None
        for ci, si, body, sig, date in coms:
            drop["comentarios firmados (marca de tiempo)"] += 1
            if body is None:
                drop["x sin firma de usuario reconocible"] += 1
                continue
            if date is None or not (2001 <= date.year) or date >= CUTOFF:
                drop["x fecha de firma fuera de 2001..2022-10"] += 1
                continue
            sig_users = users_in(sig)
            if any(u.lower().endswith("bot") for u in sig_users) or BOT_TEXT_RE.search(body):
                drop["x bot o mensaje automático"] += 1
                continue
            text, why = clean_wikitext(body)
            if name_re and name_re.search(text):
                why.append("nombre_de_firmante_en_cuerpo")
            elif handle_re and handle_re.search(text):
                why.append("alias_de_usuario_en_cuerpo")
            if why:
                drop["x anonimización/cita: " + why[0]] += 1
                continue
            n = words(text)
            if not (MIN_W <= n <= MAX_W):
                drop["x longitud fuera de 60-300"] += 1
                continue
            if not looks_spanish(text):
                drop["x no español"] += 1
                continue
            if not re.search(r"[.?!]", text):
                drop["x sin fin de frase"] += 1
                continue
            if not CONVERSATIONAL_RE.search(text):
                drop["x sin marcador conversacional"] += 1
                continue
            if quoted_share(text) > 0.4:
                drop["x > 40 % entre comillas"] += 1
                continue
            letters = sum(c.isalpha() for c in text)
            if letters / max(len(text), 1) < 0.6:
                drop["x pocos caracteres alfabéticos"] += 1
                continue
            cands.append({"question": f"wikidisc:{p['pageid']}:{p['revid']}:{ci}", "human_answers": [text],
                          "chatgpt_answers": [],
                          "meta": {"source": "eswiki-discusion", "page_title": p["title"], "base_page": p["base"],
                                   "pageid": p["pageid"], "revid": p["revid"], "rev_timestamp": p["timestamp"],
                                   "comment_index": ci, "section_index": si,
                                   "comment_date": date.strftime("%Y-%m-%d"), "year": date.year, "words": n,
                                   "license": LICENSE,
                                   "url": f"https://es.wikipedia.org/w/index.php?oldid={p['revid']}",
                                   "history_url": f"https://es.wikipedia.org/w/index.php?curid={p['pageid']}"
                                                  f"&action=history"}})
    say("Embudo de comentarios:")
    for k, v in drop.items():
        say(f"  {k}: {v}")
    say(f"Candidatos tras filtros y anonimización: {len(cands)} de {len({c['meta']['base_page'] for c in cands})} "
        f"páginas base")

    idx, per_file = build_prior_index(args.prior_workdir, HERE.parent)
    say(f"Conjuntos previos indexados: {len(per_file)} archivos, {sum(per_file.values())} textos")
    for k, v in per_file.items():
        say(f"    {k}: {v}")
    clean, hits = [], Counter()
    for r in cands:
        reasons, j, c, _ = idx.check(r["human_answers"][0], None, None)
        if reasons:
            for k, _ in reasons:
                hits[k] += 1
            continue
        r["meta"]["max_prior_jaccard"] = round(j, 3)
        r["meta"]["max_prior_containment"] = round(c, 3)
        clean.append(r)
    say(f"Retirados por solape con conjuntos previos: {len(cands) - len(clean)} (motivos: {dict(hits)})")

    clean.sort(key=lambda r: h(args.seed, r["question"]))
    internal = OverlapIndex()
    uniq, ih = [], Counter()
    for r in clean:
        reasons, j, c, _ = internal.check(r["human_answers"][0], None, None)
        if reasons:
            for k, _ in reasons:
                ih[k] += 1
            continue
        internal.add(r["question"], r["human_answers"][0])
        uniq.append(r)
    say(f"Retirados por duplicado interno: {len(clean) - len(uniq)} (motivos: {dict(ih)})")

    per_base, kept = Counter(), []
    for r in uniq:
        b = r["meta"]["base_page"]
        if per_base[b] >= args.per_base:
            continue
        per_base[b] += 1
        kept.append(r)
    say(f"Tras tope ≤ {args.per_base} por página base: {len(kept)} de {len(per_base)} páginas base")

    for r in kept:
        m = r["meta"]
        m["split"] = "validacion" if int(h(args.seed, "split:" + m["base_page"])[:8], 16) / 16 ** 8 < args.val_frac \
            else "train"
        m["length_band"] = length_band(m["words"])
        m["sha256"] = raw_hash(r["human_answers"][0])
        m["sha256_norm"] = norm_hash(r["human_answers"][0])
    kept.sort(key=lambda r: (r["meta"]["split"], r["meta"]["base_page"], r["question"]))
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fields = ["split", "base_page", "page_title", "pageid", "revid", "rev_timestamp", "comment_index",
              "section_index", "comment_date", "year", "words", "length_band", "license", "url", "history_url",
              "max_prior_jaccard", "max_prior_containment", "sha256", "sha256_norm"]
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps({"id": r["question"], **{k: r["meta"][k] for k in fields}}, ensure_ascii=False) + "\n")

    tr = [r for r in kept if r["meta"]["split"] == "train"]
    va = [r for r in kept if r["meta"]["split"] == "validacion"]
    btr, bva = {r["meta"]["base_page"] for r in tr}, {r["meta"]["base_page"] for r in va}
    say(f"\nCORPUS FINAL: {len(kept)} comentarios | train {len(tr)} ({len(btr)} páginas base) | "
        f"validación {len(va)} ({len(bva)} páginas base) | páginas a ambos lados: {len(btr & bva)}")
    say(f"Umbrales de solape: Jaccard ≥ {JACCARD_THR}, contención ≥ {CONTAIN_THR}; semilla {args.seed}")
    by = defaultdict(Counter)
    for r in kept:
        m = r["meta"]
        by["año"][str(m["year"])] += 1
        by["tramo"][m["length_band"]] += 1
        by["partición×tramo"][f"{m['split']}:{m['length_band']}"] += 1
    for k, c in by.items():
        say(f"  por {k}: " + ", ".join(f"{a}={b}" for a, b in sorted(c.items())))
    ws = sorted(r["meta"]["words"] for r in kept)
    if ws:
        say(f"  palabras: mín {ws[0]}, mediana {ws[len(ws) // 2]}, máx {ws[-1]}")
        ds = sorted(r["meta"]["comment_date"] for r in kept)
        say(f"  fechas de firma: {ds[0]} .. {ds[-1]}; revisiones hasta {max(r['meta']['rev_timestamp'] for r in kept)}")
    (out / "build_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
