#!/usr/bin/env python3
"""Construye el corpus de ENTRENAMIENTO de resúmenes humanos: filtra, deduplica, acota y parte.

Pasos (deterministas; semilla --seed):
  1. Carga las descargas crudas (fetch_scielo_corpus.py, fetch_dspace_corpus.py) y revalida
     año 2000-2021, 60-300 palabras, prosa y español.
  2. Retira todo texto que solape con CUALQUIER conjunto ya usado (dedup.py: id de origen,
     hash normalizado, título normalizado, shingles Jaccard/contención). Conjuntos previos:
     heldout/ (banco V6 y sondas), fase-hc/heldout/ (resúmenes dev/test —los 189 de test—,
     pool de registro, bilingüe, humanizado, resúmenes IA, scielo_parts), data/es/ del repo
     (entrenamiento y evaluación de V6, fuentes del humanizado) y el CSV crudo de FakeDeS.
  3. Dedup interno (mismo criterio) en orden determinista.
  4. Topes: ≤ --per-journal por revista (ISSN) y ≤ --per-source por colección SciELO /
     repositorio (selección por hash con semilla).
  5. Partición train/validación POR FUENTE: fuentes enteras (colección SciELO o repositorio)
     van a validación, elegidas con la semilla hasta cubrir ≥ --val-frac de cada familia
     (SciELO y DSpace). Ninguna revista ni universidad queda a ambos lados.
Salida en <out_dir>: corpus.jsonl (HC3 + meta), manifest.jsonl, manifest.csv, retirados.jsonl,
build_report.txt.

Uso: python3 -I build_corpus.py <out_dir> <raw.jsonl>... --prior-workdir <W> [--seed 1219]
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (MAX_W, MIN_W, YEAR_MAX, YEAR_MIN, fakedes_texts, is_prose, iter_prior_texts,  # noqa: E402
                    length_band, looks_spanish, norm_hash, norm_title, prior_files, prior_ids, raw_hash, words)
from dedup import CONTAIN_THR, JACCARD_THR, OverlapIndex  # noqa: E402

HC_DEV_COLLECTIONS = {"chl", "col", "arg"}


def h(seed, s):
    return hashlib.sha1(f"{seed}:{s}".encode("utf-8")).hexdigest()


def build_prior_index(workdir, repo_calib):
    idx = OverlapIndex()
    per_file = {}
    for f in prior_files(workdir, repo_calib):
        n = 0
        ids = prior_ids(f)
        rel = f.name if "data/es" not in str(f) else f"repo:data/es/{f.name}"
        rel = f"{f.parent.name}/{f.name}" if f.parent.name in ("heldout", "scielo_parts") and "fase-hc" in str(f) else rel
        for rid, text, title in iter_prior_texts(f):
            idx.add(f"{rel}:{rid}", text, title)
            n += 1
        for i in ids:
            idx.ids.setdefault(i, f"{rel}:<id>")
        per_file[rel] = n
    fk = fakedes_texts(workdir)
    for rid, text, title in fk:
        idx.add(rid, text, title)
    per_file["descargas/fakedes/test.csv"] = len(fk)
    return idx, per_file


def journal_flags(workdir):
    """ISSN de las revistas presentes en los resúmenes dev/test y en el pool de registro."""
    F = Path(workdir) / "fase-hc" / "heldout"
    test, dev, pool = set(), set(), set()
    for name, target in (("human_scielo_resumenes.jsonl", None), ("train_human_scielo_resumenes.jsonl", pool)):
        p = F / name
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            m = json.loads(line)["meta"]
            if target is pool:
                pool.add(m.get("issn"))
            elif m["collection"] in HC_DEV_COLLECTIONS:
                dev.add(m.get("issn"))
            else:
                test.add(m.get("issn"))
    return test, dev, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--prior-workdir", required=True)
    ap.add_argument("--seed", type=int, default=1219)
    ap.add_argument("--per-source", type=int, default=80)
    ap.add_argument("--per-journal", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = []

    def say(s=""):
        print(s)
        rep.append(s)

    cands = []
    for p in args.raw:
        cands += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    say(f"Candidatos crudos: {len(cands)} ({', '.join(f'{Path(p).name}' for p in args.raw)})")

    retired = []
    valid = []
    for r in cands:
        t, m = r["human_answers"][0], r["meta"]
        n = words(t)
        why = None
        if not (YEAR_MIN <= int(m["year"]) <= YEAR_MAX):
            why = "año"
        elif not (MIN_W <= n <= MAX_W):
            why = "longitud"
        elif not is_prose(t) or not looks_spanish(t):
            why = "no_prosa_o_idioma"
        if why:
            retired.append({"id": r["question"], "stage": "filtro", "reasons": [[why, ""]]})
        else:
            valid.append(r)
    say(f"Tras revalidar filtros: {len(valid)}")

    idx, per_file = build_prior_index(args.prior_workdir, HERE.parent)
    say(f"Conjuntos previos indexados: {len(per_file)} archivos, {sum(per_file.values())} textos, "
        f"{len(idx.titles)} títulos, {len(idx.ids)} ids de origen")
    clean_prior = []
    prior_hits = Counter()
    for r in valid:
        src_id = r["question"].split(":")[-1]
        reasons, j, c, w = idx.check(r["human_answers"][0], r["meta"].get("title"), src_id)
        if reasons:
            retired.append({"id": r["question"], "stage": "solape_previo", "reasons": reasons})
            for k, _ in reasons:
                prior_hits[k] += 1
        else:
            r["meta"]["max_prior_jaccard"] = round(j, 3)
            r["meta"]["max_prior_containment"] = round(c, 3)
            clean_prior.append(r)
    say(f"Retirados por solape con conjuntos previos: {len(valid) - len(clean_prior)} (motivos: {dict(prior_hits)})")

    clean_prior.sort(key=lambda r: h(args.seed, r["question"]))
    internal = OverlapIndex()
    uniq, int_hits = [], Counter()
    for r in clean_prior:
        reasons, j, c, w = internal.check(r["human_answers"][0], r["meta"].get("title"), r["question"].split(":")[-1])
        if reasons:
            retired.append({"id": r["question"], "stage": "duplicado_interno", "reasons": reasons})
            for k, _ in reasons:
                int_hits[k] += 1
            continue
        r["meta"]["max_internal_jaccard_at_insert"] = round(j, 3)
        internal.add(r["question"], r["human_answers"][0], r["meta"].get("title"), [r["question"].split(":")[-1]])
        uniq.append(r)
    say(f"Retirados por duplicado interno: {len(clean_prior) - len(uniq)} (motivos: {dict(int_hits)})")

    per_src, per_j, kept = Counter(), Counter(), []
    for r in uniq:  # ya en orden de hash con semilla
        m = r["meta"]
        jkey = m.get("issn") or None
        if jkey and per_j[jkey] >= args.per_journal:
            retired.append({"id": r["question"], "stage": "tope", "reasons": [["tope_revista", jkey]]})
            continue
        if per_src[m["source"]] >= args.per_source:
            retired.append({"id": r["question"], "stage": "tope", "reasons": [["tope_fuente", m["source"]]]})
            continue
        per_src[m["source"]] += 1
        if jkey:
            per_j[jkey] += 1
        kept.append(r)
    say(f"Tras topes (≤{args.per_journal}/revista, ≤{args.per_source}/fuente): {len(kept)}")

    # partición por fuente
    val_sources = set()
    for kind in ("scielo", "dspace"):
        srcs = sorted({r["meta"]["source"] for r in kept if r["meta"]["source_kind"] == kind})
        total = sum(1 for r in kept if r["meta"]["source_kind"] == kind)
        rng = random.Random(f"{args.seed}:{kind}")
        rng.shuffle(srcs)
        acc = 0
        for s in srcs:
            if acc >= args.val_frac * total:
                break
            val_sources.add(s)
            acc += per_src[s]
    t_test, t_dev, t_pool = journal_flags(args.prior_workdir)
    for r in kept:
        m = r["meta"]
        m["split"] = "validacion" if m["source"] in val_sources else "train"
        m["length_band"] = length_band(m["words"])
        m["journal_in_hc_test"] = bool(m.get("issn") and m["issn"] in t_test)
        m["journal_in_hc_dev"] = bool(m.get("issn") and m["issn"] in t_dev)
        m["journal_in_registro_pool"] = bool(m.get("issn") and m["issn"] in t_pool)
        m["sha256"] = raw_hash(r["human_answers"][0])
        m["sha256_norm"] = norm_hash(r["human_answers"][0])
        m["title_norm_sha1"] = hashlib.sha1(norm_title(m.get("title", "")).encode()).hexdigest()[:16]
    kept.sort(key=lambda r: (r["meta"]["split"], r["meta"]["source"], r["question"]))

    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fields = ["id", "split", "source", "source_kind", "group", "collection", "journal", "issn", "repo", "institution",
              "country", "year", "date_basis", "doc_type", "license", "words", "length_band", "structured", "trimmed",
              "journal_in_hc_test", "journal_in_hc_dev", "journal_in_registro_pool", "max_prior_jaccard",
              "max_prior_containment", "sha256", "sha256_norm", "title_norm_sha1", "url"]
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as fj, \
            open(out / "manifest.csv", "w", encoding="utf-8", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=fields)
        w.writeheader()
        for r in kept:
            row = {k: r["meta"].get(k, "") for k in fields}
            row["id"] = r["question"]
            fj.write(json.dumps(row, ensure_ascii=False) + "\n")
            w.writerow(row)
    with open(out / "retirados.jsonl", "w", encoding="utf-8") as f:
        for x in retired:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    say(f"\nCORPUS FINAL: {len(kept)} resúmenes | train {sum(r['meta']['split'] == 'train' for r in kept)} | "
        f"validación {sum(r['meta']['split'] == 'validacion' for r in kept)}")
    say(f"Fuentes en validación (enteras): {sorted(val_sources)}")
    say(f"Umbrales: Jaccard ≥ {JACCARD_THR}, contención ≥ {CONTAIN_THR} (shingles de 5 palabras), semilla {args.seed}")
    by = defaultdict(Counter)
    for r in kept:
        m = r["meta"]
        by["fuente"][m["source"]] += 1
        by["familia"][m["source_kind"]] += 1
        by["año"][str(m["year"])[:3] + "x"] += 1
        by["tramo"][m["length_band"]] += 1
        by["tipo"][m["doc_type"]] += 1
        by["estructurado"][str(m["structured"])] += 1
        by["país"][m.get("country") or m.get("collection")] += 1
    for k, c in by.items():
        say(f"  por {k}: " + ", ".join(f"{a}={b}" for a, b in sorted(c.items())))
    say(f"  revistas distintas: {len({r['meta']['issn'] for r in kept if r['meta'].get('issn')})}")
    (out / "build_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
