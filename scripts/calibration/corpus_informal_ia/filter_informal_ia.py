#!/usr/bin/env python3
"""Filtros de la clase IA informal (fijados en PROMPTS.md antes de generar).

Lee los lotes crudos (raw_dir/batch_*.json), aplica en orden: vacío → longitud de banda →
español → anonimización/registro (mismos filtros que el corpus humano) → metatexto/formato →
solape (hash + shingles) contra el corpus humano informal, todos los conjuntos previos y la IA
ya aceptada. Descarta, no corrige (salvo quitar comillas que envuelven todo el texto).

Uso: python3 -I filter_informal_ia.py <raw_dir> <plan.jsonl> <corpus_humano.jsonl> <out_dir> --prior-workdir W
Salida: out_dir/corpus_ia.jsonl (texto, fuera del repo), out_dir/manifest_ia.jsonl (sin texto),
out_dir/descartes.jsonl (id + motivo, sin texto) y embudo por stdout.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "corpus_informal"))
sys.path.insert(0, str(HERE.parent / "corpus"))
from common import looks_spanish, norm_hash  # noqa: E402
from dedup import OverlapIndex  # noqa: E402
from informal_common import (BOT_TEXT_RE, CONVERSATIONAL_RE, clean_wikitext, fakedes_texts,  # noqa: E402
                             iter_prior_texts, prior_files_all)

BANDS = {"060-099": (60, 99), "100-139": (100, 139), "140-200": (140, 200), "201-300": (201, 300)}
META_RE = re.compile(r"aqu[íi] tienes|como (?:modelo|asistente|ia)\b|modelo de lenguaje|^\s*comentario\s*\d*\s*:|"
                     r"^\s*\[?id:|\bc\d+\]", re.I | re.M)
MD_RE = re.compile(r"\*\*|__|^\s*#|^\s*[-*•]\s|^\s*\d+[.)]\s", re.M)


def words(t):
    return len(re.findall(r"[^\W_]+", t or ""))


def quoted_share(t):
    q = sum(len(x) for x in re.findall(r"«[^»]*»|\"[^\"]*\"|“[^”]*”", t))
    return q / max(len(t), 1)


def band_ok(n, band):
    lo, hi = BANDS[band]
    return max(55, 0.85 * lo) <= n <= 1.15 * hi


def reasons_for(t, band):
    """Motivos de descarte (lista vacía = pasa), en el orden fijado."""
    if not t.strip():
        return ["vacio"]
    n = words(t)
    if not band_ok(n, band):
        return ["longitud"]
    if not looks_spanish(t):
        return ["no_espanol"]
    _, why = clean_wikitext(t)
    if not CONVERSATIONAL_RE.search(t):
        why.append("sin_marcador_conversacional")
    if BOT_TEXT_RE.search(t):
        why.append("bot")
    if quoted_share(t) > 0.4:
        why.append("comillas")
    if why:
        return ["anon_registro:" + "+".join(sorted(set(why)))]
    if META_RE.search(t) or MD_RE.search(t):
        return ["metatexto_formato"]
    return []


def unwrap(t):
    t = re.sub(r"[ \t]+", " ", (t or "").strip())
    for a, b in (("«", "»"), ('"', '"'), ("“", "”")):
        if t.startswith(a) and t.endswith(b) and t.count(a) == 1 and t.count(b) == 1 or \
           (a == b == '"' and t.startswith('"') and t.endswith('"') and t.count('"') == 2):
            t = t[1:-1].strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("plan")
    ap.add_argument("human")
    ap.add_argument("out_dir")
    ap.add_argument("--prior-workdir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = {json.loads(l)["slot"]: json.loads(l) for l in open(a.plan, encoding="utf-8") if l.strip()}
    got = {}
    batches_meta = {}
    for f in sorted(Path(a.raw_dir).glob("batch_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        batches_meta[d["batch"]] = d
        for t in d["texts"]:
            got[t["slot"]] = {**t, "generated_utc": d["generated_utc"], "prompt_version": d["prompt_version"],
                              "prompt_sha256": d["prompt_sha256"]}
    print(f"plan {len(plan)} huecos; lotes crudos {len(batches_meta)}; textos crudos {len(got)}; "
          f"sin lote (pendientes/fallidos): {len(set(plan) - set(got))}")

    # índice de solape: corpus humano informal + todos los previos
    idx = OverlapIndex()
    n_h = 0
    for l in open(a.human, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            idx.add("informal_humano:" + r["question"], r["human_answers"][0])
            n_h += 1
    n_p = 0
    files = prior_files_all(a.prior_workdir, HERE.parent)
    for f in files:
        for rid, text, _ in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text)
            n_p += 1
    for rid, text, _ in fakedes_texts(a.prior_workdir):
        idx.add(rid, text)
        n_p += 1
    print(f"índice de solape: {n_h} humanos informales + {n_p} textos previos ({len(files)} archivos + FakeDeS crudo)")

    funnel = Counter()
    funnel_g = defaultdict(Counter)
    accepted, discards = [], []
    internal = OverlapIndex()
    maxj = maxc = 0.0
    for slot in sorted(got):
        r = got[slot]
        t = unwrap(r["text"])
        why = reasons_for(t, r["length_band"])
        if not why:
            reasons, j, c, _ = idx.check(t)
            maxj, maxc = max(maxj, j), max(maxc, c)
            if reasons:
                why = ["solape_previo:" + reasons[0][0]]
            elif internal.check(t)[0]:
                why = ["duplicado_interno"]
        key = why[0].split(":")[0] if why else "aceptado"
        funnel[why[0] if why else "aceptado"] += 1
        funnel_g[r["generator"]][key] += 1
        if why:
            discards.append({"slot": slot, "generator": r["generator"], "split": r["split"], "motivo": why[0],
                             "words": words(t), "target_words": r["target_words"]})
            continue
        internal.add(slot, t)
        accepted.append((r, t))
    for slot in sorted(set(plan) - set(got)):
        funnel["sin_lote"] += 1
        p = plan[slot]
        funnel_g[p["generator"]]["sin_lote"] += 1
        discards.append({"slot": slot, "generator": p["generator"], "split": p["split"], "motivo": "sin_lote"})

    with open(out / "corpus_ia.jsonl", "w", encoding="utf-8") as fc, \
            open(out / "manifest_ia.jsonl", "w", encoding="utf-8") as fm:
        for r, t in accepted:
            meta = {"id": r["slot"], "paired_with": r["paired_with"], "split": r["split"],
                    "base_page": r["base_page"], "length_band": r["length_band"], "target_words": r["target_words"],
                    "words": words(t), "generator": r["generator"], "model": r["model"],
                    "prompt_type": r["prompt_type"], "intent_idx": r["intent_idx"], "batch": r["batch"],
                    "prompt_version": r["prompt_version"], "prompt_sha256": r["prompt_sha256"],
                    "generated_utc": r["generated_utc"], "register": "discusion_wikipedia_ia",
                    "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest(), "sha256_norm": norm_hash(t)}
            fc.write(json.dumps({"question": r["slot"], "chatgpt_answers": [t], "meta": meta},
                                ensure_ascii=False) + "\n")
            fm.write(json.dumps(meta, ensure_ascii=False) + "\n")
    with open(out / "descartes.jsonl", "w", encoding="utf-8") as fd:
        for d in discards:
            fd.write(json.dumps(d, ensure_ascii=False) + "\n")

    print("\nEmbudo (primer motivo):")
    for k, v in funnel.most_common():
        print(f"  {k:60s} {v}")
    print("\nPor generador:")
    for g in sorted(funnel_g):
        print(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in funnel_g[g].most_common()))
    print(f"\nsimilitud máxima de los aceptados contra humano informal + previos: Jaccard {maxj:.3f}, "
          f"contención {maxc:.3f} (umbrales 0,5 / 0,6)")
    acc = [r for r, _ in accepted]
    print(f"\nACEPTADOS: {len(acc)}")
    for dim in (("split", "generator"), ("split", "generator", "model", "prompt_type"), ("split", "length_band"),
                ("split", "length_band", "generator")):
        c = Counter(tuple(r[k] for k in dim) for r in acc)
        print(f"  por {'×'.join(dim)}: " + "; ".join(f"{'/'.join(map(str, k))} {v}" for k, v in sorted(c.items())))
    pg = defaultdict(set)
    for r in acc:
        pg[(r["split"], r["base_page"])].add(r["generator"])
    for sp in ("train", "validacion"):
        ps = [v for k, v in pg.items() if k[0] == sp]
        print(f"  páginas {sp}: {len(ps)} (con ambos generadores {sum(1 for v in ps if len(v) == 2)})")
    wl = defaultdict(list)
    for r, t in accepted:
        wl[(r["split"], r["generator"])].append(words(t))
    for k, v in sorted(wl.items()):
        v = sorted(v)
        print(f"  palabras {k}: mín {v[0]}, mediana {v[len(v) // 2]}, máx {v[-1]}")


if __name__ == "__main__":
    main()
