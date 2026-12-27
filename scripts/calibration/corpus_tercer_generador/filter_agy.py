#!/usr/bin/env python3
"""Filtros y verificación de la IA informal del tercer generador (agy).

Filtros IDÉNTICOS a fase-informal-ia (se importan reasons_for/unwrap/words de filter_informal_ia.py,
sin copiar): vacío → longitud de banda → español → anonimización/registro → metatexto/formato →
solape. El índice de solape es el de fase-informal-ia (corpus humano informal 1.693 + prior_files_all
+ FakeDeS crudo) MÁS el corpus IA informal congelado de Claude/Codex (878), para que el solape cero
sea contra todos los corpus ya usados; y casi-duplicados internos de agy.

  filter <raw_dir> <plan_agy.jsonl> <out_dir>
  verify <out_dir>/corpus_agy.jsonl                 (exit 1 si falla cualquier comprobación)
Textos solo en out_dir (workspace, fuera de git).
"""
import hashlib
import os
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

W = Path(os.environ.get("IADET_WORKSPACE", Path.home() / "workspace/iadetector-espanol-2026-12-18"))  # datos fuera del repo
CAL = Path(__file__).resolve().parent.parent
for sub in ("corpus_informal_ia", "corpus_informal", "corpus"):
    sys.path.insert(0, str(CAL / sub))
from common import looks_spanish, norm_hash  # noqa: E402
from dedup import OverlapIndex  # noqa: E402
from filter_informal_ia import BANDS, reasons_for, unwrap, words  # noqa: E402
from informal_common import fakedes_texts, iter_prior_texts, prior_files_all  # noqa: E402
from verify_informal_ia import PII  # noqa: E402

HUMAN = W / "fase-informal/data/build/corpus.jsonl"
FROZEN_IA = W / "fase-informal-ia/data/build/corpus_ia.jsonl"
FROZEN_SHA = "d35e59ca1e9ee15b76da424a3eca6f03d8deb74dcfcbba7d2119ea9b1d1dafa4"
MODEL = "gemini-helium-medium"


def build_index():
    assert hashlib.sha256(FROZEN_IA.read_bytes()).hexdigest() == FROZEN_SHA, "corpus IA congelado alterado"
    idx = OverlapIndex()
    n = Counter()
    for l in open(HUMAN, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            idx.add("informal_humano:" + r["question"], r["human_answers"][0])
            n["humano_informal"] += 1
    files = prior_files_all(W, CAL)
    for f in files:
        for rid, text, _ in iter_prior_texts(f):
            idx.add(f"{f.parent.name}/{f.name}:{rid}", text)
            n["previos"] += 1
    for rid, text, _ in fakedes_texts(W):
        idx.add(rid, text)
        n["previos"] += 1
    for rid, text, _ in iter_prior_texts(FROZEN_IA):
        idx.add("ia_informal_congelada:" + rid, text)
        n["ia_informal_claude_codex"] += 1
    print(f"índice de solape: {dict(n)} ({len(files)} archivos previos + FakeDeS crudo + corpus IA congelado)")
    return idx


def cmd_filter(raw_dir, plan_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = {json.loads(l)["slot"]: json.loads(l) for l in open(plan_path, encoding="utf-8") if l.strip()}
    got, metas = {}, {}
    for f in sorted(Path(raw_dir).glob("batch_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        metas[d["batch"]] = d
        for t in d["texts"]:
            got[t["slot"]] = {**t, "generated_utc": d["generated_utc"], "prompt_version": d["prompt_version"],
                              "prompt_sha256": d["prompt_sha256"], "model_declared_by_agy": d.get("model_declared_by_agy")}
    splits = {p["split"] for s, p in plan.items() if s in got}
    plan = {s: p for s, p in plan.items() if p["split"] in splits}
    print(f"plan (splits con lotes: {sorted(splits)}) {len(plan)} huecos; lotes {len(metas)}; textos {len(got)}; "
          f"sin lote {len(set(plan) - set(got))}")
    print("modelo declarado por agy por lote:", dict(Counter(json.dumps(m.get("model_declared_by_agy"))
                                                           for m in metas.values())))
    idx = build_index()
    internal = OverlapIndex()
    funnel, accepted, discards = Counter(), [], []
    maxj = maxc = 0.0
    for slot in sorted(got):
        r = got[slot]
        t = unwrap(r["text"])
        why = reasons_for(t, r["length_band"])
        if not why:
            reasons, j, c, _ = idx.check(t)
            if reasons:
                why = ["solape_previo:" + reasons[0][0]]
            elif internal.check(t)[0]:
                why = ["duplicado_interno"]
            else:
                maxj, maxc = max(maxj, j), max(maxc, c)
        funnel[why[0] if why else "aceptado"] += 1
        if why:
            discards.append({"slot": slot, "split": r["split"], "motivo": why[0], "words": words(t),
                             "target_words": r["target_words"]})
            continue
        internal.add(slot, t)
        accepted.append((r, t))
    for slot in sorted(set(plan) - set(got)):
        funnel["sin_lote"] += 1
        discards.append({"slot": slot, "split": plan[slot]["split"], "motivo": "sin_lote"})
    with open(out / "corpus_agy.jsonl", "w", encoding="utf-8") as fc, \
            open(out / "manifest_agy.jsonl", "w", encoding="utf-8") as fm:
        for r, t in accepted:
            meta = {k: r[k] for k in ("paired_with", "split", "base_page", "length_band", "target_words", "generator",
                                      "model", "prompt_type", "intent_idx", "batch", "prompt_version", "prompt_sha256",
                                      "generated_utc", "model_declared_by_agy", "slot_original", "generator_original")}
            meta.update(id=r["slot"], words=words(t), register="discusion_wikipedia_ia",
                        sha256=hashlib.sha256(t.encode("utf-8")).hexdigest(), sha256_norm=norm_hash(t))
            fc.write(json.dumps({"question": r["slot"], "chatgpt_answers": [t], "meta": meta}, ensure_ascii=False) + "\n")
            fm.write(json.dumps(meta, ensure_ascii=False) + "\n")
    with open(out / "descartes_agy.jsonl", "w", encoding="utf-8") as fd:
        for d in discards:
            fd.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("\nEmbudo (primer motivo):")
    for k, v in funnel.most_common():
        print(f"  {k:60s} {v}")
    print(f"similitud máxima aceptados vs índice: Jaccard {maxj:.3f}, contención {maxc:.3f} (umbrales 0,5 / 0,6)")
    acc = [r for r, _ in accepted]
    print(f"ACEPTADOS: {len(acc)}")
    for dim in (("split",), ("split", "prompt_type"), ("split", "length_band")):
        c = Counter(tuple(r[k] for k in dim) for r in acc)
        print(f"  por {'×'.join(dim)}: " + "; ".join(f"{'/'.join(k)} {v}" for k, v in sorted(c.items())))


def cmd_verify(path):
    ia = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    hum = [json.loads(l) for l in open(HUMAN, encoding="utf-8") if l.strip()]
    idx = build_index()
    hits = [r["question"] for r in ia if idx.check(r["chatgpt_answers"][0])[0]]
    internal, dups = OverlapIndex(), 0
    for r in ia:
        dups += bool(internal.check(r["chatgpt_answers"][0])[0])
        internal.add(r["question"], r["chatgpt_answers"][0])
    hsplit = {r["meta"]["base_page"]: r["meta"]["split"] for r in hum}
    hids = {r["question"]: r["meta"]["base_page"] for r in hum}
    bad_split = [r for r in ia if hsplit.get(r["meta"]["base_page"]) != r["meta"]["split"]]
    bad_pair = [r for r in ia if hids.get(r["meta"]["paired_with"]) != r["meta"]["base_page"]]

    def band_ok(r):
        lo, hi = BANDS[r["meta"]["length_band"]]
        return max(55, 0.85 * lo) <= words(r["chatgpt_answers"][0]) <= 1.15 * hi
    bad_len = [r for r in ia if not band_ok(r)]
    bad_es = [r for r in ia if not looks_spanish(r["chatgpt_answers"][0])]
    bad_gen = [r for r in ia if r["meta"]["generator"] != "agy" or r["meta"]["model"] != MODEL
               or r["meta"]["prompt_type"] not in ("simple", "editor")]
    pii = {k: sum(bool(rx.search(r["chatgpt_answers"][0])) for r in ia) for k, rx in PII.items()}
    print(f"agy: {len(ia)} textos; solapes {len(hits)}; duplicados internos {dups}; split incoherente {len(bad_split)}; "
          f"emparejamiento roto {len(bad_pair)}; fuera de banda {len(bad_len)}; no español {len(bad_es)}; "
          f"generador/modelo incoherente {len(bad_gen)}; residuales {pii}")
    fail = bool(hits or dups or bad_split or bad_pair or bad_len or bad_es or bad_gen or any(pii.values()))
    print("RESULTADO:", "FALLO" if fail else "OK")
    return 1 if fail else 0


if __name__ == "__main__":
    if sys.argv[1] == "filter":
        cmd_filter(*sys.argv[2:5])
    else:
        sys.exit(cmd_verify(sys.argv[2]))
