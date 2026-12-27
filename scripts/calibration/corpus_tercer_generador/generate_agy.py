#!/usr/bin/env python3
"""Tercer generador de IA informal: Antigravity CLI (agy), fase «tercer-generador» (2026-12-21).

Reutiliza SIN CAMBIOS los prompts de la versión 2026-12-19.informal-ia.2 (build_prompt de
corpus_informal_ia/generate_informal_ia.py) y los huecos del plan existente
(../fase-informal-ia/data/plan.jsonl): cada hueco conserva página base, banda, extensión objetivo,
tipo de prompt (simple/editor) e intención; solo cambia el generador (agy, modelo fijo).
El generador recibe únicamente título, extensión e intención; nunca texto humano.

Subcomandos:
  plan     <plan_existente.jsonl> <plan_agy.jsonl>        determinista (semilla 1221)
  generate <plan_agy.jsonl> <raw_dir> [--split validacion|train] [--workers N] [--limit-batches N]
  dry      <plan_agy.jsonl> [--n 1]                        imprime el prompt de los primeros lotes
Reanudable: un archivo por lote en raw_dir. Se para entero al primer error de cuota (exit 3).
"""
import argparse
import os
import hashlib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("IADET_WORKSPACE", Path.home() / "workspace/iadetector-espanol-2026-12-18"))  # datos fuera del repo
sys.path.insert(0, str(HERE.parent / "corpus_informal_ia"))
from generate_informal_ia import PROMPT_VERSION, build_prompt, extract_json  # noqa: E402

AGY = str(Path.home() / ".local/bin/agy")
MODEL = "gemini-helium-medium"
SEED = 1221
BATCH = 8
QUOTA_RE = re.compile(r"RESOURCE_EXHAUSTED|quota|rate limit|usage limit|429|resets? in", re.I)


class QuotaError(RuntimeError):
    pass


def h(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16)


def cmd_plan(a):
    src = [json.loads(l) for l in open(a.plan_src, encoding="utf-8") if l.strip()]
    groups = defaultdict(list)
    for p in src:
        q = {k: p[k] for k in ("paired_with", "split", "base_page", "length_band", "target_words",
                               "prompt_type", "intent_idx", "intent")}
        q.update(slot=f"iaagy:{p['paired_with']}", generator="agy", model=MODEL,
                 slot_original=p["slot"], generator_original=p["generator"])
        groups[(q["split"], q["prompt_type"])].append(q)
    out = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda p: h(f"{SEED}:batch:{p['slot']}"))
        for i in range(0, len(g), BATCH):
            bid = f"{key[0][:3]}-agy-{key[1]}-{i // BATCH:03d}"
            out += [{**p, "batch": bid} for p in g[i:i + BATCH]]
    with open(a.out, "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    c = Counter((p["split"], p["prompt_type"]) for p in out)
    print(f"plan agy: {len(out)} huecos en {len({p['batch'] for p in out})} lotes; " +
          "; ".join(f"{'/'.join(k)} {v}" for k, v in sorted(c.items())))
    print("  por split×banda:", dict(sorted(Counter((p["split"], p["length_band"]) for p in out).items())))


def call(prompt, workdir, timeout_s):
    res = subprocess.run([AGY, "-p", prompt, "--model", MODEL, "--output-format", "json",
                          "--print-timeout", f"{timeout_s}s", "--disable-slash-commands", "--sandbox"],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s + 120,
                         cwd=str(workdir))
    tail = f"rc={res.returncode} {res.stdout[-600:]} {res.stderr[-600:]}"
    try:
        d = json.loads(res.stdout)
    except Exception:
        if QUOTA_RE.search(tail):
            raise QuotaError(tail)
        raise RuntimeError(f"agy salida no JSON: {tail}")
    if d.get("status") != "SUCCESS" and (d.get("error") or not d.get("response")):
        if QUOTA_RE.search(str(d.get("error")) + tail):
            raise QuotaError(tail)
        raise RuntimeError(f"agy error: {tail}")
    declared = {k: v for k, v in d.items() if "model" in k.lower()}
    return extract_json(d.get("response") or ""), d, declared


def run_batch(bid, batch, raw_dir, workdir, timeout_s):
    prompt = build_prompt(batch)
    last = None
    for attempt in (1, 2, 3):
        t0 = time.time()
        try:
            items, d, declared = call(prompt, workdir, timeout_s)
            got = {str(it.get("id")): it.get("texto", "") for it in items if isinstance(it, dict)}
            texts = [{**p, "text": (got.get(f"c{k + 1}") or "").strip()} for k, p in enumerate(batch)]
            rec = {"batch": bid, "generator": "agy", "model": MODEL, "model_declared_by_agy": declared or None,
                   "conversation_id": d.get("conversation_id"), "usage": d.get("usage"),
                   "duration_seconds": round(time.time() - t0, 1), "prompt_type": batch[0]["prompt_type"],
                   "prompt_version": PROMPT_VERSION, "attempt": attempt,
                   "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "texts": texts}
            tmp = raw_dir / f"batch_{bid}.json.tmp"
            json.dump(rec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            tmp.rename(raw_dir / f"batch_{bid}.json")
            return bid, sum(1 for t in texts if t["text"]), None, rec["duration_seconds"]
        except QuotaError:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"ERROR {bid} intento {attempt}: {str(e)[:400]}", flush=True)
            time.sleep(10 * attempt)
    return bid, 0, last, None


def cmd_generate(a):
    plan = [json.loads(l) for l in open(a.plan, encoding="utf-8") if l.strip()]
    raw_dir, workdir = Path(a.raw_dir), Path(a.workdir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    assert not any(workdir.iterdir()), f"el directorio de trabajo de agy debe estar vacío: {workdir}"
    batches = defaultdict(list)
    for p in plan:
        if not a.split or p["split"] == a.split:
            batches[p["batch"]].append(p)
    todo = [b for b in sorted(batches) if not (raw_dir / f"batch_{b}.json").exists()]
    if a.limit_batches:
        todo = todo[: a.limit_batches]
    print(f"{datetime.now(timezone.utc):%F %T} UTC modelo {MODEL}; lotes pendientes {len(todo)} de {len(batches)}",
          flush=True)
    stop = threading.Event()
    done = failed = 0
    durs, quota = [], None
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(lambda b=b: None if stop.is_set() else
                            run_batch(b, batches[b], raw_dir, workdir, a.timeout)): b for b in todo}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except QuotaError as e:
                stop.set()
                quota = str(e)[:600]
                print(f"CUOTA ({futs[fut]}): {quota}", flush=True)
                continue
            if r is None:
                continue
            bid, n, err, dur = r
            failed += bool(err)
            done += not err
            if dur:
                durs.append(dur)
            print(f"{datetime.now(timezone.utc):%T} {'FALLO' if err else 'OK'} {bid} ({n} textos, {dur} s) "
                  f"[hechos {done}, fallidos {failed}]", flush=True)
    left = [b for b in sorted(batches) if not (raw_dir / f"batch_{b}.json").exists()]
    med = statistics.median(durs) if durs else None
    print(f"FIN: hechos {done}, fallidos {failed}, pendientes {len(left)}; mediana s/lote {med}; "
          f"cuota: {quota or 'no'}", flush=True)
    return 3 if quota else (1 if left else 0)


def cmd_dry(a):
    plan = [json.loads(l) for l in open(a.plan, encoding="utf-8") if l.strip()]
    batches = defaultdict(list)
    for p in plan:
        batches[p["batch"]].append(p)
    for b in sorted(batches)[: a.n]:
        print(f"=== {b} ===\n{build_prompt(batches[b])}\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("plan_src")
    p.add_argument("out")
    g = sub.add_parser("generate")
    g.add_argument("plan")
    g.add_argument("raw_dir")
    g.add_argument("--workdir", default=str(W / "fase-tercer-generador/gen_work"))
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--split", choices=["train", "validacion"])
    g.add_argument("--limit-batches", type=int, default=0)
    g.add_argument("--timeout", type=int, default=900)
    d = sub.add_parser("dry")
    d.add_argument("plan")
    d.add_argument("--n", type=int, default=1)
    a = ap.parse_args()
    return {"plan": cmd_plan, "generate": cmd_generate, "dry": cmd_dry}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
