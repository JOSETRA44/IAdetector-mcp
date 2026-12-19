#!/usr/bin/env python3
"""Clase IA emparejada del corpus de resúmenes humanos (fase pesos 2026-12-18).

Para cada resumen humano del corpus (train 974 / validación 320) un LLM
escribe «su» resumen a partir SOLO del título, el tipo de trabajo, una
longitud objetivo (la del humano ±20 %) y la estructura espejo
(estructurado con rótulos si el humano lo es; un párrafo si no). Nunca se
le muestra el texto humano: el emparejamiento es por tema, longitud y
estructura, no por contenido.

Generadores: mitad Codex (ChatGPT) y mitad Antigravity (Gemini), asignación
estratificada por split×fuente con semilla fija (1219). La partición de cada
texto IA es la de su humano emparejado, así que validación sigue siendo de
fuentes no vistas también en la clase IA. Sesgo declarado: ambas familias
ya están en el corpus 2.1 de V6.

Uso:
  python3 -I generate_ai_paired.py <corpus.jsonl> <salida.jsonl> \
      [--workdir DIR] [--workers 4] [--limit N]
Reanudable: los paired_with ya presentes en la salida se saltan. La salida
de un LLM no es determinista: se reconstruye un conjunto equivalente, no
idéntico. Los textos generados van fuera del repo.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

AGY = str(Path.home() / ".local/bin/agy")
AGY_MODEL = "gemini-4-hydrogen-medium"
BATCH = 8
PROMPT_VERSION = "2026-12-18.pesos1"

PROMPT = """Escribe en español el resumen de cada uno de los trabajos académicos siguientes,
como lo publicaría su autor. Para cada trabajo se indica la extensión aproximada
en palabras y si va en un solo párrafo o estructurado con rótulos
(Objetivo, Métodos, Resultados, Conclusiones). El resumen debe decir el objetivo,
el método, los resultados principales y la conclusión. Sin título, sin Markdown,
sin frases del tipo «aquí tienes».

Trabajos:
{trabajos}

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por trabajo y en el mismo orden: [{{"id": "<id exacto>", "texto": "<resumen>"}}]"""


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def extract_json(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        raise RuntimeError(f"sin JSON en la salida: {raw[:200]}")
    return json.loads(m.group(0), strict=False)


def call(generator, prompt, workdir):
    if generator == "antigravity":
        res = subprocess.run([AGY, "-p", prompt, "--model", AGY_MODEL],
                             capture_output=True, text=True, timeout=900,
                             stdin=subprocess.DEVNULL, cwd=str(workdir))
        if res.returncode != 0:
            raise RuntimeError(f"agy rc={res.returncode}: {res.stderr[-300:]}")
        return extract_json(res.stdout)
    last = Path(workdir) / f"codex-lastmsg-{os.getpid()}-{threading.get_ident()}.txt"
    last.unlink(missing_ok=True)
    res = subprocess.run(["codex", "exec", "--ephemeral", "--color", "never",
                          "--skip-git-repo-check", "-o", str(last), prompt],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         timeout=1200, cwd=str(workdir))
    if not last.exists():
        raise RuntimeError(f"codex rc={res.returncode}: {res.stdout[-300:]} {res.stderr[-300:]}")
    raw = last.read_text(encoding="utf-8")
    last.unlink(missing_ok=True)
    return extract_json(raw)


def assignment(rows, seed=1219):
    """Mitad codex / mitad antigravity dentro de cada split×fuente."""
    rng = random.Random(seed)
    strata = {}
    for r in rows:
        strata.setdefault((r["meta"]["split"], r["meta"]["source"]), []).append(r)
    plan = []
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda r: r["question"])
        rng.shuffle(group)
        for i, r in enumerate(group):
            plan.append((r, "codex" if i % 2 == 0 else "antigravity"))
    return plan


def run_batch(batch, generator, workdir):
    lines = []
    for k, r in enumerate(batch):
        m = r["meta"]
        tipo = "artículo de revista" if m["source_kind"] == "scielo" else "tesis universitaria"
        forma = "estructurado con rótulos" if m["structured"] else "un solo párrafo"
        lines.append(f"[id: t{k + 1}] «{m['title']}» ({tipo}; unas {m['words']} palabras; {forma})")
    prompt = PROMPT.format(trabajos="\n".join(lines))
    items = None
    for attempt in (1, 2, 3):
        try:
            items = call(generator, prompt, workdir)
            break
        except Exception as e:
            print(f"ERROR {generator} lote {batch[0]['question']} intento {attempt}: {e}", flush=True)
            time.sleep(10 * attempt)
    if items is None:
        return []
    got = {str(it.get("id")): it.get("texto", "") for it in items if isinstance(it, dict)}
    out = []
    for k, r in enumerate(batch):
        t = re.sub(r"\s+", " ", (got.get(f"t{k + 1}") or "")).strip()
        target = r["meta"]["words"]
        if not (0.55 * target <= words(t) <= 1.6 * target) or words(t) < 50:
            print(f"  DESCARTADO {r['question']} ({words(t)} pal., objetivo {target})", flush=True)
            continue
        out.append({
            "question": f"ai-abs-pesos:{generator}:{r['question']}",
            "chatgpt_answers": [t],
            "meta": {"paired_with": r["question"], "title": r["meta"]["title"],
                     "generator": "codex (ChatGPT)" if generator == "codex"
                                  else f"antigravity ({AGY_MODEL})",
                     "split": r["meta"]["split"], "source": r["meta"]["source"],
                     "structured": r["meta"]["structured"],
                     "target_words": target, "words": words(t),
                     "register": "resumen_academico_ia",
                     "prompt_version": PROMPT_VERSION,
                     "generated": date.today().isoformat()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--workdir", default=str(Path.home() /
                    "workspace/iadetector-espanol-2026-12-18/fase-pesos"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.corpus, encoding="utf-8") if l.strip()]
    plan = assignment(rows)
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["meta"]["paired_with"]
                for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = [(r, g) for r, g in plan if r["question"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    batches = []
    for generator in ("codex", "antigravity"):
        mine = [r for r, g in todo if g == generator]
        for i in range(0, len(mine), BATCH):
            batches.append((mine[i:i + BATCH], generator))
    print(f"Pendientes {len(todo)} en {len(batches)} lotes "
          f"(ya hechos {len(done)})", flush=True)
    lock = threading.Lock()
    n_ok = 0
    with open(args.out, "a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_batch, b, g, args.workdir): (b, g)
                   for b, g in batches}
        for fut in as_completed(futures):
            batch, generator = futures[fut]
            try:
                results = fut.result()
            except Exception as e:
                print(f"ERROR lote {generator}: {e}", flush=True)
                results = []
            with lock:
                for rec in results:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                n_ok += len(results)
            print(f"OK {generator} +{len(results)}/{len(batch)} (total {n_ok})",
                  flush=True)
    print(f"FIN {n_ok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
