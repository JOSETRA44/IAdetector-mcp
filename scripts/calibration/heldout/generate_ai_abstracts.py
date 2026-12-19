#!/usr/bin/env python3
"""IA CORTA y nativa del mismo registro que los resúmenes humanos: resúmenes escritos por un LLM.

Para cada título de un conjunto humano de resúmenes (SciELO o tesis UCSM) se pide
a un LLM el resumen en español de ese trabajo. El diseño queda emparejado por
tema: humano e IA escriben sobre el mismo título, así que la diferencia que mida
el detector no es de tema. Mitad de los títulos con Claude (Claude Code `-p`,
sonnet) y mitad con ChatGPT (Codex CLI), por orden fijo (semilla).

Uso: python3 -I generate_ai_abstracts.py <humanos.jsonl> <salida.jsonl> [--n 60] [--seed 4]
Reanudable. La salida de un LLM no es determinista: se reconstruye un conjunto
equivalente, no idéntico. Los textos van fuera del repo.
"""
import argparse
import json
import os
import random
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_humanized import call, words  # noqa: E402

BATCH = 6
PROMPT = """Escribe en español el resumen de cada uno de los trabajos académicos siguientes,
como lo publicaría su autor: un solo párrafo de entre 100 y 170 palabras que diga el objetivo,
el método, los resultados principales y la conclusión. Sin títulos, sin Markdown, sin
rótulos del tipo «Objetivo:», sin frases del tipo «aquí tienes».

Trabajos:
{trabajos}

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por trabajo y en el mismo orden: [{{"id": "<id exacto>", "texto": "<resumen>"}}]"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("humans")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--workdir", default=str(Path.home() / "workspace/iadetector-espanol-2026-12-18/fase-hc"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.humans, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.n]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["meta"]["paired_with"] for l in open(args.out, encoding="utf-8") if l.strip()}
    plan = [(r, "claude" if i % 2 == 0 else "codex") for i, r in enumerate(rows) if r["question"] not in done]
    with open(args.out, "a", encoding="utf-8") as fh:
        for humanizer in ("claude", "codex"):
            todo = [r for r, h in plan if h == humanizer]
            for i in range(0, len(todo), BATCH):
                batch = todo[i:i + BATCH]
                trabajos = "\n".join(
                    f"[id: t{k + 1}] «{r['meta']['title']}»"
                    + (f" (tesis de {r['meta']['discipline']})" if r["meta"].get("discipline") else
                       f" (revista {r['meta'].get('journal', '')})")
                    for k, r in enumerate(batch))
                try:
                    items = call(humanizer, PROMPT.format(trabajos=trabajos), args.workdir)
                except Exception as e:
                    print(f"ERROR {humanizer} lote {i}: {e}", flush=True)
                    continue
                got = {str(it.get("id")): it.get("texto", "") for it in items if isinstance(it, dict)}
                for k, r in enumerate(batch):
                    t = re.sub(r"\s+", " ", (got.get(f"t{k + 1}") or "")).strip()
                    if not (60 <= words(t) <= 200):
                        print(f"  DESCARTADO {r['question']} ({words(t)} pal.)", flush=True)
                        continue
                    fh.write(json.dumps({
                        "question": f"ai-abs:{humanizer}:{r['question']}",
                        "chatgpt_answers": [t],
                        "meta": {"paired_with": r["question"], "title": r["meta"]["title"],
                                 "generator": "claude-sonnet" if humanizer == "claude" else "codex (ChatGPT)",
                                 "register": "resumen_academico_ia", "generated": date.today().isoformat()}},
                        ensure_ascii=False) + "\n")
                    fh.flush()
                print(f"OK {humanizer} {i + len(batch)}/{len(todo)}", flush=True)
    print("FIN", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
