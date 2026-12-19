#!/usr/bin/env python3
"""Conjunto «humanizado» reproducible: textos de IA reescritos por un LLM para parecer humanos.

Mide cuánto resiste el perfil español ante la humanización que haría un
estudiante real (pedírselo a un chat), no ante un ataque optimizado contra este
detector (iterar contra el detector hasta ~0 % es un uso previsto del producto).

Fuentes (deterministas, semilla fija):
  --sources test   textos de IA del TEST reservado de V6: los 18 de Muse Spark
                   (es_eval.jsonl, Fase 3) + 10 por generador de ALIA-eval
                   (ai_alia.jsonl) = 58. Se usan solo para REPORTAR.
  --sources train  textos de IA del ENTRENAMIENTO de V6: 10 por generador del
                   corpus 2.1 (Gemini, ChatGPT, Claude) + 10 de ALIA-train = 40.
                   Solo para probar hipótesis de ajuste (nunca se reportan).
Humanizadores: Claude (Claude Code `-p`, modelo sonnet, sin herramientas) y
ChatGPT (Codex CLI `exec`, modelo por defecto de la suscripción). Las dos
familias ya están en el entrenamiento de V6 (declarado como sesgo).
Estrategias (prompt literal en PROMPTS, versión PROMPT_VERSION):
  simple      lo que teclea un estudiante: «que parezca escrito por un estudiante».
  instruido   reglas de un «humanizador» (variar longitud de oración, evitar
              léxico típico de IA y los dos puntos, giros coloquiales...).
  parafrasis  paráfrasis neutra sin intención de humanizar (control).
Los textos generados no son de terceros, pero las fuentes ALIA son CC BY-SA y
las de Muse Spark están commiteadas: el jsonl resultante se guarda FUERA del
repo; este script lo reconstruye (la salida de un LLM no es determinista: se
reconstruye un conjunto equivalente, no idéntico).

Uso:
  python3 -I generate_humanized.py --sources test --humanizer claude \
      --strategies simple,instruido,parafrasis --heldout <dir> --out <salida.jsonl>
Reanudable: los pares (fuente, estrategia) ya presentes en --out se saltan.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from es_error_analysis import load_corpus  # noqa: E402
from es_features import iter_hc3  # noqa: E402

DATA = HERE.parent / "data" / "es"
CLAUDE = str(Path.home() / ".local/bin/claude")
BATCH = 5
PROMPT_VERSION = "2026-12-18.1"
ALIA_GENS = ["phi-4", "Qwen3.6-35B-A3B", "kimi-k2.6", "gemma-4-31B-it"]

PROMPTS = {
    "simple": (
        "Reescribe cada uno de los textos siguientes para que parezca escrito por un estudiante "
        "universitario y no por una inteligencia artificial. Mantén el contenido y una extensión "
        "parecida."),
    "instruido": (
        "Reescribe cada uno de los textos siguientes para que suene escrito por una persona real "
        "(un estudiante universitario latinoamericano) y no lo marque un detector de IA. Reglas: "
        "alterna oraciones muy cortas con otras largas; evita las palabras y fórmulas típicas de "
        "la IA (fundamental, crucial, fomentar, abordar, en conclusión, en resumen, cabe destacar, "
        "no solo… sino también, juega un papel, en el ámbito de); no uses dos puntos, punto y "
        "coma, rayas ni listas; usa conectores sencillos y algún giro coloquial; puedes añadir una "
        "opinión personal breve o un ejemplo concreto; que no quede perfecto ni simétrico. "
        "Mantén los datos y el contenido, y una extensión parecida."),
    "parafrasis": (
        "Parafrasea cada uno de los textos siguientes con otras palabras, manteniendo el registro, "
        "el contenido y una extensión parecida."),
}

FORMAT = """

Textos:
{textos}

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por texto y en el mismo orden: [{{"id": "<id exacto>", "texto": "<reescritura>"}}]
El texto reescrito va en prosa, sin títulos ni Markdown; separa los párrafos con \\n\\n."""


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def sources(kind, heldout):
    rng = random.Random(18)
    out = []
    if kind == "test":
        for _, label, text, raw in iter_hc3(DATA / "es_eval.jsonl"):
            if label == 1:
                out.append({"id": f"f3:{raw['question']}", "gen": "Muse Spark", "group": raw["question"], "text": text})
        alia = [(raw, text) for _, _, text, raw in iter_hc3(Path(heldout) / "ai_alia.jsonl")]
    else:
        corpus = [r for r in load_corpus() if r["label"] == 1]
        for gen in ("gemini", "chatgpt", "claude"):
            pool = [r for r in corpus if r["origin"] == gen]
            for r in rng.sample(pool, 10):
                out.append({"id": f"c21:{gen}:{r['group']}", "gen": gen, "group": r["group"], "text": r["text"]})
        alia = [(raw, text) for _, _, text, raw in iter_hc3(Path(heldout) / "train_alia.jsonl")]
    per_gen = dict.fromkeys(ALIA_GENS, 10) if kind == "test" else dict(zip(ALIA_GENS, (3, 3, 2, 2)))
    for gen in ALIA_GENS:
        pool = [(raw, t) for raw, t in alia if raw["meta"]["generator"] == gen]
        for raw, t in rng.sample(pool, per_gen[gen]):
            out.append({"id": raw["question"], "gen": gen, "group": raw["question"], "text": t})
    return out


def extract_json(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        raise RuntimeError(f"sin JSON en la salida: {raw[:200]}")
    return json.loads(m.group(0), strict=False)  # tolera saltos de línea crudos dentro de las cadenas


def call(humanizer, prompt, workdir):
    if humanizer == "claude":
        res = subprocess.run([CLAUDE, "-p", prompt, "--model", "sonnet", "--tools", ""],
                             capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
        if res.returncode != 0:
            raise RuntimeError(f"claude rc={res.returncode}: {res.stderr[-300:]}")
        return extract_json(res.stdout)
    last = Path(workdir) / f"codex-lastmsg-{os.getpid()}.txt"
    last.unlink(missing_ok=True)
    res = subprocess.run(["codex", "exec", "--ephemeral", "--color", "never", "--skip-git-repo-check",
                          "-o", str(last), prompt],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200,
                         cwd=str(workdir))
    if not last.exists():
        raise RuntimeError(f"codex rc={res.returncode}: {res.stdout[-300:]} {res.stderr[-300:]}")
    raw = last.read_text(encoding="utf-8")
    last.unlink(missing_ok=True)
    return extract_json(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", choices=["test", "train"], required=True)
    ap.add_argument("--humanizer", choices=["claude", "codex"], required=True)
    ap.add_argument("--strategies", default="simple,instruido,parafrasis")
    ap.add_argument("--heldout", required=True, help="dir con ai_alia.jsonl / train_alia.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=str(Path.home() / "workspace/iadetector-espanol-2026-12-18/fase-hc"))
    ap.add_argument("--list-sources", action="store_true")
    args = ap.parse_args()
    src = sources(args.sources, args.heldout)
    if args.list_sources:
        for s in src:
            print(s["id"], s["gen"], words(s["text"]))
        return 0
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                m = json.loads(line)["meta"]
                done.add((m["source_id"], m["strategy"]))
    model = "claude-sonnet (Claude Code -p)" if args.humanizer == "claude" else "codex exec (modelo por defecto)"
    with open(args.out, "a", encoding="utf-8") as fh:
        for strategy in args.strategies.split(","):
            pending = [s for s in src if (s["id"], strategy) not in done]
            for i in range(0, len(pending), BATCH):
                batch = pending[i:i + BATCH]
                textos = "\n\n".join(f"[id: t{k + 1}]\n{s['text']}" for k, s in enumerate(batch))
                prompt = PROMPTS[strategy] + FORMAT.format(textos=textos)
                for attempt in (1, 2):
                    try:
                        items = call(args.humanizer, prompt, args.workdir)
                        break
                    except Exception as e:
                        print(f"ERROR {strategy} lote {batch[0]['id']} intento {attempt}: {e}", flush=True)
                        items = []
                        time.sleep(5)
                got = {str(it.get("id")): it.get("texto", "") for it in items if isinstance(it, dict)}
                for k, s in enumerate(batch):
                    t = (got.get(f"t{k + 1}") or "").strip()
                    ratio = words(t) / max(words(s["text"]), 1)
                    if not t or not (0.5 <= ratio <= 1.8):
                        print(f"  DESCARTADO {strategy} {s['id']} ({words(t)} pal., ratio {ratio:.2f})", flush=True)
                        continue
                    fh.write(json.dumps({
                        "question": f"hum:{args.humanizer}:{strategy}:{s['id']}",
                        "chatgpt_answers": [t],
                        "meta": {"source_id": s["id"], "source_generator": s["gen"],
                                 "source_group": s["group"], "source_split": args.sources,
                                 "humanizer": args.humanizer, "humanizer_model": model,
                                 "strategy": strategy, "prompt_version": PROMPT_VERSION,
                                 "generated": date.today().isoformat()}}, ensure_ascii=False) + "\n")
                    fh.flush()
                print(f"OK {args.humanizer} {strategy} {i + len(batch)}/{len(pending)}", flush=True)
    print("FIN", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
