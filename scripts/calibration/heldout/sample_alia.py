#!/usr/bin/env python3
"""Held-out de IA con generadores NO vistos en el entrenamiento: corpus ALIA (SINAI).

Fuente: SINAI/ALIA-es-cultural-heritage-synthetic-instructions (Hugging Face,
CC BY-SA 4.0), respuestas en español generadas con la metodología Magpie por
phi-4 (Microsoft), Qwen3.6-35B-A3B (Alibaba), kimi-k2.6 (Moonshot) y
gemma-4-31B-it (Google; familia de Gemini, que SÍ está en el entrenamiento:
se reporta aparte como «familia vista»). Ninguno de los cuatro modelos generó
texto del corpus de entrenamiento (Gemini, ChatGPT, Claude).

El archivo pesa 4,9 GB: se descargan 60 tramos de 1,5-3 MB por rango HTTP en
posiciones fijas (el archivo está ordenado por modelo en bloques) y se muestrea.
Transformación «copia de chat sin formato», declarada: se quitan encabezados
markdown, negritas y cursivas, y las viñetas pasan a frases (punto final si
falta). Es lo que hace quien pega una respuesta de chat en un documento. Solo se
admiten respuestas en prosa (sin tablas; ≥70 % de las palabras en párrafos de
≥20 palabras), recortadas en límite de oración a 200-320 palabras.

Uso: python3 -I sample_alia.py <cache_dir> <salida.jsonl> [--per-model 30] [--seed 11]
     [--exclude <otro.jsonl>]...   (pool disjunto: ni las mismas instancias ni las mismas preguntas)
     [--native LO HI]   (respuestas CORTAS por naturaleza: longitud completa en [LO, HI]
                         palabras, sin recortar; para el held-out de textos cortos)
Evaluación: --per-model 30 --seed 11 → ai_alia.jsonl.
Entrenamiento (experimento LOGO): --per-model 150 --seed 12 --exclude ai_alia.jsonl.
Cortos nativos (fase humanizado/cortos): --per-model 40 --seed 31 --native 60 160
  --exclude ai_alia.jsonl --exclude train_alia.jsonl → ai_alia_cortos.jsonl.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import urllib.request

URL = ("https://huggingface.co/datasets/SINAI/ALIA-es-cultural-heritage-synthetic-instructions"
       "/resolve/main/ALIA-es-cultural-synthetic-instructions.jsonl")
SIZE = 4902020736


def download(cache):
    os.makedirs(cache, exist_ok=True)
    plan = [(f"chunk_{i}.bin", int(SIZE * i / 12), 3_000_000) for i in range(12)]
    plan += [(f"fine_{i}.bin", int(SIZE * (i + 0.5) / 48), 1_500_000) for i in range(48)]
    for name, off, length in plan:
        path = os.path.join(cache, name)
        if os.path.exists(path):
            continue
        req = urllib.request.Request(URL, headers={"Range": f"bytes={off}-{off + length}",
                                                   "User-Agent": "IAdetector-research/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())


def words(t):
    return len(re.findall(r"[^\W_]+", t))


def unformat(text):
    """Copia de chat sin formato: sin encabezados ni negritas; viñetas → frases."""
    out, cleaned = [], False
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            out.append("")
            continue
        if re.match(r"#{1,6}\s", s) or re.fullmatch(r"[-*_]{3,}", s):
            cleaned = True
            continue
        m = re.match(r"([-•]|\*(?=\s)|\d+[.)])\s+(.*)", s)
        if m:
            cleaned = True
            s = m.group(2)
        if "*" in s or "__" in s:
            cleaned = True
            s = s.replace("**", "").replace("__", "").replace("*", "").strip()
        if m and s and s[-1] not in ".!?:;":
            s += "."
        out.append(s)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, cleaned


def is_prose(text):
    """Sin tablas y con ≥70 % de las palabras en líneas de párrafo (≥20 palabras)."""
    lines = [l for l in text.split("\n") if l.strip()]
    if any(l.lstrip().startswith("|") for l in lines):
        return False
    total = sum(words(l) for l in lines)
    para = sum(words(l) for l in lines if words(l) >= 20)
    return total > 0 and para / total >= 0.7


def trim(text, lo=200, hi=320):
    """Recorta en límite de oración para quedar en [lo, hi] palabras (como el corpus)."""
    if words(text) <= hi:
        return text if words(text) >= lo else None
    sents = re.split(r"(?<=[.!?])(\s+)(?=[A-ZÁÉÍÓÚÑ¿¡])", text)
    acc = ""
    for i in range(0, len(sents), 2):
        piece = sents[i] + (sents[i + 1] if i + 1 < len(sents) else "")
        if words(acc + piece) > hi:
            break
        acc += piece
    acc = acc.strip()
    return acc if words(acc) >= lo else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--per-model", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--exclude", action="append", default=[],
                    help="jsonl ya muestreado: sus instancias y preguntas no se repiten (repetible)")
    ap.add_argument("--native", nargs=2, type=int, metavar=("LO", "HI"),
                    help="solo respuestas cuya longitud completa está en [LO, HI]; sin recorte")
    args = ap.parse_args()
    download(args.cache)
    pool, seen = {}, set()
    excluded_questions = set()
    for path in args.exclude:
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            seen.add(rec["question"].split(":", 1)[1])
            excluded_questions.add(rec["meta"].get("prompt", ""))
    for path in sorted(glob.glob(os.path.join(args.cache, "*.bin"))):
        for line in open(path, "rb").read().split(b"\n")[1:-1]:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d["instance_id"] in seen or d["question"] in excluded_questions:
                continue
            seen.add(d["instance_id"])
            text, cleaned = unformat(d["response"])
            if not is_prose(text):
                continue
            if args.native:
                lo, hi = args.native
                text = text if lo <= words(text) <= hi else None
            else:
                text = trim(text)
            if not text:
                continue
            pool.setdefault(d["response_model"], []).append((d, text, cleaned))
    rng = random.Random(args.seed)
    with open(args.out, "w", encoding="utf-8") as out:
        for model in sorted(pool):
            items = pool[model]
            rng.shuffle(items)
            for d, text, cleaned in items[:args.per_model]:
                out.write(json.dumps({
                    "question": f"alia:{d['instance_id']}",
                    "chatgpt_answers": [text],
                    "meta": {"generator": model, "markdown_removed": cleaned,
                             "prompt": d["question"],
                             "task_type": d.get("task_type"),
                             "question_style": d.get("question_variation_style"),
                             "source": "SINAI/ALIA-es-cultural-heritage-synthetic-instructions",
                             "license": "CC BY-SA 4.0"}}, ensure_ascii=False) + "\n")
            print(f"{model}: {len(items)} candidatos, {min(len(items), args.per_model)} escritos",
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
