#!/usr/bin/env python3
"""Clase IA emparejada en registro informal (fase «informal-ia», 2026-12-19).

Para un subconjunto determinista de los comentarios humanos del corpus informal
(discusiones de es.wikipedia), un LLM escribe un comentario de discusión «nuevo» con:
  - SOLO el título del artículo (la página base) como tema,
  - una extensión objetivo (palabras del humano emparejado) y su banda de longitud,
  - una intención genérica asignada al azar (lista fija, PROMPTS.md).
NUNCA se muestra el texto humano ni nada derivado de él (ni sección, ni hilo, ni fecha).

Generadores: Codex (gpt-6-luna) y Claude (claude-sonnet-5-5), en llamadas aisladas
(`codex exec --ephemeral` en un directorio vacío; `claude -p` sin herramientas, sin MCP, sin
fuentes de configuración ni sesión persistente). Dos tipos de prompt: «simple» y «editor»
(imitar a un editor). Celdas generador×prompt equilibradas dentro de cada split×banda y
alternadas dentro de cada página (el generador no queda confundido con página/banda/prompt).

Subcomandos:
  plan     <manifest.jsonl> <plan.jsonl>                 selección + asignación (determinista)
  generate <plan.jsonl> <raw_dir> [--workers N] [--only codex|claude] [--limit-batches N]
           reanudable: un archivo por lote en raw_dir; los lotes hechos se saltan.
Salida cruda: raw_dir/batch_<id>.json con los textos y metadatos; el filtrado va aparte
(filter_informal_ia.py). Los textos van fuera del repo.
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

PROMPT_VERSION = "2026-12-19.informal-ia.2"
SEED = 1219
BATCH = 8
CODEX = str(Path.home() / ".local/bin/codex")
CLAUDE = str(Path.home() / ".local/bin/claude")
MODELS = {"codex": "gpt-6-luna", "claude": "claude-sonnet-5-5"}
CELLS = [("codex", "simple"), ("codex", "editor"), ("claude", "simple"), ("claude", "editor")]
BANDS = {"060-099": (60, 99), "100-139": (100, 139), "140-200": (140, 200), "201-300": (201, 300)}

INTENTS = [
    "proponer un cambio o una ampliación concreta del artículo",
    "señalar que a un dato le falta fuente o poner en duda una fuente que se usa",
    "discrepar de una edición reciente de otro editor y explicar por qué",
    "plantear un problema de neutralidad o de punto de vista en el artículo",
    "discutir el título, la grafía de un nombre o cómo están organizadas las secciones",
    "contestar a otro editor en una discusión ya empezada (sin citarlo ni nombrarlo)",
    "preguntar una duda sobre un dato o una afirmación del artículo",
    "opinar si cierta información es relevante o si debería quitarse",
]

COMMON_RULES = """Reglas para todos los comentarios:
- Solo el texto del comentario, en español.
- Sin firma, sin nombres de usuario, sin saludar ni mencionar a nadie por su nombre, sin fechas.
- Sin wikicódigo, sin Markdown, sin listas ni títulos.
- Respeta la extensión indicada para cada comentario.
- Si no conoces bien el tema, escribe igualmente un comentario verosímil.

Responde ÚNICAMENTE con un array JSON válido, sin texto adicional ni bloques de código,
con un objeto por comentario y en el mismo orden: [{{"id": "<id exacto>", "texto": "<comentario>"}}]"""

PROMPTS = {
    "simple": """Escribe comentarios para la página de discusión de artículos de Wikipedia en español.
Para cada uno se indica el artículo, la extensión aproximada en palabras y la intención del comentario.

Comentarios:
{items}

""" + COMMON_RULES,
    "editor": """Imagina que eres un editor habitual de Wikipedia en español y que participas en las
páginas de discusión de varios artículos. Para cada artículo de la lista, escribe el comentario que
dejarías tú en su página de discusión: con tu propia voz, en primera persona, con el tono natural de
una discusión entre editores (puedes dudar, matizar, discrepar o preguntar, y usar expresiones
coloquiales), sin que suene a texto redactado ni a respuesta de asistente. Cada comentario es
independiente de los demás. Se indica la extensión aproximada en palabras y la intención.

Comentarios:
{items}

""" + COMMON_RULES,
}


def h(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16)


def words(t):
    return len(re.findall(r"[^\W_]+", t or ""))


def cmd_plan(a):
    man = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    pages = defaultdict(list)
    for r in man:
        pages[(r["split"], r["base_page"])].append(r)
    chosen = []
    for (split, page), rows in sorted(pages.items()):
        rows = sorted(rows, key=lambda r: h(f"{SEED}:pick:{r['id']}"))
        n = len(rows)
        if split == "train":
            k = {1: 1, 2: 1, 3: 2}.get(n, 3)
        else:
            k = 2 if (n >= 4 and h(f"{SEED}:val2:{page}") % 3 == 0) else 1
        chosen += rows[:k]
    # celdas generador×prompt: equilibradas dentro de split×banda, alternando dentro de cada página
    rng = random.Random(SEED)
    plan = []
    strata = defaultdict(list)
    for r in chosen:
        strata[(r["split"], r["length_band"])].append(r)
    for key in sorted(strata):
        rows = sorted(strata[key], key=lambda r: (h(f"{SEED}:page:{r['base_page']}"), r["id"]))
        cells = []
        while len(cells) < len(rows):
            blk = CELLS[:]
            rng.shuffle(blk)
            cells += blk
        intents = []
        while len(intents) < len(rows):
            blk = list(range(len(INTENTS)))
            rng.shuffle(blk)
            intents += blk
        for r, (gen, pt), it in zip(rows, cells, intents):
            plan.append({"slot": f"iainf:{r['id']}", "paired_with": r["id"], "split": r["split"],
                         "base_page": r["base_page"], "length_band": r["length_band"], "target_words": r["words"],
                         "generator": gen, "model": MODELS[gen], "prompt_type": pt, "intent_idx": it,
                         "intent": INTENTS[it]})
    # lotes: por split×generador×prompt, orden barajado (páginas mezcladas)
    groups = defaultdict(list)
    for p in plan:
        groups[(p["split"], p["generator"], p["prompt_type"])].append(p)
    out = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda p: h(f"{SEED}:batch:{p['slot']}"))
        for i in range(0, len(g), BATCH):
            bid = f"{key[0][:3]}-{key[1]}-{key[2]}-{i // BATCH:03d}"
            for p in g[i:i + BATCH]:
                out.append({**p, "batch": bid})
    with open(a.out, "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    c = Counter((p["split"], p["generator"], p["prompt_type"]) for p in out)
    print(f"plan: {len(out)} textos en {len({p['batch'] for p in out})} lotes")
    for k in sorted(c):
        print(f"  {k}: {c[k]}")
    print("  por split×banda×generador:",
          dict(sorted(Counter((p['split'], p['length_band'], p['generator']) for p in out).items())))
    pg = defaultdict(set)
    for p in out:
        pg[(p["split"], p["base_page"])].add(p["generator"])
    print(f"  páginas con ≥2 textos IA: {sum(1 for k, v in pg.items() if True)}; "
          f"con ambos generadores: {sum(1 for v in pg.values() if len(v) == 2)}")


def build_prompt(batch):
    items = []
    for k, p in enumerate(batch):
        items.append(f"[id: c{k + 1}] Artículo: «{p['base_page']}»; unas {p['target_words']} palabras "
                     f"(entre {round(0.9 * p['target_words'])} y {round(1.15 * p['target_words'])}); "
                     f"intención: {p['intent']}")
    return PROMPTS[batch[0]["prompt_type"]].format(items="\n".join(items))


def extract_json(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        raise RuntimeError(f"sin JSON en la salida: {raw[:300]}")
    return json.loads(m.group(0), strict=False)


class QuotaError(RuntimeError):
    pass


QUOTA_RE = re.compile(r"usage limit|rate limit|quota|limit reached|resets? (?:at|in)|429|out of credits|"
                      r"hit your limit", re.I)


def call(gen, prompt, workdir):
    if gen == "codex":
        last = Path(workdir) / f"codex-lastmsg-{os.getpid()}-{threading.get_ident()}.txt"
        last.unlink(missing_ok=True)
        res = subprocess.run([CODEX, "exec", "-m", MODELS["codex"], "--ephemeral", "--color", "never",
                              "--skip-git-repo-check", "-o", str(last), prompt],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200, cwd=str(workdir))
        if not last.exists() or not last.read_text(encoding="utf-8").strip():
            tail = f"{res.stdout[-400:]} {res.stderr[-400:]}"
            if QUOTA_RE.search(tail):
                raise QuotaError(f"codex cuota: {tail}")
            raise RuntimeError(f"codex rc={res.returncode}: {tail}")
        raw = last.read_text(encoding="utf-8")
        last.unlink(missing_ok=True)
        return extract_json(raw), raw
    res = subprocess.run([CLAUDE, "-p", "--model", MODELS["claude"], "--tools", "", "--strict-mcp-config",
                          "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
                          "--system-prompt", "Eres un asistente útil.", "--output-format", "json", prompt],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200, cwd=str(workdir))
    try:
        d = json.loads(res.stdout)
    except Exception:
        tail = f"{res.stdout[-400:]} {res.stderr[-400:]}"
        if QUOTA_RE.search(tail):
            raise QuotaError(f"claude cuota: {tail}")
        raise RuntimeError(f"claude rc={res.returncode}: {tail}")
    raw = d.get("result") or ""
    if d.get("is_error"):
        if QUOTA_RE.search(raw):
            raise QuotaError(f"claude cuota: {raw[:400]}")
        raise RuntimeError(f"claude error: {raw[:400]}")
    used = list((d.get("modelUsage") or {}).keys())
    if used and MODELS["claude"] not in used:
        raise RuntimeError(f"claude modelo inesperado: {used}")
    return extract_json(raw), raw


def run_batch(bid, batch, raw_dir, workdir):
    prompt = build_prompt(batch)
    gen = batch[0]["generator"]
    last_err = None
    for attempt in (1, 2, 3):
        try:
            items, raw = call(gen, prompt, workdir)
            got = {str(it.get("id")): it.get("texto", "") for it in items if isinstance(it, dict)}
            texts = []
            for k, p in enumerate(batch):
                texts.append({**p, "text": (got.get(f"c{k + 1}") or "").strip()})
            rec = {"batch": bid, "generator": gen, "model": MODELS[gen], "prompt_type": batch[0]["prompt_type"],
                   "prompt_version": PROMPT_VERSION, "attempt": attempt,
                   "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "texts": texts}
            tmp = raw_dir / f"batch_{bid}.json.tmp"
            json.dump(rec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            tmp.rename(raw_dir / f"batch_{bid}.json")
            return bid, sum(1 for t in texts if t["text"]), None
        except QuotaError:
            raise
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"ERROR {bid} intento {attempt}: {str(e)[:300]}", flush=True)
            time.sleep(10 * attempt)
    return bid, 0, last_err


def cmd_generate(a):
    plan = [json.loads(l) for l in open(a.plan, encoding="utf-8") if l.strip()]
    raw_dir = Path(a.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    batches = defaultdict(list)
    for p in plan:
        batches[p["batch"]].append(p)
    todo = [b for b in sorted(batches) if not (raw_dir / f"batch_{b}.json").exists()]
    if a.only:
        todo = [b for b in todo if batches[b][0]["generator"] == a.only]
    if a.split:
        todo = [b for b in todo if batches[b][0]["split"] == a.split]
    # intercalar generadores para repartir carga
    by_gen = defaultdict(list)
    for b in todo:
        by_gen[batches[b][0]["generator"]].append(b)
    inter = []
    for i in range(max((len(v) for v in by_gen.values()), default=0)):
        for g in sorted(by_gen):
            if i < len(by_gen[g]):
                inter.append(by_gen[g][i])
    if a.limit_batches:
        inter = inter[: a.limit_batches]
    print(f"{datetime.now(timezone.utc):%H:%M:%S} UTC lotes pendientes {len(inter)} de {len(batches)}", flush=True)
    stop = threading.Event()
    done = failed = 0
    quota_hit = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {}
        for b in inter:
            futs[pool.submit(lambda b=b: None if stop.is_set() or batches[b][0]["generator"] in quota_hit
                             else run_batch(b, batches[b], raw_dir, workdir))] = b
        for fut in as_completed(futs):
            b = futs[fut]
            try:
                r = fut.result()
            except QuotaError as e:
                g = batches[b][0]["generator"]
                quota_hit[g] = str(e)[:400]
                print(f"CUOTA {g}: {str(e)[:400]}", flush=True)
                continue
            if r is None:
                continue
            bid, n, err = r
            if err:
                failed += 1
            else:
                done += 1
            print(f"{datetime.now(timezone.utc):%H:%M:%S} {'OK' if not err else 'FALLO'} {bid} ({n} textos) "
                  f"[hechos {done}, fallidos {failed}]", flush=True)
    left = [b for b in sorted(batches) if not (raw_dir / f"batch_{b}.json").exists()]
    print(f"FIN: lotes hechos en esta corrida {done}, fallidos {failed}; pendientes totales {len(left)}; "
          f"cuota agotada: {quota_hit or 'no'}", flush=True)
    return 3 if quota_hit else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("manifest")
    p.add_argument("out")
    g = sub.add_parser("generate")
    g.add_argument("plan")
    g.add_argument("raw_dir")
    g.add_argument("--workdir", default=str(Path.home() / "workspace/iadetector-espanol-2026-12-18/fase-informal-ia/gen_work"))
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--only", choices=["codex", "claude"])
    g.add_argument("--split", choices=["train", "validacion"])
    g.add_argument("--limit-batches", type=int, default=0)
    a = ap.parse_args()
    return cmd_plan(a) if a.cmd == "plan" else cmd_generate(a)


if __name__ == "__main__":
    sys.exit(main())
