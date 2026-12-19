"""Utilidades compartidas del corpus de ENTRENAMIENTO de resúmenes académicos humanos (es, pre-2022).

Limpieza, conteo de palabras, normalización para deduplicar (hash + shingles) y
carga de los conjuntos YA USADOS (banco V6, fase humanizado/cortos, entrenamiento
V6 del repo, sondas). Sin dependencias fuera de la biblioteca estándar.
"""
import hashlib
import html
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

UA = {"User-Agent": "IAdetector-research/1.0 (corpus de resumenes academicos; contacto via github.com/JOSETRA44)"}
MIN_W, MAX_W = 60, 300
YEAR_MIN, YEAR_MAX = 2000, 2021  # pre-2022 estricto por fecha de publicación/emisión
STRUCT_RE = re.compile(r"\b(Objetivos?|M[ée]todos?|Metodolog[íi]a|Resultados|Conclusi[óo]n(es)?|Introducci[óo]n|"
                       r"Antecedentes|Material(es)? y m[ée]todos?|Discusi[óo]n|Fundamento|Prop[óo]sito)\s*:", re.I)
_WORD = re.compile(r"[^\W_]+")


def get(url, timeout=60, tries=3, pause=3.0):
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - se reintenta y se propaga el último error
            last = e
            if getattr(e, "code", None) in (400, 401, 403, 404, 418):
                break
            time.sleep(pause * (i + 1))
    raise last


def words(t):
    return len(_WORD.findall(t or ""))


def clean(t):
    t = re.sub(r"<[^>]+>", " ", t or "")
    t = html.unescape(t)
    return re.sub(r"[ \t\r\f\v]+", " ", t).strip()


_HEAD = re.compile(r"^\s*(RESUMEN|Resumen|RESUMO|Resumo|SUMARIO|Sumario)\s*[:.\-–—]?\s*", re.U)
_TAIL = re.compile(r"\s*(\b(Palabras?[ -]?clave?s?|PALABRAS?[ -]?CLAVES?|Descriptores|DESCRIPTORES|Key ?words|KEY ?WORDS|"
                   r"Keywords|ABSTRACT|Abstract|Summary|SUMMARY)\b\s*[:.\-–—]?).*$", re.S)


def tidy_abstract(t):
    """Quita el rótulo inicial «Resumen:» y cola de palabras clave / abstract en inglés pegado.

    Devuelve (texto, recortado: bool)."""
    t = clean(t)
    t = re.sub(r"\s*\n\s*", " ", t)
    t2 = _HEAD.sub("", t, count=1)
    m = _TAIL.search(t2)
    cut = False
    if m and words(t2[: m.start()]) >= 40:
        t2 = t2[: m.start()].rstrip()
        cut = True
    return t2.strip(), cut or (t2 != t)


def looks_spanish(t):
    w = re.findall(r"[a-záéíóúñü]+", t.lower())
    es = sum(x in ("el", "la", "de", "que", "los", "las", "en", "del", "se", "y", "por", "una") for x in w)
    en = sum(x in ("the", "of", "and", "to", "is", "was", "in", "this", "that", "with") for x in w)
    pt = sum(x in ("não", "são", "uma", "também", "foi", "pelo", "pela", "às", "estudo") for x in w)
    return es > 3 * max(en, 1) and pt < 3


def is_prose(t):
    return t.count(".") >= 2 and not re.search(r"(;\s*\w+){8,}", t)


def structured(t):
    return bool(STRUCT_RE.search(t))


def length_band(n):
    if n < 100:
        return "060-099"
    if n < 140:
        return "100-139"
    if n <= 200:
        return "140-200"
    return "201-300"


# ---------- normalización para deduplicar ----------

def norm_text(t):
    t = unicodedata.normalize("NFKD", (t or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", t))


def norm_hash(t):
    return hashlib.sha256(norm_text(t).encode("utf-8")).hexdigest()


def raw_hash(t):
    return hashlib.sha256((t or "").encode("utf-8")).hexdigest()


def shingles(t, k=5):
    w = norm_text(t).split()
    if len(w) < k:
        return {_h64(" ".join(w))} if w else set()
    return {_h64(" ".join(w[i:i + k])) for i in range(len(w) - k + 1)}


def _h64(s):
    # hash estable entre procesos (el hash() de Python cambia con PYTHONHASHSEED)
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def norm_title(t):
    n = norm_text(t)
    return n if len(n.split()) >= 4 else ""  # títulos de <4 palabras no sirven para emparejar


# ---------- conjuntos previos ----------

def prior_files(workdir, repo_calib):
    """Todos los conjuntos ya usados (rutas que existan)."""
    W, R = Path(workdir), Path(repo_calib)
    files = sorted((W / "heldout").glob("*.jsonl")) + sorted((W / "fase-hc" / "heldout").glob("*.jsonl"))
    files += sorted((W / "fase-hc" / "heldout" / "scielo_parts").glob("*.jsonl"))
    files += sorted((R / "data" / "es").glob("*.jsonl"))
    return [f for f in files if f.exists()]


def iter_prior_texts(path):
    """(id, texto, título|None) de cualquier formato de los conjuntos previos.

    Incluye el abstract inglés guardado en meta y los textos humanizados (sus fuentes
    están en los propios conjuntos de V6 que también se recorren)."""
    for n, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        row = json.loads(line)
        meta = row.get("meta") or {}
        rid = str(row.get("question", n))
        title = meta.get("title")
        for key in ("human_answers", "chatgpt_answers"):
            for t in row.get(key) or []:
                if t and t.strip():
                    yield rid, t, title
        if row.get("text"):
            yield rid, row["text"], title
        if title and not row.get("human_answers") and not row.get("chatgpt_answers") and not row.get("text"):
            yield rid, "", title


def prior_ids(path):
    """Identificadores de origen (pid SciELO, uuid DSpace) presentes en un conjunto previo."""
    out = set()
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        q = str(row.get("question", ""))
        out.add(q.split(":")[-1])
        meta = row.get("meta") or {}
        for k in ("paired_with", "url"):
            v = meta.get(k)
            if v:
                out.add(str(v).rstrip("/").split(":")[-1].split("/")[-1].split("pid=")[-1].split("&")[0])
    out.discard("")
    return out


def fakedes_texts(workdir):
    """Textos del CSV crudo de FakeDeS (fuente del banco V6), si existe."""
    import csv
    p = Path(workdir) / "descargas" / "fakedes" / "test.csv"
    if not p.exists():
        return []
    csv.field_size_limit(10 ** 8)
    out = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for i, row in enumerate(csv.DictReader(f)):
            for k in ("TEXT", "Text", "text", "HEADLINE", "Headline"):
                if row.get(k):
                    out.append((f"fakedes_raw:{i}:{k}", row[k], None))
    return out
