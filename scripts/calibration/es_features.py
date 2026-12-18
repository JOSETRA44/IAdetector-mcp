#!/usr/bin/env python3
"""Réplica en Python de las señales estadísticas del motor (sin los modelos ONNX).

Para análisis de errores y experimentos rápidos en español: en el perfil español
los dos modelos ONNX ingleses pesan ≈0 (onnx-classifier −0,004; perplexity
−0,006), así que el logit depende solo de las cinco señales estadísticas, que
aquí se reimplementan línea a línea a partir de src/IAdetector.Infrastructure/
Signals/*.cs y src/IAdetector.Core/Domain/TextTokenizer.cs. La fidelidad se
comprueba con `python3 es_features.py --validate`, que compara contra los
features_*.csv extraídos con el motor real (tools/IAdetector.Calibration).

La decisión final de cualquier cambio se mide SIEMPRE con el motor real; esta
réplica sirve para iterar y para obtener los valores crudos (B, palabras,
oraciones), que el CSV del motor no guarda.

Uso como módulo:  from es_features import analyze, logit_prob
"""
import gzip
import json
import math
import re
import sys
from pathlib import Path

SIGNALS = ["burstiness", "type-token-ratio", "lexical-entropy", "compression-ratio",
           "ngram-repetition", "onnx-classifier", "perplexity"]

_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text):
    """SentenceBoundaryRegex: corta tras .!? + espacios si sigue mayúscula, ¿ o ¡."""
    if not text or not text.strip():
        return []
    parts, last = [], 0
    for m in _BOUNDARY.finditer(text):
        nxt = text[m.end():m.end() + 1]
        if nxt and (nxt.isupper() or nxt in "¿¡"):
            parts.append(text[last:m.start()])
            last = m.end()
    parts.append(text[last:])
    return [p.strip() for p in parts if p.strip()]


def split_words(text):
    return _WORD.findall(text) if text and text.strip() else []


def _map(value, at_zero, at_one):
    if at_zero == at_one:
        return 0.5
    return min(1.0, max(0.0, (value - at_zero) / (at_one - at_zero)))


def analyze(text):
    """Devuelve {señal: (score_normalizado, hasdata, valor_crudo)} + metadatos."""
    text = text.strip()
    sentences = split_sentences(text)
    words = split_words(text)
    out = {"_words": len(words), "_sentences": len(sentences), "_lang": detect_language(text)}

    # burstiness (MinSentences = 5)
    if len(sentences) < 5:
        out["burstiness"] = (0.5, 0, None)
    else:
        lengths = [len(split_words(s)) for s in sentences]
        lengths = [l for l in lengths if l > 0]
        mean = sum(lengths) / len(lengths)
        sd = math.sqrt(sum((l - mean) ** 2 for l in lengths) / len(lengths))
        if sd + mean == 0:
            out["burstiness"] = (0.5, 0, None)
        else:
            b = (sd - mean) / (sd + mean)
            out["burstiness"] = (_map(b, -0.05, -0.65), 1, b)
            out["_mean_sentence_len"] = mean
            out["_sd_sentence_len"] = sd

    lower = [w.lower() for w in words]

    # type-token-ratio (MinWords = 400)
    if len(words) < 400:
        out["type-token-ratio"] = (0.5, 0, None)
    else:
        ttr = len(set(lower)) / len(words)
        out["type-token-ratio"] = (_map(ttr, 0.55, 0.25), 1, ttr)

    # lexical-entropy (MinWords = 400)
    freqs = {}
    for w in lower:
        freqs[w] = freqs.get(w, 0) + 1
    if len(words) < 400 or len(freqs) <= 1:
        out["lexical-entropy"] = (0.5, 0, None)
    else:
        total = len(words)
        h = -sum(c / total * math.log2(c / total) for c in freqs.values())
        rel = h / math.log2(len(freqs))
        out["lexical-entropy"] = (_map(rel, 0.9, 0.6), 1, rel)

    # compression-ratio (MinBytes = 2000)
    raw = text.encode("utf-8")
    if len(raw) < 2000:
        out["compression-ratio"] = (0.5, 0, None)
    else:
        ratio = len(gzip.compress(raw, compresslevel=9, mtime=0)) / len(raw)
        out["compression-ratio"] = (_map(ratio, 0.42, 0.28), 1, ratio)

    # ngram-repetition (MinWords = 200, N = 3)
    if len(words) < 200:
        out["ngram-repetition"] = (0.5, 0, None)
    else:
        counts = {}
        for i in range(len(lower) - 2):
            t = (lower[i], lower[i + 1], lower[i + 2])
            counts[t] = counts.get(t, 0) + 1
        total = sum(counts.values())
        rep = sum(c for c in counts.values() if c > 1)
        r = rep / total if total else 0.0
        out["ngram-repetition"] = (_map(r, 0.05, 0.35), 1, r)

    # Modelos ONNX ingleses: ≈0 ante cualquier texto en español (docs/SPANISH.md);
    # su peso en el perfil español es ≈0, así que su valor exacto no mueve el logit.
    out["onnx-classifier"] = (0.0, 1, None)
    out["perplexity"] = (0.0, 1, None)
    return out


_ES_FW = set("""el la los las un una unos unas de del en y o que es son con por para al lo como
más pero sus se no sí también cuando muy sin sobre entre hasta desde donde este esta estos estas
ese esa mi su ya fue han ser está están hay le les ni si""".split())
_EN_FW = set("""the of and a an in is you that it he was for on are with as i his they be at one have
this from or had by were but not what all we can her has there been if will would do does did
their which who when where how my me him she us""".split())


def detect_language(text):
    """Réplica de LanguageDetector (Core): 'es', 'en' o 'unknown'.
    OJO: «a» cuenta como inglés (también es preposición española), como en C#."""
    es = en = 0
    for w in split_words(text):
        w = w.lower()
        if w in _ES_FW:
            es += 1
        elif w in _EN_FW:
            en += 1
    total = es + en
    if total < 5 or max(es, en) / total < 0.65:
        return "unknown"
    return "es" if es > en else "en"


def logit_prob(feats, weights_doc):
    W, B = weights_doc["weights"], weights_doc["intercept"]
    if not any(feats[s][1] for s in SIGNALS):
        return 0.5
    z = B + sum(W[s] * feats[s][0] for s in SIGNALS)
    return 1 / (1 + math.exp(-z))


def iter_hc3(path):
    """Itera (question_id, label, texto) en el mismo orden que la herramienta de calibración."""
    qid = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        qid += 1
        for key, label in (("human_answers", 0), ("chatgpt_answers", 1)):
            for t in row.get(key, []):
                if t and t.strip():
                    yield qid, label, t, row


def _validate():
    import csv
    here = Path(__file__).resolve().parent / "data" / "es"
    pairs = [(here / "es_eval.jsonl", here / "features_before.csv")]
    pairs += [(here / f"train_es_part{i}_21.jsonl", None) for i in (1, 2, 3)]
    csv_rows = list(csv.DictReader(open(here / "features_train_21.csv")))
    texts = []
    for i in (1, 2, 3):
        texts += [t for _, _, t, _ in iter_hc3(here / f"train_es_part{i}_21.jsonl")]
    checks = [(texts, csv_rows)]
    texts_eval = [t for _, _, t, _ in iter_hc3(here / "es_eval.jsonl")]
    checks.append((texts_eval, list(csv.DictReader(open(here / "features_before.csv")))))
    worst = {s: 0.0 for s in SIGNALS[:5]}
    mism = {s: 0 for s in SIGNALS[:5]}
    n = 0
    for tx, rows in checks:
        assert len(tx) == len(rows), (len(tx), len(rows))
        for t, r in zip(tx, rows):
            f = analyze(t)
            n += 1
            for s in SIGNALS[:5]:
                if int(r[f"{s}_hasdata"]) != f[s][1]:
                    mism[s] += 1
                worst[s] = max(worst[s], abs(float(r[s]) - f[s][0]))
    print(f"Validación contra el motor real ({n} textos):")
    for s in SIGNALS[:5]:
        print(f"  {s:18s} hasdata distinto: {mism[s]:3d} | máx |Δscore| = {worst[s]:.4f}")
    return 0


if __name__ == "__main__":
    if "--validate" in sys.argv:
        sys.exit(_validate())
    print(__doc__)
