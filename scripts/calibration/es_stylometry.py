#!/usr/bin/env python3
"""Rasgos estilométricos en español (experimento de la rama mejora/espanol-analisis-2026-12-18).

Hipótesis: en español el perfil decide casi solo con la burstiness (varianza de la
longitud de oración), que fuera del corpus de entrenamiento se solapa entre
humanos e IA. Estos rasgos miden otra cosa — CÓMO se escribe, no de qué — y
funcionan desde ~100 palabras:

  * frecuencia relativa de ~110 palabras funcionales (artículos, preposiciones,
    conjunciones, pronombres, auxiliares, adverbios frecuentes);
  * puntuación por palabra (coma, punto y coma, dos puntos, paréntesis,
    comillas, raya/guion largo, interrogación/exclamación) y proporción de
    tokens numéricos;
  * tasa de un léxico a priori de «español de LLM» (adjetivos evaluativos y
    fórmulas: «fundamental», «crucial», «fomentar», «no solo… sino también»,
    «en resumen»…), fijado ANTES de ver los held-out;
  * proporción de oraciones que empiezan con un conector discursivo;
  * diversidad léxica MATTR (ventana de 50 palabras), estable con la longitud.

Excluidos a propósito (decisión previa a medir, por riesgo de sesgo de registro):
longitud media de palabra y proporción de nombres propios (el registro académico
humano usa palabras largas; noticias y Wikipedia, muchos nombres propios: serían
atajos de registro, no de autoría). Sin rasgos de párrafo/saltos de línea
(artefacto de cómo se extrajo cada corpus).

La lista de rasgos y su orden es el contrato con la implementación C#
(SpanishStylometryAnalyzer): si cambia aquí, cambia allí.
"""
import re

from es_features import split_sentences, split_words

FUNCTION_WORDS = [
    "el", "la", "los", "las", "lo", "un", "una", "unos", "unas", "al", "del",
    "de", "en", "a", "por", "para", "con", "sin", "sobre", "entre", "hasta", "desde",
    "hacia", "según", "durante", "mediante", "ante", "tras", "contra", "bajo",
    "y", "e", "o", "u", "ni", "pero", "sino", "aunque", "porque", "pues", "que",
    "si", "como", "cuando", "donde", "mientras", "cual", "cuales", "quien", "quienes",
    "cuyo", "cuya", "se", "le", "les", "me", "te", "nos", "su", "sus", "mi", "mis",
    "él", "ella", "ellos", "ellas", "yo", "nosotros", "usted", "este", "esta", "estos",
    "estas", "ese", "esa", "esos", "esas", "aquel", "aquella", "esto", "eso",
    "es", "son", "era", "eran", "fue", "fueron", "ser", "sido", "está", "están", "estaba",
    "ha", "han", "había", "habían", "hay", "puede", "pueden",
    "no", "más", "muy", "también", "ya", "solo", "sólo", "así", "tan", "todo", "todos",
    "toda", "todas", "otro", "otra", "otros", "otras", "mismo", "misma", "cada",
    "además", "sin embargo", "incluso", "aún", "todavía", "luego", "entonces", "ahora",
]

PUNCTUATION = [
    ("p_comma", ","), ("p_semicolon", ";"), ("p_colon", ":"), ("p_paren", "("),
    ("p_quote", "«\"“"), ("p_dash", "—–"), ("p_question", "¿?"), ("p_exclam", "¡!"),
]

# Léxico a priori de «español de LLM» (unigramas y bigramas, en minúscula).
LLM_LEXICON = [
    "fundamental", "fundamentales", "crucial", "cruciales", "esencial", "esenciales",
    "clave", "fomentar", "fomenta", "fomentan", "promover", "promueve", "garantizar",
    "destacar", "destaca", "resaltar", "enriquecer", "enriquece", "fascinante",
    "invaluable", "significativo", "significativa", "significativamente", "diversos",
    "diversas", "variedad", "riqueza", "legado", "contribuir", "contribuye", "potenciar",
    "transformar", "transformador", "impacto", "desafíos", "oportunidades", "bienestar",
    "integral", "sostenible", "innovación", "asimismo", "profundamente", "reflejo",
    "testimonio", "vibrante", "notable", "notables", "inigualable", "sinfín",
    "amplia gama", "no solo", "sino también", "en resumen", "en conclusión",
    "en definitiva", "en última", "a lo largo", "cabe destacar", "es importante",
    "vale la pena", "papel fundamental", "papel crucial", "desempeña un", "juega un",
    "permite", "permiten", "aspectos", "ámbito", "ámbitos",
]

CONNECTORS = [
    "además", "asimismo", "por otro lado", "por otra parte", "en conclusión", "en resumen",
    "en definitiva", "sin embargo", "no obstante", "por lo tanto", "por ello", "por eso",
    "de esta manera", "de este modo", "así", "finalmente", "en primer lugar",
    "en segundo lugar", "por último", "en este sentido", "en este contexto", "en suma",
    "también", "hoy en día", "en la actualidad", "actualmente", "en general",
]

MIN_WORDS = 40      # por debajo: «sin datos» (0,5 imputado), igual que en C#
MATTR_WINDOW = 50

FEATURE_NAMES = (
    [f"fw:{w}" for w in FUNCTION_WORDS]
    + [name for name, _ in PUNCTUATION]
    + ["num_tokens", "llm_lexicon", "connector_start", "mattr50"]
)


def _count_phrase(lower_words, phrase):
    parts = phrase.split()
    if len(parts) == 1:
        return sum(1 for w in lower_words if w == parts[0])
    n = len(parts)
    return sum(1 for i in range(len(lower_words) - n + 1) if lower_words[i:i + n] == parts)


def mattr(lower_words, window=MATTR_WINDOW):
    if len(lower_words) < window:
        return len(set(lower_words)) / max(1, len(lower_words))
    total, counts = 0.0, {}
    for w in lower_words[:window]:
        counts[w] = counts.get(w, 0) + 1
    total += len(counts) / window
    for i in range(window, len(lower_words)):
        out, inn = lower_words[i - window], lower_words[i]
        counts[out] -= 1
        if counts[out] == 0:
            del counts[out]
        counts[inn] = counts.get(inn, 0) + 1
        total += len(counts) / window
    return total / (len(lower_words) - window + 1)


def features(text):
    """Vector en el orden de FEATURE_NAMES (tasas por palabra, salvo las indicadas)."""
    words = split_words(text)
    lower = [w.lower() for w in words]
    n = max(1, len(words))
    vec = [_count_phrase(lower, w) / n for w in FUNCTION_WORDS]
    vec += [sum(text.count(ch) for ch in chars) / n for _, chars in PUNCTUATION]
    vec.append(sum(1 for w in words if any(c.isdecimal() for c in w)) / n)  # = char.IsDigit (Nd)
    vec.append(sum(_count_phrase(lower, p) for p in LLM_LEXICON) / n)
    sents = split_sentences(text)
    starts = 0
    for s in sents:
        sl = [w.lower() for w in split_words(s)[:3]]
        if any(sl[:len(c.split())] == c.split() for c in CONNECTORS):
            starts += 1
    vec.append(starts / max(1, len(sents)))
    vec.append(mattr(lower))
    return vec


def has_data(text):
    return len(split_words(text)) >= MIN_WORDS


def model_document(mean, scale, coef, intercept, version, extra=None):
    """JSON-contrato que lee SpanishStylometryAnalyzer (C#): listas + modelo lineal."""
    doc = {
        "version": version,
        "minWords": MIN_WORDS,
        "mattrWindow": MATTR_WINDOW,
        "functionWords": FUNCTION_WORDS,
        "punctuation": [{"name": n, "chars": c} for n, c in PUNCTUATION],
        "llmLexicon": LLM_LEXICON,
        "connectors": CONNECTORS,
        "features": FEATURE_NAMES,
        "mean": [float(v) for v in mean],
        "scale": [float(v) for v in scale],
        "coef": [float(v) for v in coef],
        "intercept": float(intercept),
    }
    if extra:
        doc.update(extra)
    return doc
