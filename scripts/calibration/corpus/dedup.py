"""Índice de solape texto↔conjuntos previos: id de origen, hash normalizado, título normalizado y shingles.

Criterios (fijados antes de construir el corpus, 2026-12-19):
  * id:        el pid SciELO / uuid DSpace ya aparece en un conjunto previo.
  * hash:      sha256 del texto normalizado (minúsculas, sin tildes, solo [a-z0-9], espacios simples).
  * título:    título normalizado igual (solo títulos de ≥4 palabras).
  * similitud: shingles de 5 palabras normalizadas; Jaccard ≥ JACCARD_THR o
               contención |A∩B|/min(|A|,|B|) ≥ CONTAIN_THR (atrapa un texto metido dentro de otro).
"""
from collections import defaultdict

from common import norm_hash, norm_title, shingles

JACCARD_THR = 0.5
CONTAIN_THR = 0.6
MIN_SHARED = 3  # shingles compartidos mínimos para considerar candidato


class OverlapIndex:
    def __init__(self):
        self.hashes = {}
        self.titles = {}
        self.ids = {}
        self.sh = []
        self.who = []
        self.inv = defaultdict(list)

    def add(self, label, text, title=None, src_ids=()):
        if text and text.strip():
            self.hashes.setdefault(norm_hash(text), label)
            s = shingles(text)
            k = len(self.sh)
            self.sh.append(s)
            self.who.append(label)
            for x in s:
                self.inv[x].append(k)
        t = norm_title(title or "")
        if t:
            self.titles.setdefault(t, label)
        for i in src_ids:
            self.ids.setdefault(i, label)

    def best_similarity(self, text):
        """(jaccard_max, contención_max, etiqueta del más parecido)."""
        s = shingles(text)
        if not s:
            return 0.0, 0.0, None
        counts = defaultdict(int)
        for x in s:
            for k in self.inv.get(x, ()):
                counts[k] += 1
        bj, bc, bw = 0.0, 0.0, None
        for k, c in counts.items():
            if c < MIN_SHARED and c < len(s):
                continue
            o = self.sh[k]
            j = c / (len(s) + len(o) - c)
            cont = c / min(len(s), len(o))
            if (j, cont) > (bj, bc):
                bj, bc, bw = j, cont, self.who[k]
        return bj, bc, bw

    def check(self, text, title=None, src_id=None):
        """Lista de motivos de solape (vacía si no hay) + métricas de similitud."""
        reasons = []
        if src_id and src_id in self.ids:
            reasons.append(("id", self.ids[src_id]))
        h = norm_hash(text)
        if h in self.hashes:
            reasons.append(("hash", self.hashes[h]))
        t = norm_title(title or "")
        if t and t in self.titles:
            reasons.append(("titulo", self.titles[t]))
        j, c, w = self.best_similarity(text)
        if j >= JACCARD_THR or c >= CONTAIN_THR:
            reasons.append(("similitud", f"{w} (J={j:.2f}, C={c:.2f})"))
        return reasons, j, c, w
