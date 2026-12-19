"""Utilidades del corpus humano INFORMAL (discusiones de es.wikipedia pre-2022-11).

Parseo de comentarios firmados en wikitexto, anonimización y conjuntos previos
ampliados (todos los usados en las fases anteriores, incluido el corpus de resúmenes
y los resúmenes IA de la fase pesos). Biblioteca estándar únicamente.
"""
import datetime as dt
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "corpus"))
from common import fakedes_texts, iter_prior_texts, prior_ids  # noqa: E402,F401

MONTHS = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8, "sep": 9, "oct": 10,
          "nov": 11, "dic": 12}
TS_RE = re.compile(r"(\d{1,2}):(\d{2}),? (\d{1,2}) (ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)[a-z]*\.? "
                   r"(?:de )?(\d{4}) \((?:UTC|CET|CEST)\)", re.I)
HEADING_RE = re.compile(r"^\s*=+[^=\n].*?=+\s*$", re.M)
USER_NS = r"(?:Usuari[oa](?:[ _]discusi[óo]n)?|User(?:[ _]talk)?|Especial:Contribuciones|Special:Contributions|" \
          r"Especial:Contributions|Discusi[óo]n[ _]usuari[oa])"
USER_LINK_RE = re.compile(r"\[\[\s*:?\s*" + USER_NS + r"\s*[:/]\s*([^|\]#/]+)[^\]]*\]\]", re.I)
SIG_START_RE = re.compile(r"(?:-{2,}|—|–)?\s*(?:<[^>]+>\s*|'{2,5}\s*)*\[\[\s*:?\s*" + USER_NS + r"\s*[:/]", re.I)
MENTION_TPL_RE = re.compile(r"\{\{\s*(?:u|ping|re|respuesta|mención|mencion|usuario|user|reply to|replyto|@)\s*\|",
                            re.I)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d \-().]{7,}\d)")
AT_RE = re.compile(r"(?<![\w.])@\w{3,}")
CONVERSATIONAL_RE = re.compile(
    r"\b(yo|me|mi|mis|creo|opino|pienso|considero|estoy|he|hemos|nosotros|usted|ustedes|tú|tu|te|vos|"
    r"os|vosotros|sé|propongo|sugiero|gracias|saludos|hola|perdón|disculpen?|ok|vale|pues|bueno)\b|\?", re.I)
BOT_TEXT_RE = re.compile(r"acabo de modificar|InternetArchiveBot|enlaces? externos? (?:modificad|archivad)|"
                         r"Esta (?:página|discusión) (?:fue|ha sido) archivada|Aviso automático|"
                         r"mensaje (?:automático|generado)|CommonsDelinker", re.I)
CUTOFF = dt.datetime(2022, 11, 1)
# menciones sin enlace a usuarios (prudencia; se descarta el comentario):
#  - vocativo/atribución + nombre propio: «Hola Lin,», «contigo, Lin,», «de acuerdo con Pepe.»
#  - comentario que empieza dirigiéndose a alguien: «Lin, creo que…» (salvo palabras de discurso)
#  - tokens con mayúscula interior con aspecto de alias («IsRael», «JuanPerez»)
_NAME = r"[A-ZÁÉÍÓÚÑ][\wáéíóúñ\-]{1,25}"
VOCATIVE_RE = re.compile(r"\b(?:hola|gracias|saludos|contigo|estimad[oa]|querid[oa]|buenas|acuerdo con|"
                         r"dice|dijo|propone|comenta|coment[óo]|seg[úu]n)\s*,?\s+" + _NAME + r"\s*[,.:;!?)]", re.I)
DISCOURSE = {"bueno", "pues", "hola", "sí", "si", "no", "vale", "ok", "gracias", "perfecto", "bien", "claro", "exacto",
             "efectivamente", "correcto", "saludos", "buenas", "perdón", "disculpa", "disculpen", "obviamente",
             "entonces", "además", "primero", "ahora", "hombre", "vamos", "mira", "oye", "ojo", "hecho", "listo",
             "totalmente", "evidentemente", "igualmente", "ya", "así", "aquí", "ah", "eh", "bien", "veamos", "insisto",
             "lamentablemente", "sinceramente", "personalmente", "francamente", "realmente", "finalmente", "también",
             "tampoco", "luego", "después", "antes", "hoy", "ayer", "actualmente", "básicamente", "en", "por", "sin",
             "sobre", "pero", "aunque", "y", "o", "que", "como", "cuando", "donde", "porque", "dicho", "comentario",
             "pregunta", "respuesta", "nota", "propuesta", "fuentes", "referencias", "resumen", "conclusión"}
LEADING_NAME_RE = re.compile(r"^(" + _NAME + r"),\s")
CAMEL_RE = re.compile(r"\b[A-ZÁÉÍÓÚÑ]?[a-záéíóúñ]+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+")
# comentario sin firmar anotado con plantilla: «{{Nofirmado|usuario o IP|fecha}}» (la marca de tiempo
# queda dentro de la plantilla, así que el trozo termina con la plantilla abierta)
UNSIGNED_RE = re.compile(r"\{\{\s*(?:no ?firmado|sin ?firma|unsigned|firma)\s*\|[^{}]*$", re.I)
UNSIGNED_USER_RE = re.compile(r"\{\{\s*(?:no ?firmado|sin ?firma|unsigned|firma)\s*\|\s*([^|{}]+)", re.I)


def ts_date(m):
    try:
        return dt.datetime(int(m.group(5)), MONTHS[m.group(4).lower()[:3]], int(m.group(3)), int(m.group(1)),
                           int(m.group(2)))
    except ValueError:
        return None


def depth(line):
    m = re.match(r"^[:*#]+", line)
    return len(m.group(0)) if m else 0


def split_comments(wikitext):
    """Comentarios firmados: lista de (índice, sección, cuerpo_wikitexto, firma_wikitexto, fecha).

    Corta por encabezados y por marcas de tiempo de firma. De cada trozo se queda con las
    líneas finales del mismo nivel de sangría que la línea firmada (otro nivel = otro autor)."""
    out = []
    idx = 0
    sections = HEADING_RE.split(wikitext)
    for si, sec in enumerate(sections):
        pos = 0
        for m in TS_RE.finditer(sec):
            chunk = sec[pos:m.start()]
            pos = m.end()
            date = ts_date(m)
            lines = chunk.split("\n")
            while lines and not lines[-1].strip():
                lines.pop()
            if not lines:
                continue
            d0 = depth(lines[-1])
            keep = []
            for ln in reversed(lines):
                if ln.strip() and depth(ln) != d0:
                    break
                keep.append(ln)
            block = "\n".join(reversed(keep))
            # firma: el PRIMER enlace de usuario de los 400 caracteres finales tras el cual ya no
            # queda texto propio (solo enlaces, etiquetas, plantillas y ≤ 30 letras sueltas)
            tail_start = max(0, len(block) - 400)
            sm = None
            for x in SIG_START_RE.finditer(block, tail_start):
                rest = re.sub(r"\[\[[^\]]*\]\]|<[^>]*>|\{\{[^}]*\}\}", "", block[x.start():])
                if sum(c.isalpha() for c in rest) <= 30:
                    sm = x
                    break
            um = UNSIGNED_RE.search(block)
            if um:  # la plantilla puede envolver una firma con enlaces: se corta en lo primero
                cut = um.start() if sm is None else min(um.start(), sm.start())
                out.append((idx, si, block[:cut], block[cut:], date))
            elif sm is None:
                out.append((idx, si, None, None, date))
            else:
                out.append((idx, si, block[:sm.start()], block[sm.start():], date))
            idx += 1
    return out


def users_in(text):
    us = USER_LINK_RE.findall(text or "") + UNSIGNED_USER_RE.findall(text or "")
    return {u.strip().replace("_", " ") for u in us if u.strip()}


def strip_templates(t):
    prev = None
    while prev != t:
        prev = t
        t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    return t


FILE_LINK_RE = re.compile(r"\[\[\s*:?\s*(?:Archivo|File|Imagen|Image|Categor[íi]a|Category|Media)\s*:", re.I)


def remove_file_links(t):
    while True:
        m = FILE_LINK_RE.search(t)
        if not m:
            return t
        i, lvl = m.start(), 0
        j = i
        while j < len(t) - 1:
            if t[j:j + 2] == "[[":
                lvl += 1
                j += 2
                continue
            if t[j:j + 2] == "]]":
                lvl -= 1
                j += 2
                if lvl == 0:
                    break
                continue
            j += 1
        t = t[:i] + " " + t[j:]


def clean_wikitext(t):
    """Wikitexto → texto plano. Devuelve (texto, motivos_de_descarte)."""
    why = []
    if re.search(r"<\s*(blockquote|poem|pre|syntaxhighlight|source|math|gallery)\b", t, re.I) or "{|" in t:
        why.append("cita_tabla_codigo")
    if MENTION_TPL_RE.search(t) or USER_LINK_RE.search(t):
        why.append("mencion_usuario")
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", " ", t, flags=re.I)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<(s|del|strike)>.*?</\1>", " ", t, flags=re.I | re.S)
    t = strip_templates(t)
    t = remove_file_links(t)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[\[:?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]+)\]", r"\1", t)
    t = re.sub(r"\[(?:https?:)?//[^\s\]]+\]", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"'{2,5}", "", t)
    t = t.replace("&nbsp;", " ").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    t = re.sub(r"~{3,5}", " ", t)
    paras, cur = [], []
    for ln in t.split("\n"):
        ln = re.sub(r"^[:*#;]+\s*", "", ln).strip()
        if not ln:
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        cur.append(ln)
    if cur:
        paras.append(" ".join(cur))
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    paras = [p for p in paras if p]
    text = "\n".join(paras)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[\s\-—–|]+$", "", text).strip()
    if IP_RE.search(text):
        why.append("ip")
    if EMAIL_RE.search(text):
        why.append("email")
    if re.search(r"\d{7,}|\d{3}[ -]\d{3}[ -]\d{3}", text):
        why.append("telefono")  # o cualquier número largo: se descarta por prudencia
    if re.search(r"Usuari[oa]\s*:|User\s*:|Especial:Contribuciones|Discusi[óo]n usuari", text, re.I):
        why.append("mencion_usuario")  # «Usuario:X» en texto plano, sin enlace
    lm = LEADING_NAME_RE.match(text)
    if VOCATIVE_RE.search(text) or (lm and lm.group(1).lower() not in DISCOURSE) or CAMEL_RE.search(text):
        why.append("vocativo_o_alias")
    if re.search(r"\[\[|\]\]|\{\{|\}\}|\(UTC\)|~~~", text):
        why.append("marcado_residual")  # wikitexto roto: puede esconder firmas o plantillas con alias
    if AT_RE.search(text):
        why.append("arroba")
    return text, why


def prior_files_all(workdir, repo_calib):
    """Todos los conjuntos ya usados en las fases anteriores (rutas que existan)."""
    W, R = Path(workdir), Path(repo_calib)
    files = sorted((W / "heldout").glob("*.jsonl")) + sorted((W / "fase-hc" / "heldout").glob("*.jsonl"))
    files += sorted((W / "fase-hc" / "heldout" / "scielo_parts").glob("*.jsonl"))
    files += sorted((R / "data" / "es").glob("*.jsonl")) + sorted((R / "data").glob("*.jsonl"))
    files += [W / "corpus-resumenes" / "build" / "corpus.jsonl", W / "fase-pesos" / "ai_resumenes.jsonl",
              W / "motor_in" / "human_fakedes.jsonl"]
    files += sorted((W / "corpus-resumenes" / "raw").glob("*.jsonl"))
    return [f for f in files if f.exists()]
