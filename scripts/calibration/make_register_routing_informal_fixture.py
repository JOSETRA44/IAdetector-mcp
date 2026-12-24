#!/usr/bin/env python3
"""Fixture de paridad del enrutado por registro en registro INFORMAL (adopción v1.3.0).

El fixture de es_noticias_candidato.py reutiliza los textos de es-stylometry-parity.json, que son
todos formales: el enrutador les da s ≤ 0,07, así que la mezcla p = (1 − s)·P_F + s·P_I apenas se
ejercita. Este script añade textos de registro coloquial (comentarios de discusión, mensajes),
ESCRITOS A MANO PARA EL TEST (no son muestras de ningún corpus), y calcula con la misma réplica
Python del candidato (clase Candidate de es_noticias_candidato.py, producción V6 de es_v6.py) los
valores que el motor C# debe reproducir con tolerancia 1e-9.

Uso: python -I make_register_routing_informal_fixture.py
Escribe tests/Fixtures/es-register-routing-informal-parity.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es_features import SIGNALS, analyze, detect_language  # noqa: E402
from es_noticias_candidato import OUT as PROFILE, Candidate  # noqa: E402
from es_stylometry import features, has_data  # noqa: E402
from es_v6 import V6  # noqa: E402

ROOT = HERE.parent.parent
FIX_OUT = ROOT / "tests" / "Fixtures" / "es-register-routing-informal-parity.json"

# Escritos para el test. Varían el grado de coloquialidad y la longitud (uno por debajo del mínimo
# de 40 palabras de la estilometría) para que el enrutador dé valores de s repartidos.
TEXTS = [
    "jajaja no, eso no lo dijo así, lo leí en la página de discusión de hace dos años y era otra "
    "cosa. A ver, yo no tengo ni idea de quién puso la cita, pero si nadie trae la fuente la quito "
    "y ya, que luego se queda ahí para siempre. ¿Alguien tiene el libro? Yo lo tenía pero se lo "
    "presté a mi primo y nunca me lo devolvió, típico.",
    "Oye, una cosa, ¿por qué revertiste lo del estadio? Puse lo de la capacidad porque lo vi en la "
    "web del club, no me lo inventé. Vale que el enlace estaba roto, perdona, lo arreglo ahora. Pero "
    "borrar todo el párrafo me parece pasarse un poco, la verdad. Si quieres lo hablamos aquí y "
    "vemos qué dejamos.",
    "Pues yo creo que el artículo está bastante mal. Hay frases que no se entienden, otras repetidas, "
    "y la sección de historia salta del siglo XV al XIX sin decir nada en medio. No sé si alguien se "
    "anima, yo puedo mirar lo de las fechas el finde, pero lo de la redacción no me veo.",
    "¡Hola! Gracias por tu comentario. Entiendo perfectamente tu punto de vista y me parece muy "
    "valioso. Sin embargo, considero que es fundamental revisar las fuentes con atención. Además, "
    "sería interesante añadir más contexto histórico para que los lectores comprendan mejor el tema. "
    "En resumen, creo que entre todos podemos mejorar mucho el artículo. ¡Un saludo!",
    "ya lo cambié, mira el historial si no me crees. era una errata nada más, ponía 1897 y es 1879, "
    "está en la fuente que ya estaba citada. no hace falta montar un drama por esto eh",
    "me da igual, ponlo como quieras",
]


def main():
    cand = Candidate(json.load(open(PROFILE, encoding="utf-8")))
    v6 = V6()
    cases = []
    for t in TEXTS:
        feats = analyze(t)
        vec = features(t)
        base = [feats[s][0] for s in SIGNALS]
        spanish = detect_language(t) == "es"
        s = cand.route(vec)
        pis = cand.pi_style(t, vec)
        pf = v6.prob(t)
        pi = cand.pi(base, pis)
        style, style_has = v6.style_prob(t, feats["_words"])
        # anyData: alguna señal midió. Si ninguna mide, el motor (como producción) no da veredicto
        # (Mixed, 0,5) y no mezcla; la réplica sí calcularía una mezcla. El test lo distingue.
        any_data = style_has or any(feats[n][1] for n in SIGNALS)
        cases.append({"text": t, "spanish": spanish, "hasData": bool(spanish and has_data(t)),
                      "anyData": bool(any_data), "baseSignals": dict(zip(SIGNALS, base)),
                      "productionStylometry": style,
                      "productionProbability": pf, "routerInformal": s, "informalStylometry": pis,
                      "informalProbability": pi, "probability": (1 - s) * pf + s * pi})
        print(f"s={s:.4f} P_F={pf:.4f} P_I={pi:.4f} p={(1 - s) * pf + s * pi:.4f} | {t[:60]}")
    json.dump({"profile": str(PROFILE.relative_to(ROOT)),
               "note": "Textos escritos para el test (no son de ningún corpus). Valores: réplica Python.",
               "cases": cases},
              open(FIX_OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(cases)} casos escritos en {FIX_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
