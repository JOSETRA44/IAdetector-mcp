# Prototipos (no adoptados)

Código que mide si un cambio de motor es viable antes de tocar `src/`. Nada de esta carpeta se
empaqueta, se registra en el contenedor de dependencias ni cambia lo que publica el paquete.

## IAdetector.RegisterRouting (fase noticias, 2026-12-21)

`RegisterRoutedEnsembleScorer` es un `IEnsembleScorer` que, **solo para texto en español**, hace lo
siguiente:

1. Calcula s = P(informal | texto) con un enrutador multinomial {formal-otro, noticias, informal}.
   Usa los mismos rasgos de `SpanishStylometryAnalyzer.ComputeFeatures`.
2. Puntúa el texto con producción (el perfil instalado, sin tocarlo) y con un perfil informal: otra
   estilometría y otro ensemble, entrenados con humanizado e informal.
3. Devuelve la mezcla `p = (1 − s)·P_producción + s·P_informal`.

Fuera del español devuelve producción tal cual.

- **Parámetros:** `scripts/calibration/candidato_noticias/candidato_noticias.json`. Lo escribe
  `scripts/calibration/es_noticias_candidato.py` a partir del experimento
  `es_noticias_experiment.py`, cuya regla prefijada está en `es_noticias_regla.md`.
- **Test de paridad:** `IAdetector.RegisterRouting.Tests` comprueba que C# reproduce la réplica
  Python con tolerancia 1e-9. Compara la s del enrutador, la estilometría informal, la probabilidad
  de producción y la final. Usa los textos de `tests/Fixtures/es-stylometry-parity.json`,
  referenciados por índice, así que no añade texto nuevo al repo.

Estado: candidato del experimento (cumple los 14 criterios de la regla, varios por un solo texto),
**no adoptado**. Antes de llevarlo a `src/` faltan tres cosas:

- la decisión de Rosy;
- un tercer generador de IA informal que confirme el criterio 12 con margen;
- integrar en el motor el cálculo de las señales base y medir la paridad de extremo a extremo.
  El test actual recibe las señales base calculadas por Python.
