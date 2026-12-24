using System.Globalization;
using System.Reflection;
using System.Text.Json;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Serialization;
using IAdetector.Infrastructure.Signals;

namespace IAdetector.Infrastructure.Ensemble;

/// <summary>Forma del <c>HumanReferenceRanges.json</c> embebido (lo genera <c>scripts/calibration/make_reference_ranges.py</c>).</summary>
public sealed record HumanReferenceRangesFile(string Source, Dictionary<string, HumanRange> Ranges);

/// <summary>
/// Implementación de <see cref="IDetectionExplainer"/>: combina los coeficientes del ensemble
/// calibrado con los rangos humanos de referencia calculados sobre el corpus de calibración
/// (HC3; ver docs/CALIBRATION.md y <c>make_reference_ranges.py</c>). La guía por señal es
/// texto estático revisado a mano: describe cómo se mueve cada métrica, sin prometer que
/// seguirla garantice ningún resultado fuera de este detector.
/// </summary>
public sealed class DetectionExplainer : IDetectionExplainer
{
    private readonly EnsembleWeightsData _weights;
    private readonly IReadOnlyDictionary<string, HumanRange> _ranges;
    private readonly EnsembleWeightsData _spanishWeights;
    private readonly IReadOnlyDictionary<string, HumanRange> _spanishRanges;
    private readonly EnsembleWeightsData? _spanishInformalWeights;

    /// <summary>Guía de reescritura por señal cuando su puntuación supera el rango humano.</summary>
    private static readonly IReadOnlyDictionary<string, string> Guidance = new Dictionary<string, string>
    {
        ["burstiness"] = "Varía la longitud de las oraciones: alterna oraciones cortas con otras más largas "
            + "y con alguna subordinada; la uniformidad de longitud es justo lo que esta señal penaliza.",
        ["type-token-ratio"] = "Diversifica el vocabulario: sustituye las palabras y los conectores que más "
            + "se repiten por alternativas precisas, sin forzar sinónimos raros que no usaría una persona.",
        ["lexical-entropy"] = "El vocabulario está muy concentrado en unas pocas palabras: reparte el peso "
            + "introduciendo términos más variados y específicos del tema.",
        ["compression-ratio"] = "El texto es muy predecible en su estructura: varía cómo empiezan las "
            + "oraciones y los párrafos en vez de repetir la misma plantilla.",
        ["ngram-repetition"] = "Hay grupos de palabras repetidos literalmente: reformula esas expresiones "
            + "en lugar de reutilizarlas tal cual.",
        ["onnx-classifier"] = "El clasificador (un modelo entrenado, no una fórmula) ve el texto como propio "
            + "de una IA: ayudan el registro, el ritmo y sustituir las expresiones más genéricas por "
            + "formulaciones concretas y con voz propia.",
        ["perplexity"] = "El texto es muy predecible palabra a palabra: usa giros y combinaciones menos "
            + "habituales, sin introducir errores ni rarezas a propósito.",
        ["es-stylometry"] = "El estilo se parece al de un LLM en español: conectores de manual al inicio de "
            + "las oraciones («Además», «Asimismo», «En conclusión»), fórmulas como «es fundamental» o "
            + "«no solo… sino también» y adjetivos evaluativos genéricos. La señal combina muchas "
            + "frecuencias a la vez (palabras funcionales, puntuación, conectores), no una lista de "
            + "palabras prohibidas: ayuda escribir con voz propia y datos concretos del tema.",
    };

    private const string NoDataRecommendation =
        "Sin datos: esta señal no pudo medir el texto (demasiado corto para ella o modelo no descargado); no la uses para decidir.";

    private const string EnglishRangesResource = "IAdetector.Infrastructure.Ensemble.HumanReferenceRanges.json";
    private const string SpanishRangesResource = "IAdetector.Infrastructure.Ensemble.HumanReferenceRangesEs.json";

    /// <summary>
    /// Explicador instalado: los mismos recursos embebidos que usa el motor (perfil inglés, perfil
    /// español formal y, del enrutado por registro, el ensemble del perfil informal).
    /// </summary>
    public DetectionExplainer()
        : this(
            EnsembleWeightsResource.Load(), LoadRanges(EnglishRangesResource),
            EnsembleWeightsResource.LoadSpanish(), LoadRanges(SpanishRangesResource),
            EnsembleWeightsResource.LoadSpanishRegisterRouting().InformalProfile.Ensemble)
    {
    }

    /// <summary>Un solo perfil para ambos idiomas y sin perfil informal (tests).</summary>
    public DetectionExplainer(EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges)
        : this(weights, ranges, weights, ranges, spanishInformalWeights: null)
    {
    }

    /// <summary>Perfiles por idioma sin perfil informal: la mezcla del enrutado no se desglosa.</summary>
    public DetectionExplainer(
        EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges,
        EnsembleWeightsData spanishWeights, IReadOnlyDictionary<string, HumanRange> spanishRanges)
        : this(weights, ranges, spanishWeights, spanishRanges, spanishInformalWeights: null)
    {
    }

    /// <param name="spanishWeights">Perfil español formal (el de producción).</param>
    /// <param name="spanishInformalWeights">
    /// Ensemble del perfil informal del enrutado por registro, o null para no desglosar la mezcla.
    /// </param>
    public DetectionExplainer(
        EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges,
        EnsembleWeightsData spanishWeights, IReadOnlyDictionary<string, HumanRange> spanishRanges,
        EnsembleWeightsData? spanishInformalWeights)
    {
        _weights = weights;
        _ranges = ranges;
        _spanishWeights = spanishWeights;
        _spanishRanges = spanishRanges;
        _spanishInformalWeights = spanishInformalWeights;
    }

    /// <summary>
    /// Por debajo de este número de palabras, un texto en español recibe el aviso específico
    /// de texto corto (medición de la fase humanizado/cortos, docs/SPANISH.md).
    /// </summary>
    public const int ShortSpanishTextWords = 200;

    public DetectionExplanation Explain(DetectionResult result, int? wordCount = null)
    {
        ArgumentNullException.ThrowIfNull(result);

        // Las contribuciones y los rangos deben ser los del perfil que produjo el
        // veredicto: el español desde la Fase 3.2, el de inglés en el resto.
        var weights = result.DetectedLanguage == TextLanguage.Spanish ? _spanishWeights : _weights;
        var ranges = result.DetectedLanguage == TextLanguage.Spanish ? _spanishRanges : _ranges;
        var diagnostics = result.Signals.Select(s => Diagnose(s, weights, ranges)).ToList();

        // Español con enrutado por registro (v1.3.0): la probabilidad es una mezcla de dos perfiles.
        // Se desglosa con los valores que el motor dejó en el resultado; el perfil formal es el
        // español de producción.
        var routing = result.RegisterRouting is { } mix && _spanishInformalWeights is not null
            ? ExplainRouting(result.Signals, mix, _spanishWeights, _spanishInformalWeights)
            : null;
        if (routing is { } explained)
        {
            diagnostics = diagnostics
                .Select(d => d with { MixedLogitContribution = MixedContribution(d.Name, explained) })
                .ToList();
        }

        var actions = diagnostics
            .Where(d => d.HasData && d.Status == SignalStatus.AboveHumanRange)
            .OrderByDescending(d => d.MixedLogitContribution ?? d.LogitContribution ?? double.NegativeInfinity)
            .Take(5)
            .Select(d => $"{d.Name}: {d.Recommendation}")
            .ToList();

        return new DetectionExplanation(
            result.Verdict,
            result.AiProbability,
            result.Confidence,
            result.Signals.Count(s => s.HasData),
            result.Signals.Count,
            diagnostics,
            actions,
            result.DetectedLanguage,
            BuildWarnings(result.DetectedLanguage, wordCount, routing is not null),
            routing);
    }

    /// <summary>
    /// Desglosa la mezcla del enrutado por registro. Cada logit se suma en el mismo orden que el
    /// motor (<see cref="CalibratedEnsembleScorer"/> para el formal, <see cref="RegisterRoutedEnsembleScorer"/>
    /// para el informal: las señales base y la estilometría informal al final), así que
    /// sigmoid(Logit) reproduce la P de cada perfil; las probabilidades que se muestran son las que
    /// el motor dejó en el resultado y la final se calcula con la misma expresión que en el motor.
    /// </summary>
    private static RegisterRoutingExplanation ExplainRouting(
        IReadOnlyList<SignalScore> signals, RegisterRouting mix,
        EnsembleWeightsData formalWeights, EnsembleWeightsData informalWeights)
    {
        var s = mix.InformalWeight;

        var formalSignals = new List<ProfileSignalContribution>();
        var formalLogit = formalWeights.Intercept;
        foreach (var signal in signals)
        {
            if (formalWeights.Weights.TryGetValue(signal.Name, out var w))
            {
                var c = w * signal.NormalizedScore;
                formalLogit += c;
                formalSignals.Add(new ProfileSignalContribution(signal.Name, signal.NormalizedScore, w, c));
            }
        }

        var informalSignals = new List<ProfileSignalContribution>();
        var informalLogit = informalWeights.Intercept;
        foreach (var signal in signals)
        {
            if (signal.Name != SpanishStylometryAnalyzer.SignalName
                && informalWeights.Weights.TryGetValue(signal.Name, out var w))
            {
                var c = w * signal.NormalizedScore;
                informalLogit += c;
                informalSignals.Add(new ProfileSignalContribution(signal.Name, signal.NormalizedScore, w, c));
            }
        }

        if (mix.InformalStylometry is { } style
            && informalWeights.Weights.TryGetValue(SpanishStylometryAnalyzer.SignalName, out var styleWeight))
        {
            var c = styleWeight * style;
            informalLogit += c;
            informalSignals.Add(new ProfileSignalContribution(SpanishStylometryAnalyzer.SignalName, style, styleWeight, c));
        }

        var formalShare = (1 - s) * mix.FormalProbability;
        var informalShare = s * mix.InformalProbability;
        var p = formalShare + informalShare;

        var formal = new RegisterProfileExplanation(
            "formal", 1 - s, formalWeights.Intercept, formalLogit, mix.FormalProbability, formalShare, formalSignals);
        var informal = new RegisterProfileExplanation(
            "informal", s, informalWeights.Intercept, informalLogit, mix.InformalProbability, informalShare, informalSignals);

        var summary =
            $"Probabilidad = (1 − s)·P_formal + s·P_informal = {Num(1 - s)} × {Num(mix.FormalProbability)} + "
            + $"{Num(s)} × {Num(mix.InformalProbability)} = {Num(formalShare)} + {Num(informalShare)} = {Num(p)}. "
            + $"El enrutador de registro da un peso s = {Num(s)} al perfil informal "
            + (s >= 0.5 ? "(domina el perfil informal: el texto se lee como coloquial)" : "(domina el perfil formal)")
            + ". En cada perfil, logit = intercepto + Σ contribuciones de sus señales y P = sigmoide(logit); "
            + "en el informal, es-stylometry usa su propia estilometría sobre los mismos rasgos.";

        return new RegisterRoutingExplanation(s, formal, informal, p, summary);
    }

    /// <summary>(1 − s)·contribución formal + s·contribución informal; una señal sin coeficiente en un perfil aporta 0 a ese perfil.</summary>
    private static double? MixedContribution(string name, RegisterRoutingExplanation routing)
    {
        var formal = routing.Formal.Signals.FirstOrDefault(c => c.Name == name);
        var informal = routing.Informal.Signals.FirstOrDefault(c => c.Name == name);
        if (formal is null && informal is null)
        {
            return null;
        }

        return (routing.Formal.Weight * (formal?.LogitContribution ?? 0.0))
            + (routing.Informal.Weight * (informal?.LogitContribution ?? 0.0));
    }

    /// <summary>Número con tres decimales y coma decimal, como el resto de textos en español (sin depender de la cultura instalada).</summary>
    private static string Num(double value) =>
        value.ToString("0.000", CultureInfo.InvariantCulture).Replace('.', ',');

    /// <summary>
    /// Avisos de fiabilidad por idioma. El español tiene su propio perfil calibrado y, desde
    /// v1.3.0, enrutado por registro (docs/SPANISH.md); el aviso declara el nivel medido fuera
    /// del corpus y sus límites conocidos: textos cortos, reescritura deliberada y sesgo de
    /// generador en el registro informal.
    /// </summary>
    private static IReadOnlyList<string> BuildWarnings(TextLanguage language, int? wordCount, bool routingExplained)
    {
        var warnings = LanguageWarnings(language, routingExplained).ToList();
        if (language == TextLanguage.Spanish && wordCount is > 0 and < ShortSpanishTextWords)
        {
            warnings.Add(ShortSpanishTextWarning(wordCount.Value));
        }

        return warnings;
    }

    /// <summary>
    /// Aviso de texto corto en español, con las cifras medidas en textos cortos por
    /// naturaleza (no recortes): resúmenes humanos de tesis y artículos anteriores a 2022.
    /// </summary>
    private static string ShortSpanishTextWarning(int words) =>
        $"Texto corto ({words} palabras): por debajo de {ShortSpanishTextWords} palabras el "
        + "veredicto en español es mucho menos fiable. " + ShortSpanishEvidence;

    /// <summary>
    /// Cifras del motor v1.3.0 (enrutado por registro, fase noticias 2026-12-21) en el test
    /// reservado de la fase humanizado/cortos, medido una vez al final: 43/189 resúmenes humanos
    /// (22,8 %; v1.2.0 daba 41/189); noticias cortas dev 2/94, igual que v1.2.0. La fase no midió
    /// el desglose por fuente con v1.3.0 (con v1.2.0: tesis UCSM 13/97, SciELO 28/92), así que el
    /// aviso no lo cita.
    /// </summary>
    private const string ShortSpanishEvidence =
        "Medido con textos cortos por naturaleza anteriores a 2022: marcó como IA el 23 % de los "
        + "resúmenes académicos humanos (de tesis de pregrado y de artículos) y el 2 % de las "
        + "noticias cortas. En un texto así, un resultado «IA» no basta como evidencia.";

    /// <summary>Cómo se explica la mezcla del enrutado, según si el resultado trae su desglose.</summary>
    private static string SpanishMixSentence(bool routingExplained) => routingExplained
        ? "la probabilidad mezcla un perfil formal y uno informal según lo coloquial que sea el texto; "
            + "registerRouting muestra el peso de cada perfil y sus contribuciones por señal, que "
            + "reconcilian con la probabilidad (coefficient y logitContribution de cada señal son los del "
            + "perfil formal; las acciones se ordenan por mixedLogitContribution, la contribución "
            + "ponderada por los pesos del enrutador)."
        : "la probabilidad mezcla un perfil formal y uno informal según lo coloquial que sea el texto, "
            + "pero este resultado no trae el desglose de la mezcla (p. ej., ninguna señal midió): las "
            + "contribuciones por señal que se muestran son las del perfil formal y pueden no explicar "
            + "la probabilidad.";

    private static IReadOnlyList<string> LanguageWarnings(TextLanguage language, bool routingExplained) => language switch
    {
        TextLanguage.Spanish =>
        [
            "Texto en español: se aplicó el perfil calibrado en español con señal estilométrica y "
            + "enrutado por registro (v1.3.0, docs/SPANISH.md): "
            + SpanishMixSentence(routingExplained)
            + " En held-out de prosa humana moderna "
            + "(artículos académicos peruanos, tesis de pregrado, noticias) marcó como IA el 2,0 % "
            + "de los textos humanos y detectó el 91,3 % de los textos de IA; ante un generador "
            + "no visto en el entrenamiento, entre el 77 % y el 93 %. En comentarios informales "
            + "detectó el 88,8 % de la IA con un 4,7 % de falsos positivos, pero con solo dos "
            + "generadores medidos y menos ante uno no visto (62 % para Claude). Los modelos ONNX "
            + "son de inglés y aquí pesan 0. Con menos de ~150 palabras el resultado es menos "
            + "fiable (más falsos positivos en prosa académica corta), y un texto de IA reescrito "
            + "a propósito para parecer humano puede no detectarse (se detectó el 72 % en la "
            + "prueba): trata el resultado como una medida de este detector, no como una prueba.",
        ],
        TextLanguage.Unknown =>
        [
            "No se pudo identificar el idioma del texto; la calibración del ensemble es de "
            + "inglés, así que si el texto no está en inglés el resultado es menos fiable.",
        ],
        _ => [],
    };

    private static SignalDiagnostic Diagnose(
        SignalScore signal, EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges)
    {
        var hasCoefficient = weights.Weights.TryGetValue(signal.Name, out var coefficient);
        double? contribution = hasCoefficient ? coefficient * signal.NormalizedScore : null;
        var hasRange = ranges.TryGetValue(signal.Name, out var range);

        if (!signal.HasData)
        {
            return new SignalDiagnostic(signal.Name, false, signal.RawValue, signal.NormalizedScore,
                hasCoefficient ? coefficient : null, contribution,
                hasRange ? range : null, SignalStatus.NoData, NoDataRecommendation);
        }

        if (!hasRange)
        {
            return new SignalDiagnostic(signal.Name, true, signal.RawValue, signal.NormalizedScore,
                hasCoefficient ? coefficient : null, contribution, null, SignalStatus.NoReference, string.Empty);
        }

        var (status, recommendation) = signal.NormalizedScore switch
        {
            var s when s > range!.P90 => (SignalStatus.AboveHumanRange,
                Guidance.TryGetValue(signal.Name, out var g) ? g : string.Empty),
            var s when s < range!.P10 => (SignalStatus.BelowHumanRange, string.Empty),
            _ => (SignalStatus.InHumanRange, string.Empty),
        };

        return new SignalDiagnostic(signal.Name, true, signal.RawValue, signal.NormalizedScore,
            hasCoefficient ? coefficient : null, contribution, range, status, recommendation);
    }

    private static IReadOnlyDictionary<string, HumanRange> LoadRanges(string resourceName)
    {
        using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(resourceName)
            ?? throw new InvalidOperationException($"Recurso embebido no encontrado: {resourceName}");
        var file = JsonSerializer.Deserialize(stream, IAdetectorJsonContext.Default.HumanReferenceRangesFile)
            ?? throw new InvalidOperationException("HumanReferenceRanges.json embebido vacío o inválido.");
        return file.Ranges;
    }
}
