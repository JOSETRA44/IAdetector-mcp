using System.Reflection;
using System.Text.Json;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Serialization;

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

    public DetectionExplainer()
        : this(
            EnsembleWeightsResource.Load(), LoadRanges(EnglishRangesResource),
            EnsembleWeightsResource.LoadSpanish(), LoadRanges(SpanishRangesResource))
    {
    }

    /// <summary>Un solo perfil para ambos idiomas (tests).</summary>
    public DetectionExplainer(EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges)
        : this(weights, ranges, weights, ranges)
    {
    }

    public DetectionExplainer(
        EnsembleWeightsData weights, IReadOnlyDictionary<string, HumanRange> ranges,
        EnsembleWeightsData spanishWeights, IReadOnlyDictionary<string, HumanRange> spanishRanges)
    {
        _weights = weights;
        _ranges = ranges;
        _spanishWeights = spanishWeights;
        _spanishRanges = spanishRanges;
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

        var actions = diagnostics
            .Where(d => d.HasData && d.Status == SignalStatus.AboveHumanRange)
            .OrderByDescending(d => d.LogitContribution ?? double.NegativeInfinity)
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
            BuildWarnings(result.DetectedLanguage, wordCount));
    }

    /// <summary>
    /// Avisos de fiabilidad por idioma. El español tiene su propio perfil calibrado y, desde
    /// v1.3.0, enrutado por registro (docs/SPANISH.md); el aviso declara el nivel medido fuera
    /// del corpus y sus límites conocidos: textos cortos, reescritura deliberada y sesgo de
    /// generador en el registro informal.
    /// </summary>
    private static IReadOnlyList<string> BuildWarnings(TextLanguage language, int? wordCount)
    {
        var warnings = LanguageWarnings(language).ToList();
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

    private static IReadOnlyList<string> LanguageWarnings(TextLanguage language) => language switch
    {
        TextLanguage.Spanish =>
        [
            "Texto en español: se aplicó el perfil calibrado en español con señal estilométrica y "
            + "enrutado por registro (v1.3.0, docs/SPANISH.md): la probabilidad mezcla un perfil "
            + "formal y uno informal según lo coloquial que sea el texto, y las contribuciones por "
            + "señal que se muestran son las del perfil formal. En held-out de prosa humana moderna "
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
