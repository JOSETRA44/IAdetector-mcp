using System.Reflection;
using System.Text.Json;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Serialization;

namespace IAdetector.Infrastructure.Signals;

/// <summary>
/// Señal estilométrica para español (experimento 2026-12-18, ver docs/SPANISH.md): mide CÓMO
/// está escrito el texto — frecuencia de palabras funcionales, puntuación por palabra, tokens
/// numéricos, un léxico típico de LLM fijado a priori, oraciones que empiezan con conector y
/// diversidad léxica MATTR — y lo combina con una regresión logística entrenada offline
/// (<c>scripts/calibration/es_experiment.py</c>). El modelo completo (listas de palabras, medias,
/// escalas y coeficientes) viaja en <c>SpanishStylometry.json</c>, que es el contrato con la
/// réplica Python <c>scripts/calibration/es_stylometry.py</c>; un test de paridad lo vigila.
/// <para>
/// Solo mide texto que <see cref="LanguageDetector"/> identifica como español. En cualquier otro
/// idioma devuelve «sin datos» con peso 0, así que no altera ni la probabilidad (el perfil inglés
/// no tiene coeficiente para ella) ni la confianza de los textos en inglés.
/// </para>
/// </summary>
public sealed class SpanishStylometryAnalyzer : ISignalAnalyzer
{
    public const string SignalName = "es-stylometry";
    private const string ResourceName = "IAdetector.Infrastructure.Signals.SpanishStylometry.json";
    private const double Weight = 1.0;

    private static readonly Lazy<SpanishStylometryModel> DefaultModel = new(LoadEmbedded, isThreadSafe: true);

    private readonly SpanishStylometryModel _model;
    private readonly string[][] _functionWords;
    private readonly string[][] _lexicon;
    private readonly string[][] _connectors;
    private readonly Dictionary<string, string> _punctuation;

    public SpanishStylometryAnalyzer()
        : this(DefaultModel.Value)
    {
    }

    public SpanishStylometryAnalyzer(SpanishStylometryModel model)
    {
        _model = model;
        if (model.Features.Count != model.Mean.Count || model.Features.Count != model.Scale.Count
            || model.Features.Count != model.Coef.Count)
        {
            throw new InvalidOperationException("SpanishStylometry.json incoherente: features/mean/scale/coef de distinto tamaño.");
        }

        _functionWords = model.FunctionWords.Select(Split).ToArray();
        _lexicon = model.LlmLexicon.Select(Split).ToArray();
        _connectors = model.Connectors.Select(Split).ToArray();
        _punctuation = model.Punctuation.ToDictionary(p => p.Name, p => p.Chars, StringComparer.Ordinal);
    }

    public string Name => SignalName;

    /// <summary>Nombres de los rasgos de <see cref="ComputeFeatures"/>, en orden (el perfil de enrutado se valida contra ellos).</summary>
    public IReadOnlyList<string> FeatureNames => _model.Features;

    /// <summary>Recurso embebido en crudo (para la huella de versión de la caché).</summary>
    internal static Stream OpenResource() =>
        Assembly.GetExecutingAssembly().GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"No se encontró el recurso embebido '{ResourceName}'.");

    public Task<SignalScore> AnalyzeAsync(TextSample sample, CancellationToken cancellationToken = default)
    {
        if (LanguageDetector.Detect(sample) != TextLanguage.Spanish)
        {
            return Task.FromResult(new SignalScore(
                Name, 0.0, 0.5, 0.0,
                "Solo se mide en texto en español (el idioma detectado es otro o no se pudo identificar).",
                HasData: false));
        }

        if (sample.WordCount < _model.MinWords)
        {
            return Task.FromResult(new SignalScore(
                Name, 0.0, 0.5, Weight * ScoreNormalization.InsufficientDataWeightFactor,
                $"Muy pocas palabras ({sample.WordCount}) para la estilometría (mínimo {_model.MinWords}).",
                HasData: false));
        }

        var vector = ComputeFeatures(sample);
        var z = _model.Intercept;
        for (var i = 0; i < vector.Length; i++)
        {
            z += _model.Coef[i] * ((vector[i] - _model.Mean[i]) / _model.Scale[i]);
        }

        var probability = 1.0 / (1.0 + Math.Exp(-z));
        return Task.FromResult(new SignalScore(
            Name, z, probability, Weight,
            $"Estilo (palabras funcionales, puntuación, léxico y conectores) compatible con IA en un {probability:P0} "
            + $"según el modelo estilométrico en español ({sample.WordCount} palabras)."));
    }

    /// <summary>Vector de rasgos en el orden de <c>features</c> del JSON (expuesto para el test de paridad).</summary>
    public double[] ComputeFeatures(TextSample sample)
    {
        var lower = sample.Words.Select(w => w.ToLowerInvariant()).ToArray();
        double n = Math.Max(1, lower.Length);
        var vector = new double[_model.Features.Count];
        var fwIndex = 0;

        for (var i = 0; i < vector.Length; i++)
        {
            var name = _model.Features[i];
            if (name.StartsWith("fw:", StringComparison.Ordinal))
            {
                vector[i] = CountPhrase(lower, _functionWords[fwIndex++]) / n;
            }
            else if (_punctuation.TryGetValue(name, out var chars))
            {
                vector[i] = sample.Text.Count(c => chars.Contains(c)) / n;
            }
            else
            {
                vector[i] = name switch
                {
                    "num_tokens" => sample.Words.Count(w => w.Any(char.IsDigit)) / n,
                    "llm_lexicon" => _lexicon.Sum(p => CountPhrase(lower, p)) / n,
                    "connector_start" => ConnectorStartRate(sample.Sentences),
                    "mattr50" => Mattr(lower, _model.MattrWindow),
                    _ => throw new InvalidOperationException($"Rasgo desconocido en SpanishStylometry.json: {name}"),
                };
            }
        }

        return vector;
    }

    private double ConnectorStartRate(IReadOnlyList<string> sentences)
    {
        var starts = 0;
        foreach (var sentence in sentences)
        {
            var first = TextTokenizer.SplitWords(sentence).Take(3).Select(w => w.ToLowerInvariant()).ToArray();
            if (_connectors.Any(c => c.Length <= first.Length && c.SequenceEqual(first.Take(c.Length))))
            {
                starts++;
            }
        }

        return starts / (double)Math.Max(1, sentences.Count);
    }

    private static int CountPhrase(string[] words, string[] phrase)
    {
        var count = 0;
        for (var i = 0; i <= words.Length - phrase.Length; i++)
        {
            var match = true;
            for (var j = 0; j < phrase.Length; j++)
            {
                if (!string.Equals(words[i + j], phrase[j], StringComparison.Ordinal))
                {
                    match = false;
                    break;
                }
            }

            if (match)
            {
                count++;
            }
        }

        return count;
    }

    /// <summary>Moving-Average Type-Token Ratio (Covington y McFall, 2010): TTR medio en ventanas deslizantes.</summary>
    private static double Mattr(string[] words, int window)
    {
        if (words.Length < window)
        {
            return words.Distinct(StringComparer.Ordinal).Count() / (double)Math.Max(1, words.Length);
        }

        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        for (var i = 0; i < window; i++)
        {
            counts[words[i]] = counts.GetValueOrDefault(words[i]) + 1;
        }

        var total = counts.Count / (double)window;
        for (var i = window; i < words.Length; i++)
        {
            var outgoing = words[i - window];
            if (--counts[outgoing] == 0)
            {
                counts.Remove(outgoing);
            }

            counts[words[i]] = counts.GetValueOrDefault(words[i]) + 1;
            total += counts.Count / (double)window;
        }

        return total / (words.Length - window + 1);
    }

    private static string[] Split(string phrase) =>
        phrase.Split(' ', StringSplitOptions.RemoveEmptyEntries);

    private static SpanishStylometryModel LoadEmbedded()
    {
        using var stream = OpenResource();
        return JsonSerializer.Deserialize(stream, IAdetectorJsonContext.Default.SpanishStylometryModel)
            ?? throw new InvalidOperationException("SpanishStylometry.json embebido vacío o inválido.");
    }
}

/// <summary>Forma de <c>SpanishStylometry.json</c> (lo escribe <c>scripts/calibration/es_experiment.py</c>).</summary>
public sealed record SpanishStylometryModel(
    string Version,
    int MinWords,
    int MattrWindow,
    IReadOnlyList<string> FunctionWords,
    IReadOnlyList<SpanishStylometryPunctuation> Punctuation,
    IReadOnlyList<string> LlmLexicon,
    IReadOnlyList<string> Connectors,
    IReadOnlyList<string> Features,
    IReadOnlyList<double> Mean,
    IReadOnlyList<double> Scale,
    IReadOnlyList<double> Coef,
    double Intercept);

/// <summary>Un rasgo de puntuación: nombre y conjunto de caracteres que cuenta.</summary>
public sealed record SpanishStylometryPunctuation(string Name, string Chars);
