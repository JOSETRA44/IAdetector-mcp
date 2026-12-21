using System.Text.Json;
using System.Text.Json.Serialization;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Ensemble;
using IAdetector.Infrastructure.Signals;

namespace IAdetector.RegisterRouting;

/// <summary>
/// PROTOTIPO (fase noticias, 2026-12-21; no adoptado). Ensemble con enrutado de registro para
/// español: un enrutador multinomial {formal-otro, noticias, informal} sobre los mismos rasgos de
/// <see cref="SpanishStylometryAnalyzer"/> da s = P(informal | texto), y la probabilidad final es la
/// mezcla suave <c>p = (1 − s)·P_producción + s·P_informal</c>. P_producción es el perfil instalado
/// sin cambios; P_informal es un segundo perfil (estilometría + ensemble) entrenado con humanizado e
/// informal. Fuera del español devuelve producción tal cual.
/// Contrato: <c>scripts/calibration/candidato_noticias/candidato_noticias.json</c>, escrito por
/// <c>scripts/calibration/es_noticias_candidato.py</c>; el test de paridad lo vigila.
/// </summary>
public sealed class RegisterRoutedEnsembleScorer : IEnsembleScorer
{
    private readonly RegisterRoutingCandidate _candidate;
    private readonly IEnsembleScorer _production;
    private readonly SpanishStylometryAnalyzer _stylometry;
    private readonly int _informal;

    public RegisterRoutedEnsembleScorer(RegisterRoutingCandidate candidate)
        : this(candidate, new CalibratedEnsembleScorer(), new SpanishStylometryAnalyzer())
    {
    }

    public RegisterRoutedEnsembleScorer(RegisterRoutingCandidate candidate, IEnsembleScorer production,
        SpanishStylometryAnalyzer stylometry)
    {
        candidate.Validate();
        _candidate = candidate;
        _production = production;
        _stylometry = stylometry;
        _informal = candidate.Router.Classes.ToList().IndexOf("informal");
    }

    public static RegisterRoutingCandidate Load(string path)
    {
        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize(stream, RegisterRoutingJsonContext.Default.RegisterRoutingCandidate)
            ?? throw new InvalidOperationException($"{path} vacío o inválido.");
    }

    public DetectionResult Combine(TextSample sample, IReadOnlyList<SignalScore> scores, ChunkInfo? chunkInfo = null)
    {
        var production = _production.Combine(sample, scores, chunkInfo);
        if (LanguageDetector.Detect(sample) != TextLanguage.Spanish || scores.Count == 0 || scores.All(s => !s.HasData))
        {
            return production;
        }

        var features = _stylometry.ComputeFeatures(sample);
        var s = RouterInformal(features);
        var styleScore = scores.FirstOrDefault(x => x.Name == SpanishStylometryAnalyzer.SignalName);
        var informalStyle = styleScore is { HasData: true } ? InformalStylometry(features) : 0.5;
        var informal = InformalProbability(scores, informalStyle);
        var p = ((1 - s) * production.AiProbability) + (s * informal);
        return production with { AiProbability = p, Verdict = VerdictFor(p) };
    }

    /// <summary>s = softmax(intercept + coef·z)[informal], z = (x − media)/escala.</summary>
    public double RouterInformal(double[] features)
    {
        var r = _candidate.Router;
        var logits = new double[r.Classes.Count];
        for (var k = 0; k < logits.Length; k++)
        {
            var z = r.Intercept[k];
            for (var i = 0; i < features.Length; i++)
            {
                z += r.Coef[k][i] * ((features[i] - r.Mean[i]) / r.Scale[i]);
            }

            logits[k] = z;
        }

        var max = logits.Max();
        var sum = logits.Sum(l => Math.Exp(l - max));
        return Math.Exp(logits[_informal] - max) / sum;
    }

    public double InformalStylometry(double[] features)
    {
        var st = _candidate.InformalProfile.Stylometry;
        var z = st.Intercept;
        for (var i = 0; i < features.Length; i++)
        {
            z += st.Coef[i] * ((features[i] - st.Mean[i]) / st.Scale[i]);
        }

        return Sigmoid(z);
    }

    public double InformalProbability(IReadOnlyList<SignalScore> scores, double informalStylometry)
    {
        var en = _candidate.InformalProfile.Ensemble;
        var z = en.Intercept;
        foreach (var score in scores)
        {
            if (score.Name != SpanishStylometryAnalyzer.SignalName && en.Weights.TryGetValue(score.Name, out var w))
            {
                z += w * score.NormalizedScore;
            }
        }

        if (en.Weights.TryGetValue(SpanishStylometryAnalyzer.SignalName, out var ws))
        {
            z += ws * informalStylometry;
        }

        return Sigmoid(z);
    }

    // Mismos umbrales que EnsembleMath.DetermineVerdict (interno de Infrastructure).
    private static Verdict VerdictFor(double p) => p switch
    {
        < 0.2 => Verdict.Human,
        < 0.4 => Verdict.LikelyHuman,
        < 0.6 => Verdict.Mixed,
        < 0.8 => Verdict.LikelyAI,
        _ => Verdict.AI,
    };

    private static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-z));
}

public sealed record RegisterRoutingCandidate(
    string Version,
    string Variant,
    IReadOnlyList<string> Features,
    RouterModel Router,
    InformalProfileModel InformalProfile)
{
    public void Validate()
    {
        var n = Features.Count;
        if (Router.Mean.Count != n || Router.Scale.Count != n || Router.Coef.Count != Router.Classes.Count
            || Router.Coef.Any(c => c.Count != n) || Router.Intercept.Count != Router.Classes.Count
            || !Router.Classes.Contains("informal"))
        {
            throw new InvalidOperationException("Candidato incoherente: enrutador de tamaño distinto a los rasgos.");
        }

        var st = InformalProfile.Stylometry;
        if (st.Mean.Count != n || st.Scale.Count != n || st.Coef.Count != n)
        {
            throw new InvalidOperationException("Candidato incoherente: estilometría informal de tamaño distinto.");
        }
    }
}

public sealed record RouterModel(
    IReadOnlyList<string> Classes,
    IReadOnlyList<double> Mean,
    IReadOnlyList<double> Scale,
    IReadOnlyList<IReadOnlyList<double>> Coef,
    IReadOnlyList<double> Intercept);

public sealed record InformalProfileModel(StylometryLinear Stylometry, EnsembleLinear Ensemble);

public sealed record StylometryLinear(
    IReadOnlyList<double> Mean,
    IReadOnlyList<double> Scale,
    IReadOnlyList<double> Coef,
    double Intercept);

public sealed record EnsembleLinear(double Intercept, Dictionary<string, double> Weights);

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(RegisterRoutingCandidate))]
internal sealed partial class RegisterRoutingJsonContext : JsonSerializerContext;
