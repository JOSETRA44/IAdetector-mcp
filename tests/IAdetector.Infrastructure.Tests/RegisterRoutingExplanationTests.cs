using System.Text.Json;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Core.UseCases;
using IAdetector.Infrastructure.Ensemble;
using IAdetector.Infrastructure.Serialization;
using IAdetector.Infrastructure.Signals;

namespace IAdetector.Infrastructure.Tests;

/// <summary>
/// <c>explain_detection</c> explica la mezcla que de verdad aplicó el motor en español (v1.3.0):
/// con el motor instalado (sin modelos ONNX) y el explicador instalado, sobre los textos de los
/// fixtures de paridad del enrutado, que aquí solo se leen. Fija tres cosas:
/// <list type="bullet">
/// <item>en un texto coloquial que el enrutador manda al perfil informal, el desglose reconcilia
/// exactamente con la P devuelta (y la explicación de solo el perfil formal no lo haría);</item>
/// <item>en prosa formal, el diagnóstico por señal sigue como antes;</item>
/// <item>los valores que el motor deja en el resultado son los que usó: la P sale bit a bit de ellos.</item>
/// </list>
/// </summary>
public class RegisterRoutingExplanationTests
{
    private const string FormalFixture = "es-register-routing-parity.json";
    private const string InformalFixture = "es-register-routing-informal-parity.json";

    private readonly RegisterRoutedEnsembleScorer _engine = new();
    private readonly DetectionExplainer _explainer = new();

    [Fact]
    public async Task ColloquialText_RoutedToInformal_ExplanationReconcilesWithFinalProbability()
    {
        // Caso 1 del fixture informal: s ≈ 0,996, P_formal ≈ 0,14 y P final ≈ 0,97. Con la explicación
        // de antes (solo perfil formal), las contribuciones sumaban a una P de ~0,14 junto a un 0,97.
        var result = await DetectAsync(LoadCase(InformalFixture, 1).Text);
        var explanation = _explainer.Explain(result);

        var routing = Assert.IsType<RegisterRoutingExplanation>(explanation.RegisterRouting);
        Assert.True(routing.InformalWeight > 0.99, $"s = {routing.InformalWeight:R}");
        Assert.True(result.AiProbability > 0.9, $"P = {result.AiProbability:R}");
        AssertReconciles(result, explanation);

        // Lo que mostraba la explicación de antes: σ(intercepto formal + Σ logitContribution) — la P
        // del perfil formal, lejos de la devuelta.
        var formalOnly = Sigmoid(routing.Formal.Intercept + explanation.Signals.Sum(d => d.LogitContribution ?? 0.0));
        Assert.True(formalOnly < 0.3, $"P solo-formal = {formalOnly:R}");
        Assert.Equal(routing.Formal.Probability, formalOnly, tolerance: 1e-12);

        Assert.Contains(explanation.Warnings, w => w.Contains("registerRouting", StringComparison.Ordinal));
        Assert.Contains(explanation.Signals, d => d.MixedLogitContribution is not null);
    }

    [Fact]
    public async Task AllColloquialTextsWithEvidence_ExplanationReconciles()
    {
        var checkedCases = 0;
        foreach (var (c, text) in LoadCases(InformalFixture))
        {
            if (!c.GetProperty("spanish").GetBoolean() || c.GetProperty("routerInformal").GetDouble() < 0.5)
            {
                continue;
            }

            var result = await DetectAsync(text);
            if (result.Signals.All(s => !s.HasData))
            {
                continue; // sin evidencia: Mixed 0,5, sin mezcla (comprobado aparte)
            }

            AssertReconciles(result, _explainer.Explain(result));
            checkedCases++;
        }

        Assert.True(checkedCases >= 3, $"solo {checkedCases} textos coloquiales con evidencia");
    }

    [Fact]
    public async Task FormalProse_DiagnosticsStayAsBefore_AndMixIsReconciledWithLowInformalWeight()
    {
        var checkedCases = 0;
        foreach (var (c, text) in LoadCases(FormalFixture))
        {
            if (!c.GetProperty("spanish").GetBoolean())
            {
                continue;
            }

            var result = await DetectAsync(text);
            if (result.Signals.All(s => !s.HasData))
            {
                continue;
            }

            var explanation = _explainer.Explain(result);
            var routing = Assert.IsType<RegisterRoutingExplanation>(explanation.RegisterRouting);
            Assert.True(routing.InformalWeight < 0.1, $"s = {routing.InformalWeight:R}");
            AssertReconciles(result, explanation);

            // «Como hoy»: la explicación sin la mezcla es exactamente la que daba el explicador antes.
            var before = _explainer.Explain(result with { RegisterRouting = null });
            Assert.Null(before.RegisterRouting);
            Assert.Equal(before.Verdict, explanation.Verdict);
            Assert.Equal(before.AiProbability, explanation.AiProbability);
            Assert.Equal(before.Confidence, explanation.Confidence);
            Assert.Equal(before.Signals, explanation.Signals.Select(d => d with { MixedLogitContribution = null }));
            // Mismas acciones; el orden solo podría cambiar en casi-empates (s < 0,1). Si hay más de 5
            // señales fuera de rango, el recorte a 5 depende del orden y solo se compara cuántas son.
            var aboveRange = before.Signals.Count(d => d.HasData && d.Status == SignalStatus.AboveHumanRange);
            if (aboveRange <= 5)
            {
                Assert.Equal(before.PrioritizedActions.Order(StringComparer.Ordinal),
                    explanation.PrioritizedActions.Order(StringComparer.Ordinal));
            }
            else
            {
                Assert.Equal(before.PrioritizedActions.Count, explanation.PrioritizedActions.Count);
            }

            checkedCases++;
        }

        Assert.True(checkedCases >= 10, $"solo {checkedCases} textos formales con evidencia");
    }

    [Fact]
    public async Task CarriedMix_IsWhatTheEngineUsed_ProbabilityIsBitIdentical()
    {
        // La P devuelta sale bit a bit de los valores que el motor deja en el resultado, y esos
        // valores son los de sus propios componentes públicos (los que fija el test de paridad).
        var production = new CalibratedEnsembleScorer();
        var stylometry = new SpanishStylometryAnalyzer();
        var checkedCases = 0;
        foreach (var fixture in new[] { FormalFixture, InformalFixture })
        {
            foreach (var (c, text) in LoadCases(fixture))
            {
                if (!c.GetProperty("spanish").GetBoolean())
                {
                    continue;
                }

                var result = await DetectAsync(text);
                if (result.Signals.All(s => !s.HasData))
                {
                    Assert.Null(result.RegisterRouting);
                    continue;
                }

                var sample = TextSample.Create(text);
                var features = stylometry.ComputeFeatures(sample);
                var mix = Assert.IsType<RegisterRouting>(result.RegisterRouting);
                Assert.Equal(_engine.RouterInformal(features), mix.InformalWeight);
                Assert.Equal(production.Combine(sample, result.Signals).AiProbability, mix.FormalProbability);
                Assert.Equal(_engine.InformalProbability(result.Signals, features), mix.InformalProbability);
                Assert.Equal(((1 - mix.InformalWeight) * mix.FormalProbability) + (mix.InformalWeight * mix.InformalProbability),
                    result.AiProbability);
                checkedCases++;
            }
        }

        Assert.Equal(14, checkedCases); // los 16 textos en español menos los 2 sin evidencia
    }

    [Fact]
    public async Task EnglishText_NoMix_AndJsonOutputHasNoNewFields()
    {
        var result = await DetectAsync(File.ReadAllText(FixturePaths.Human("anecdote1.txt")));
        Assert.NotEqual(TextLanguage.Spanish, result.DetectedLanguage);
        Assert.Null(result.RegisterRouting);

        var explanation = _explainer.Explain(result);
        Assert.Null(explanation.RegisterRouting);

        using var explainJson = JsonDocument.Parse(JsonSerializer.Serialize(explanation, IAdetectorJsonContext.Default.DetectionExplanation));
        Assert.False(explainJson.RootElement.TryGetProperty("registerRouting", out _));
        Assert.All(explainJson.RootElement.GetProperty("signals").EnumerateArray(),
            s => Assert.False(s.TryGetProperty("mixedLogitContribution", out _)));

        using var detectJson = JsonDocument.Parse(JsonSerializer.Serialize(result, IAdetectorJsonContext.Default.DetectionResult));
        Assert.False(detectJson.RootElement.TryGetProperty("registerRouting", out _));
    }

    [Fact]
    public async Task SpanishRoutedText_JsonCarriesMix_AndResultRoundTripsThroughCacheFormat()
    {
        var result = await DetectAsync(LoadCase(InformalFixture, 1).Text);
        var explanation = _explainer.Explain(result);

        using var explainJson = JsonDocument.Parse(JsonSerializer.Serialize(explanation, IAdetectorJsonContext.Default.DetectionExplanation));
        var routing = explainJson.RootElement.GetProperty("registerRouting");
        Assert.Equal(explanation.RegisterRouting!.InformalWeight, routing.GetProperty("informalWeight").GetDouble());
        Assert.Equal(result.AiProbability, routing.GetProperty("aiProbability").GetDouble());
        Assert.True(routing.GetProperty("formal").GetProperty("signals").GetArrayLength() > 0);
        Assert.True(routing.GetProperty("informal").TryGetProperty("weightedProbability", out _));
        Assert.Contains(explainJson.RootElement.GetProperty("signals").EnumerateArray(),
            s => s.TryGetProperty("mixedLogitContribution", out _));

        // La caché guarda el DetectionResult serializado: la mezcla tiene que sobrevivir al viaje.
        var roundTrip = JsonSerializer.Deserialize(
            JsonSerializer.Serialize(result, IAdetectorJsonContext.Default.DetectionResult),
            IAdetectorJsonContext.Default.DetectionResult);
        Assert.Equal(result.RegisterRouting, roundTrip!.RegisterRouting);
        Assert.Equal(result.AiProbability, roundTrip.AiProbability);
    }

    /// <summary>
    /// Reconciliación: cada perfil cuadra (logit = intercepto + Σ contribuciones; P = σ(logit)) y la
    /// suma de lo que aporta cada perfil es la P devuelta, bit a bit.
    /// </summary>
    private static void AssertReconciles(DetectionResult result, DetectionExplanation explanation)
    {
        var routing = Assert.IsType<RegisterRoutingExplanation>(explanation.RegisterRouting);
        var mix = Assert.IsType<RegisterRouting>(result.RegisterRouting);

        Assert.Equal(mix.InformalWeight, routing.InformalWeight);
        Assert.Equal(1 - mix.InformalWeight, routing.Formal.Weight);
        Assert.Equal(mix.InformalWeight, routing.Informal.Weight);
        foreach (var profile in new[] { routing.Formal, routing.Informal })
        {
            Assert.Equal(profile.Logit, profile.Intercept + profile.Signals.Sum(c => c.LogitContribution), tolerance: 1e-12);
            Assert.Equal(profile.Probability, Sigmoid(profile.Logit), tolerance: 1e-12);
            Assert.Equal(profile.Weight * profile.Probability, profile.WeightedProbability);
            Assert.All(profile.Signals, c => Assert.Equal(c.Coefficient * c.Score, c.LogitContribution));
        }

        Assert.Equal(mix.FormalProbability, routing.Formal.Probability);
        Assert.Equal(mix.InformalProbability, routing.Informal.Probability);
        Assert.Equal(result.AiProbability, routing.AiProbability);
        Assert.Equal(result.AiProbability, routing.Formal.WeightedProbability + routing.Informal.WeightedProbability);
        Assert.Equal(result.AiProbability, explanation.AiProbability);
    }

    private async Task<DetectionResult> DetectAsync(string text) =>
        await new DetectTextUseCase(StatisticalAnalyzers(), _engine).DetectAsync(text);

    private static List<ISignalAnalyzer> StatisticalAnalyzers() =>
    [
        new BurstinessAnalyzer(), new TypeTokenRatioAnalyzer(), new EntropyAnalyzer(),
        new CompressionRatioAnalyzer(), new NGramRepetitionAnalyzer(), new SpanishStylometryAnalyzer(),
    ];

    private static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-z));

    private static (JsonElement Case, string Text) LoadCase(string fixture, int index) => LoadCases(fixture)[index];

    private static List<(JsonElement Case, string Text)> LoadCases(string fixture)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(FixturePaths.File(fixture)));
        return doc.RootElement.GetProperty("cases").EnumerateArray()
            .Select(e => e.Clone())
            .Select(c => (c, c.TryGetProperty("text", out var t) ? t.GetString()! : FormalText(c.GetProperty("index").GetInt32())))
            .ToList();
    }

    // El fixture formal no copia los textos: los referencia por índice en es-stylometry-parity.json.
    private static string FormalText(int index)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(FixturePaths.File("es-stylometry-parity.json")));
        return doc.RootElement.GetProperty("cases")[index].GetProperty("text").GetString()!;
    }
}
