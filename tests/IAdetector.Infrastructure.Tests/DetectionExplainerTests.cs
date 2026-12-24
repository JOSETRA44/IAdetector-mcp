using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Ensemble;
using Xunit;

namespace IAdetector.Infrastructure.Tests;

/// <summary>
/// Pruebas del explicador prescriptivo con pesos y rangos sintéticos: la contribución es
/// β × puntuación, el estado compara contra el rango humano y las acciones priorizadas
/// salen solo de señales con datos y fuera de rango, ordenadas por contribución.
/// </summary>
public class DetectionExplainerTests
{
    private static readonly EnsembleWeightsData Weights = new(
        Intercept: -1.0,
        Weights: new Dictionary<string, double> { ["burstiness"] = 2.0, ["perplexity"] = 3.0 });

    private static readonly Dictionary<string, HumanRange> Ranges = new()
    {
        ["burstiness"] = new HumanRange(0.1, 0.5, 0.9, 599),
        ["perplexity"] = new HumanRange(0.0, 0.15, 0.45, 838),
    };

    private static DetectionExplainer Explainer() => new(Weights, Ranges);

    private static DetectionResult ResultWith(params SignalScore[] signals) =>
        new(Verdict.LikelyAI, 0.8, 0.9, signals, ChunkInfo: null);

    [Fact]
    public void Explain_AboveHumanRange_ReportsContributionStatusAndPrioritizedAction()
    {
        var explanation = Explainer().Explain(ResultWith(
            new SignalScore("burstiness", 0.3, 0.95, 1.0, "")));

        var diagnostic = Assert.Single(explanation.Signals);
        Assert.Equal(SignalStatus.AboveHumanRange, diagnostic.Status);
        Assert.Equal(2.0, diagnostic.Coefficient);
        Assert.Equal(1.9, diagnostic.LogitContribution!.Value, precision: 10);
        Assert.Contains("burstiness", Assert.Single(explanation.PrioritizedActions));
        Assert.Equal(1, explanation.SignalsWithData);
    }

    [Fact]
    public void Explain_InHumanRange_NoAction()
    {
        var explanation = Explainer().Explain(ResultWith(
            new SignalScore("burstiness", 0.3, 0.5, 1.0, "")));

        Assert.Equal(SignalStatus.InHumanRange, explanation.Signals[0].Status);
        Assert.Empty(explanation.PrioritizedActions);
    }

    [Fact]
    public void Explain_NoData_MarksStatusAndExplainsWhy()
    {
        var explanation = Explainer().Explain(ResultWith(
            new SignalScore("burstiness", 0.0, 0.5, 1.0, "", HasData: false)));

        var diagnostic = explanation.Signals[0];
        Assert.Equal(SignalStatus.NoData, diagnostic.Status);
        Assert.Contains("Sin datos", diagnostic.Recommendation);
        Assert.Equal(0, explanation.SignalsWithData);
        Assert.Empty(explanation.PrioritizedActions);
    }

    [Fact]
    public void Explain_TwoSignalsAboveRange_ActionsOrderedByContribution()
    {
        var explanation = Explainer().Explain(ResultWith(
            new SignalScore("burstiness", 0.3, 0.95, 1.0, ""),   // contribución 1.9
            new SignalScore("perplexity", 120.0, 0.9, 1.0, ""))); // contribución 2.7

        Assert.Equal(2, explanation.PrioritizedActions.Count);
        Assert.Contains("perplexity", explanation.PrioritizedActions[0]);
        Assert.Contains("burstiness", explanation.PrioritizedActions[1]);
    }

    [Fact]
    public void Explain_SpanishResult_NotesSpanishProfileAndItsLevel()
    {
        var result = new DetectionResult(
            Verdict.LikelyHuman, 0.1, 0.8,
            [new SignalScore("burstiness", 0.3, 0.4, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.Spanish);

        var explanation = Explainer().Explain(result);

        Assert.Equal(TextLanguage.Spanish, explanation.Language);
        Assert.Contains(explanation.Warnings, w => w.Contains("perfil calibrado en español"));
    }

    [Fact]
    public void Explain_ShortSpanishText_AddsShortTextWarning()
    {
        var result = new DetectionResult(
            Verdict.LikelyAI, 0.8, 0.8,
            [new SignalScore("burstiness", 0.3, 0.4, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.Spanish);

        var explanation = Explainer().Explain(result, wordCount: 120);

        Assert.Contains(explanation.Warnings, w => w.StartsWith("Texto corto (120 palabras)", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(DetectionExplainer.ShortSpanishTextWords)]
    [InlineData(450)]
    public void Explain_SpanishTextNotShortOrUnknownLength_NoShortTextWarning(int? words)
    {
        var result = new DetectionResult(
            Verdict.LikelyHuman, 0.1, 0.8,
            [new SignalScore("burstiness", 0.3, 0.4, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.Spanish);

        Assert.DoesNotContain(Explainer().Explain(result, words).Warnings,
            w => w.StartsWith("Texto corto", StringComparison.Ordinal));
    }

    [Fact]
    public void Explain_ShortEnglishText_NoShortTextWarning()
    {
        // El aviso por longitud es solo del perfil español: el inglés no cambia.
        var result = new DetectionResult(
            Verdict.LikelyHuman, 0.1, 0.8,
            [new SignalScore("burstiness", 0.3, 0.4, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.English);

        Assert.Empty(Explainer().Explain(result, wordCount: 80).Warnings);
    }

    [Fact]
    public void Explain_EnglishResult_NoLanguageWarnings()
    {
        var result = new DetectionResult(
            Verdict.LikelyHuman, 0.1, 0.8,
            [new SignalScore("burstiness", 0.3, 0.4, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.English);

        Assert.Empty(Explainer().Explain(result).Warnings);
    }

    private static readonly EnsembleWeightsData InformalWeights = new(
        Intercept: 0.5,
        Weights: new Dictionary<string, double> { ["burstiness"] = -1.0, ["es-stylometry"] = 4.0 });

    private static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-z));

    /// <summary>
    /// Resultado enrutado sintético: formal logit = −1 + 2·0,95 = 0,9; informal logit = 0,5 − 0,95 +
    /// 4·0,9 = 3,15 (es-stylometry entra con la estilometría informal 0,9, no con su puntuación 0,3).
    /// </summary>
    private static DetectionResult RoutedResult(double s)
    {
        var pf = Sigmoid(0.9);
        var pi = Sigmoid(3.15);
        var p = ((1 - s) * pf) + (s * pi);
        return new DetectionResult(
            Verdict.AI, p, 0.8,
            [new SignalScore("burstiness", 0.3, 0.95, 1.0, ""), new SignalScore("es-stylometry", 0.3, 0.3, 1.0, "")],
            ChunkInfo: null, DetectedLanguage: TextLanguage.Spanish,
            RegisterRouting: new RegisterRouting(s, pf, pi, InformalStylometry: 0.9));
    }

    private static DetectionExplainer RoutedExplainer()
    {
        var ranges = new Dictionary<string, HumanRange>(Ranges) { ["es-stylometry"] = new HumanRange(0.0, 0.1, 0.2, 100) };
        return new DetectionExplainer(Weights, ranges, Weights, ranges, InformalWeights);
    }

    [Fact]
    public void Explain_RoutedSpanishResult_DecomposesBothProfilesAndReconcilesWithProbability()
    {
        var result = RoutedResult(s: 0.8);

        var explanation = RoutedExplainer().Explain(result);

        var routing = Assert.IsType<RegisterRoutingExplanation>(explanation.RegisterRouting);
        Assert.Equal(0.8, routing.InformalWeight);
        Assert.Equal(1 - 0.8, routing.Formal.Weight);
        Assert.Equal(0.8, routing.Informal.Weight);
        Assert.Equal(0.9, routing.Formal.Logit, tolerance: 1e-12);
        Assert.Equal(3.15, routing.Informal.Logit, tolerance: 1e-12);
        Assert.Equal(Sigmoid(routing.Formal.Logit), routing.Formal.Probability, tolerance: 1e-12);
        Assert.Equal(Sigmoid(routing.Informal.Logit), routing.Informal.Probability, tolerance: 1e-12);

        // La estilometría informal sustituye a la puntuación de es-stylometry en el perfil informal.
        var style = Assert.Single(routing.Informal.Signals, c => c.Name == "es-stylometry");
        Assert.Equal(0.9, style.Score);
        Assert.Equal(3.6, style.LogitContribution, tolerance: 1e-12);
        Assert.DoesNotContain(routing.Formal.Signals, c => c.Name == "es-stylometry");

        // Reconciliación exacta con la probabilidad devuelta.
        Assert.Equal(result.AiProbability, routing.AiProbability);
        Assert.Equal(result.AiProbability, routing.Formal.WeightedProbability + routing.Informal.WeightedProbability);
        Assert.Contains("= " + routing.AiProbability.ToString("0.000", System.Globalization.CultureInfo.InvariantCulture).Replace('.', ','),
            routing.Summary);
    }

    [Fact]
    public void Explain_RoutedSpanishResult_KeepsFormalCoefficientsButOrdersActionsByMixedContribution()
    {
        var explanation = RoutedExplainer().Explain(RoutedResult(s: 0.8));

        var burstiness = Assert.Single(explanation.Signals, d => d.Name == "burstiness");
        Assert.Equal(2.0, burstiness.Coefficient);
        Assert.Equal(1.9, burstiness.LogitContribution!.Value, tolerance: 1e-12);       // formal, como antes
        Assert.Equal(-0.38, burstiness.MixedLogitContribution!.Value, tolerance: 1e-12); // 0,2·1,9 + 0,8·(−0,95)

        var style = Assert.Single(explanation.Signals, d => d.Name == "es-stylometry");
        Assert.Null(style.LogitContribution);                                          // sin coeficiente formal
        Assert.Equal(2.88, style.MixedLogitContribution!.Value, tolerance: 1e-12);       // 0,2·0 + 0,8·3,6

        // Con la contribución formal, burstiness iría primero; con la mezcla aplicada, es-stylometry.
        Assert.Equal(2, explanation.PrioritizedActions.Count);
        Assert.StartsWith("es-stylometry", explanation.PrioritizedActions[0], StringComparison.Ordinal);
        Assert.Contains(explanation.Warnings, w => w.Contains("registerRouting", StringComparison.Ordinal));
    }

    [Fact]
    public void Explain_RoutedResultWithoutInformalProfile_NoBreakdownAndWarningSaysSo()
    {
        // Sin el ensemble informal no se puede desglosar: ni bloque ni contribución mezclada, y el
        // aviso dice que las contribuciones son solo las del perfil formal.
        var explanation = Explainer().Explain(RoutedResult(s: 0.8));

        Assert.Null(explanation.RegisterRouting);
        Assert.All(explanation.Signals, d => Assert.Null(d.MixedLogitContribution));
        Assert.Contains(explanation.Warnings, w => w.Contains("no trae el desglose de la mezcla", StringComparison.Ordinal));
    }

    [Fact]
    public void Explain_SignalWithoutWeights_NullContributionButStillDiagnosed()
    {
        var explanation = Explainer().Explain(ResultWith(
            new SignalScore("desconocida", 1.0, 0.7, 1.0, "")));

        var diagnostic = explanation.Signals[0];
        Assert.Null(diagnostic.Coefficient);
        Assert.Null(diagnostic.LogitContribution);
        Assert.Equal(SignalStatus.NoReference, diagnostic.Status);
    }
}
