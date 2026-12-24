using System.Text.Json;
using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Core.UseCases;
using IAdetector.Infrastructure.Ensemble;
using IAdetector.Infrastructure.Signals;

namespace IAdetector.Infrastructure.Tests;

/// <summary>
/// Fija el comportamiento adoptado en v1.3.0: el enrutado por registro del español
/// (<see cref="RegisterRoutedEnsembleScorer"/> + <c>RegisterRoutingEs.json</c>) reproduce la réplica
/// Python del candidato con tolerancia 1e-9. Si alguien toca el JSON, la estilometría o la aritmética
/// en un lado y no en el otro, estos tests fallan.
/// </summary>
public class RegisterRoutedEnsembleScorerTests
{
    private const double Tolerance = 1e-9;

    private static readonly string[] BaseSignals =
        ["burstiness", "type-token-ratio", "lexical-entropy", "compression-ratio", "ngram-repetition",
         "onnx-classifier", "perplexity"];

    private readonly RegisterRoutedEnsembleScorer _sut = new();
    private readonly SpanishStylometryAnalyzer _stylometry = new();

    /// <summary>
    /// Casos de paridad: los 12 textos de es-stylometry-parity.json (prosa formal; el fixture de
    /// es_noticias_candidato.py los referencia por índice) más los 6 de registro informal escritos
    /// para el test (make_register_routing_informal_fixture.py), donde s es alta y la mezcla pesa.
    /// </summary>
    public static TheoryData<string, int> ParityCases()
    {
        var data = new TheoryData<string, int>();
        for (var i = 0; i < LoadCases(FormalFixture).Count; i++)
        {
            data.Add(FormalFixture, i);
        }

        for (var i = 0; i < LoadCases(InformalFixture).Count; i++)
        {
            data.Add(InformalFixture, i);
        }

        return data;
    }

    private const string FormalFixture = "es-register-routing-parity.json";
    private const string InformalFixture = "es-register-routing-informal-parity.json";

    /// <summary>
    /// Paridad por componentes con las señales base que dio Python: s del enrutador, estilometría
    /// informal, P_informal, P_producción y P final.
    /// </summary>
    [Theory]
    [MemberData(nameof(ParityCases))]
    public void Components_MatchPythonReplica(string fixture, int caseIndex)
    {
        var (c, text) = LoadCase(fixture, caseIndex);
        var sample = TextSample.Create(text);
        var features = _stylometry.ComputeFeatures(sample);

        AssertClose(c.GetProperty("routerInformal").GetDouble(), _sut.RouterInformal(features), "s del enrutador");
        if (!c.GetProperty("spanish").GetBoolean())
        {
            return;
        }

        var hasData = c.GetProperty("hasData").GetBoolean();
        var scores = BaseSignals
            .Select(n => new SignalScore(n, 0, c.GetProperty("baseSignals").GetProperty(n).GetDouble(), 1, ""))
            .Append(new SignalScore(SpanishStylometryAnalyzer.SignalName, 0,
                c.GetProperty("productionStylometry").GetDouble(), 1, "", hasData))
            .ToList();

        AssertClose(c.GetProperty("informalStylometry").GetDouble(),
            hasData ? _sut.InformalStylometry(features) : 0.5, "estilometría informal");
        AssertClose(c.GetProperty("informalProbability").GetDouble(),
            _sut.InformalProbability(scores, features), "P informal");
        AssertClose(c.GetProperty("productionProbability").GetDouble(),
            new CalibratedEnsembleScorer().Combine(sample, scores).AiProbability, "P producción");
        AssertClose(c.GetProperty("probability").GetDouble(), _sut.Combine(sample, scores).AiProbability, "P final");
    }

    /// <summary>
    /// Paridad de extremo a extremo con el motor tal como se instala sin modelos ONNX descargados:
    /// TODO se calcula en C# (señales base con los analizadores reales, estilometría y enrutado) a
    /// través de <see cref="DetectTextUseCase"/>. Los modelos ONNX pesan 0 en los dos perfiles del
    /// español, así que no mueven la probabilidad.
    /// <para>
    /// Desviación declarada (docs/SPANISH.md): la réplica Python modela las señales ONNX como «con
    /// datos, 0,0», así que nunca se queda sin evidencia. El motor sin modelos las marca «sin datos»;
    /// en un texto tan corto que ninguna señal estadística mide, aplica la regla de siempre (también
    /// en v1.2.0): sin evidencia no hay veredicto, Mixed 0,5. Ese caso se comprueba aparte.
    /// </para>
    /// Fuera del español, el resultado es el de producción, idéntico.
    /// </summary>
    [Theory]
    [MemberData(nameof(ParityCases))]
    public async Task EndToEnd_EngineWithoutOnnxModels_MatchesPythonReplica(string fixture, int caseIndex)
    {
        var (c, text) = LoadCase(fixture, caseIndex);
        var analyzers = StatisticalAnalyzers();
        var routed = await new DetectTextUseCase(analyzers, _sut).DetectAsync(text);

        if (!c.GetProperty("spanish").GetBoolean())
        {
            var production = await new DetectTextUseCase(analyzers, new CalibratedEnsembleScorer()).DetectAsync(text);
            Assert.Equal(production.AiProbability, routed.AiProbability);
            Assert.Equal(production.Verdict, routed.Verdict);
            return;
        }

        Assert.Equal(TextLanguage.Spanish, routed.DetectedLanguage);
        if (routed.Signals.All(s => !s.HasData))
        {
            Assert.Equal(Verdict.Mixed, routed.Verdict);
            Assert.Equal(0.5, routed.AiProbability);
            return;
        }

        AssertClose(c.GetProperty("probability").GetDouble(), routed.AiProbability, "P final (motor completo)");
    }

    /// <summary>
    /// Igual que el anterior, pero con las señales ONNX como las modela la réplica (con datos, 0,0):
    /// entonces el motor reproduce la réplica en TODOS los textos en español, también en los cortos.
    /// Demuestra que la única diferencia de extremo a extremo es la regla de «sin evidencia».
    /// </summary>
    [Theory]
    [MemberData(nameof(ParityCases))]
    public async Task EndToEnd_EngineWithOnnxSignalsAsReplicaModelsThem_MatchesPythonReplicaEverywhere(string fixture, int caseIndex)
    {
        var (c, text) = LoadCase(fixture, caseIndex);
        if (!c.GetProperty("spanish").GetBoolean())
        {
            return;
        }

        var analyzers = StatisticalAnalyzers()
            .Append(new ConstantSignal("onnx-classifier"))
            .Append(new ConstantSignal("perplexity"))
            .ToList();
        var routed = await new DetectTextUseCase(analyzers, _sut).DetectAsync(text);

        AssertClose(c.GetProperty("probability").GetDouble(), routed.AiProbability, "P final (motor completo, ONNX como la réplica)");
    }

    /// <summary>
    /// Alcance de la desviación declarada: de los 16 textos en español de los fixtures, solo 2 (los de
    /// 20 y 37 palabras, una sola oración) se quedan sin ninguna señal con datos en el motor sin
    /// modelos ONNX. Si la cifra crece, la paridad se está rompiendo por otro lado.
    /// </summary>
    [Fact]
    public async Task OnlyTheTwoShortestSpanishCases_LackEvidenceWithoutOnnxModels()
    {
        var noEvidence = new List<string>();
        foreach (var fixture in new[] { FormalFixture, InformalFixture })
        {
            var cases = LoadCases(fixture);
            for (var i = 0; i < cases.Count; i++)
            {
                var (c, text) = LoadCase(fixture, i);
                if (!c.GetProperty("spanish").GetBoolean())
                {
                    continue;
                }

                var result = await new DetectTextUseCase(StatisticalAnalyzers(), _sut).DetectAsync(text);
                if (result.Signals.All(s => !s.HasData))
                {
                    noEvidence.Add($"{fixture}#{i}");
                }
            }
        }

        Assert.Equal([$"{FormalFixture}#10", $"{InformalFixture}#4"], noEvidence);
    }

    [Fact]
    public void NonSpanishText_ReturnsProductionResultUnchanged()
    {
        var sample = TextSample.Create(File.ReadAllText(FixturePaths.Human("anecdote1.txt")));
        Assert.NotEqual(TextLanguage.Spanish, LanguageDetector.Detect(sample));
        var scores = new List<SignalScore>
        {
            new("burstiness", 0, 0.7, 1, ""), new("type-token-ratio", 0, 0.4, 1, ""),
            new(SpanishStylometryAnalyzer.SignalName, 0, 0.5, 0, "", HasData: false),
        };

        var production = new CalibratedEnsembleScorer().Combine(sample, scores);
        var routed = _sut.Combine(sample, scores);

        Assert.Equal(production.AiProbability, routed.AiProbability);
        Assert.Equal(production.Verdict, routed.Verdict);
        Assert.Equal(production.Confidence, routed.Confidence);
    }

    [Fact]
    public void SpanishTextWithoutEvidence_StaysMixedAtHalfWithZeroConfidence()
    {
        // Sin ninguna señal con datos no hay veredicto, tampoco con enrutado: la mezcla no puede
        // inventar evidencia que producción no tiene.
        var sample = TextSample.Create("Hola, ¿qué tal? Esto es una prueba muy corta en español para el test.");
        var scores = new List<SignalScore>
        {
            new("burstiness", 0, 0.5, 0.1, "", HasData: false),
            new(SpanishStylometryAnalyzer.SignalName, 0, 0.5, 0.1, "", HasData: false),
        };

        var result = _sut.Combine(sample, scores);

        Assert.Equal(Verdict.Mixed, result.Verdict);
        Assert.Equal(0.5, result.AiProbability);
        Assert.Equal(0.0, result.Confidence);
    }

    [Fact]
    public void InformalText_IsRoutedToInformalProfile_AndFormalProseIsNot()
    {
        // Regresión del comportamiento que justifica la adopción: lo coloquial va al perfil informal
        // (s alta) y la prosa formal se queda en producción (s baja). Textos de los fixtures.
        var formal = LoadCases(FormalFixture).Where(c => c.GetProperty("spanish").GetBoolean()).ToList();
        var informal = LoadCases(InformalFixture).Where(c => c.GetProperty("spanish").GetBoolean()).ToList();

        Assert.All(formal, c => Assert.True(c.GetProperty("routerInformal").GetDouble() < 0.1));
        Assert.True(informal.Count(c => c.GetProperty("routerInformal").GetDouble() > 0.9) >= 3);
        foreach (var c in formal.Concat(informal))
        {
            var text = c.TryGetProperty("text", out var t) ? t.GetString()! : FormalText(c.GetProperty("index").GetInt32());
            AssertClose(c.GetProperty("routerInformal").GetDouble(),
                _sut.RouterInformal(_stylometry.ComputeFeatures(TextSample.Create(text))), "s del enrutador");
        }
    }

    [Fact]
    public void EmbeddedProfile_IsTheAdoptedVariant_AlignedWithInstalledStylometry()
    {
        var profile = EnsembleWeightsResource.LoadSpanishRegisterRouting();

        Assert.Equal("tres-clases mezcla-suave", profile.Variant);
        Assert.Equal("noticias-2026-12-21", profile.Version);
        Assert.Equal(["formal-otro", "noticias", "informal"], profile.Router.Classes);
        Assert.Equal(_stylometry.FeatureNames, profile.Features);
    }

    [Fact]
    public void Profile_WithFeaturesNotMatchingStylometry_IsRejected()
    {
        var profile = EnsembleWeightsResource.LoadSpanishRegisterRouting();
        var reordered = profile with { Features = profile.Features.Reverse().ToList() };

        var ex = Assert.Throws<InvalidOperationException>(
            () => new RegisterRoutedEnsembleScorer(new CalibratedEnsembleScorer(), _stylometry, reordered));
        Assert.Contains("SpanishStylometry.json", ex.Message);
    }

    private static List<ISignalAnalyzer> StatisticalAnalyzers() =>
    [
        new BurstinessAnalyzer(), new TypeTokenRatioAnalyzer(), new EntropyAnalyzer(),
        new CompressionRatioAnalyzer(), new NGramRepetitionAnalyzer(), new SpanishStylometryAnalyzer(),
    ];

    private static (JsonElement Case, string Text) LoadCase(string fixture, int index)
    {
        var c = LoadCases(fixture)[index];
        var text = c.TryGetProperty("text", out var t) ? t.GetString()! : FormalText(c.GetProperty("index").GetInt32());
        return (c, text);
    }

    private static List<JsonElement> LoadCases(string fixture)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(FixturePaths.File(fixture)));
        return doc.RootElement.GetProperty("cases").EnumerateArray().Select(e => e.Clone()).ToList();
    }

    // El fixture formal no copia los textos: los referencia por índice en es-stylometry-parity.json.
    private static string FormalText(int index) =>
        LoadCases("es-stylometry-parity.json")[index].GetProperty("text").GetString()!;

    /// <summary>Señal con datos y puntuación 0,0: lo que la réplica Python pone para los modelos ONNX.</summary>
    private sealed class ConstantSignal(string name) : ISignalAnalyzer
    {
        public string Name => name;

        public Task<SignalScore> AnalyzeAsync(TextSample sample, CancellationToken cancellationToken = default) =>
            Task.FromResult(new SignalScore(name, 0.0, 0.0, 1.0, "Como en la réplica Python."));
    }

    private static void AssertClose(double expected, double actual, string what) =>
        Assert.True(Math.Abs(expected - actual) < Tolerance, $"{what}: Python {expected:R} vs C# {actual:R} (|Δ| = {Math.Abs(expected - actual):E2})");
}
