using System.Text.Json;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Ensemble;
using IAdetector.Infrastructure.Signals;
using IAdetector.RegisterRouting;

namespace IAdetector.RegisterRouting.Tests;

public class RegisterRoutedEnsembleScorerTests
{
    private static readonly string RepoRoot = FindRepoRoot();
    private static readonly string CandidatePath =
        Path.Combine(RepoRoot, "scripts", "calibration", "candidato_noticias", "candidato_noticias.json");
    private static readonly string FixturePath = Path.Combine(RepoRoot, "prototypes",
        "IAdetector.RegisterRouting.Tests", "Fixtures", "noticias-routing-parity.json");

    private static readonly string[] BaseSignals =
        ["burstiness", "type-token-ratio", "lexical-entropy", "compression-ratio", "ngram-repetition",
         "onnx-classifier", "perplexity"];

    /// <summary>
    /// Paridad con la réplica Python (es_noticias_candidato.py, la misma aritmética del experimento):
    /// s del enrutador, estilometría informal, probabilidad de producción y probabilidad final para
    /// cada texto del fixture, con las señales base que dio Python. Tolerancia 1e-9.
    /// </summary>
    [Fact]
    public void RouterAndMixture_MatchPythonReplica()
    {
        var candidate = RegisterRoutedEnsembleScorer.Load(CandidatePath);
        var sut = new RegisterRoutedEnsembleScorer(candidate);
        var stylometry = new SpanishStylometryAnalyzer();
        using var doc = JsonDocument.Parse(File.ReadAllText(FixturePath));
        var cases = doc.RootElement.GetProperty("cases").EnumerateArray().ToList();
        Assert.True(cases.Count >= 10);
        // Los textos son los del fixture ya commiteado de la estilometría (referenciados por índice).
        using var texts = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(RepoRoot, "tests", "Fixtures", "es-stylometry-parity.json")));
        var textCases = texts.RootElement.GetProperty("cases").EnumerateArray().ToList();
        var spanishCases = 0;

        foreach (var c in cases)
        {
            var sample = TextSample.Create(textCases[c.GetProperty("index").GetInt32()].GetProperty("text").GetString()!);
            var features = stylometry.ComputeFeatures(sample);
            AssertClose(c.GetProperty("routerInformal").GetDouble(), sut.RouterInformal(features), "s del enrutador");
            if (!c.GetProperty("spanish").GetBoolean())
            {
                continue;
            }

            spanishCases++;
            var hasData = c.GetProperty("hasData").GetBoolean();
            var scores = BaseSignals
                .Select(n => new SignalScore(n, 0, c.GetProperty("baseSignals").GetProperty(n).GetDouble(), 1, ""))
                .Append(new SignalScore(SpanishStylometryAnalyzer.SignalName, 0,
                    c.GetProperty("productionStylometry").GetDouble(), 1, "", hasData))
                .ToList();

            AssertClose(c.GetProperty("informalStylometry").GetDouble(),
                hasData ? sut.InformalStylometry(features) : 0.5, "estilometría informal");
            AssertClose(c.GetProperty("informalProbability").GetDouble(),
                sut.InformalProbability(scores, c.GetProperty("informalStylometry").GetDouble()), "P informal");
            var production = new CalibratedEnsembleScorer().Combine(sample, scores);
            AssertClose(c.GetProperty("productionProbability").GetDouble(), production.AiProbability, "P producción");
            var result = sut.Combine(sample, scores);
            AssertClose(c.GetProperty("probability").GetDouble(), result.AiProbability, "P final");
        }

        Assert.True(spanishCases >= 10);
    }

    [Fact]
    public void NonSpanishText_ReturnsProductionUnchanged()
    {
        var sut = new RegisterRoutedEnsembleScorer(RegisterRoutedEnsembleScorer.Load(CandidatePath));
        var sample = TextSample.Create("The detector only measures Spanish text, so this English sentence must "
            + "return the production result unchanged by the register router prototype.");
        var scores = new List<SignalScore> { new("burstiness", 0, 0.7, 1, ""), new("type-token-ratio", 0, 0.4, 1, "") };
        Assert.Equal(new CalibratedEnsembleScorer().Combine(sample, scores).AiProbability,
            sut.Combine(sample, scores).AiProbability);
    }

    [Fact]
    public void Candidate_IsCoherentWithInstalledStylometry()
    {
        var candidate = RegisterRoutedEnsembleScorer.Load(CandidatePath);
        candidate.Validate();
        Assert.Equal(["formal-otro", "noticias", "informal"], candidate.Router.Classes);
        var sample = TextSample.Create("Según el informe publicado ayer, la cifra de contagios bajó por tercera semana "
            + "consecutiva en la capital, aunque las autoridades pidieron mantener las medidas de prevención.");
        Assert.Equal(candidate.Features.Count, new SpanishStylometryAnalyzer().ComputeFeatures(sample).Length);
    }

    private static void AssertClose(double expected, double actual, string what) =>
        Assert.True(Math.Abs(expected - actual) < 1e-9, $"{what}: Python {expected} vs C# {actual}");

    private static string FindRepoRoot()
    {
        // Ubicación del ensamblado de tests (no AppContext.BaseDirectory: algunos runners la cambian).
        var dir = new DirectoryInfo(Path.GetDirectoryName(typeof(RegisterRoutedEnsembleScorerTests).Assembly.Location)!);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "IAdetector.slnx")))
        {
            dir = dir.Parent;
        }

        return dir?.FullName ?? throw new InvalidOperationException("No se encontró la raíz del repo (IAdetector.slnx).");
    }
}
