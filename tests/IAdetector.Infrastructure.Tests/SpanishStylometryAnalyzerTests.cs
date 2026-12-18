using System.Text.Json;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Signals;
using Xunit;

namespace IAdetector.Infrastructure.Tests;

public class SpanishStylometryAnalyzerTests
{
    private readonly SpanishStylometryAnalyzer _sut = new();

    /// <summary>
    /// Paridad con la réplica Python (scripts/calibration/es_stylometry.py), que es con la que
    /// se entrenó el modelo: mismos rasgos y misma probabilidad para cada texto del fixture
    /// (generado por make_stylometry_parity_fixture.py). Si se tocan las listas de palabras o
    /// el cálculo en un lado y no en el otro, este test falla.
    /// </summary>
    [Fact]
    public async Task Features_AndProbability_MatchPythonReplica()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(FixturePaths.File("es-stylometry-parity.json")));
        var cases = doc.RootElement.GetProperty("cases").EnumerateArray().ToList();
        Assert.True(cases.Count >= 10);

        foreach (var c in cases)
        {
            var sample = TextSample.Create(c.GetProperty("text").GetString()!);
            var expected = c.GetProperty("features").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            var actual = _sut.ComputeFeatures(sample);

            Assert.Equal(expected.Length, actual.Length);
            for (var i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-9,
                    $"Rasgo {i} distinto: Python {expected[i]} vs C# {actual[i]} en «{sample.Text[..Math.Min(40, sample.Text.Length)]}…»");
            }

            var score = await _sut.AnalyzeAsync(sample);
            Assert.Equal(c.GetProperty("hasData").GetBoolean(), score.HasData);
            if (score.HasData)
            {
                Assert.True(Math.Abs(c.GetProperty("probability").GetDouble() - score.NormalizedScore) < 1e-9);
            }
        }
    }

    [Fact]
    public async Task AnalyzeAsync_EnglishText_NoDataAndZeroWeight()
    {
        // Peso 0: la señal no debe mover ni la probabilidad ni la confianza en inglés.
        var sample = TextSample.Create(
            "The quick brown fox jumps over the lazy dog. It was a sunny day and the children were playing "
            + "in the park while their parents talked about the weather and the news of the week.");

        var score = await _sut.AnalyzeAsync(sample);

        Assert.False(score.HasData);
        Assert.Equal(0.0, score.Weight);
        Assert.Equal(0.5, score.NormalizedScore);
    }

    [Fact]
    public async Task AnalyzeAsync_ShortSpanishText_NoData()
    {
        var sample = TextSample.Create("El texto es muy corto y no alcanza el mínimo de palabras que necesita la señal.");

        var score = await _sut.AnalyzeAsync(sample);

        Assert.False(score.HasData);
        Assert.Equal(0.5, score.NormalizedScore);
    }

    [Fact]
    public async Task AnalyzeAsync_FormulaicText_ScoresAboveConversationalText()
    {
        // Ejemplos escritos para el test (no son muestras del corpus): uno con las fórmulas del
        // léxico de LLM y conectores al inicio de oración; otro coloquial, concreto y sin ellas.
        var formulaic = TextSample.Create(
            "La lectura es fundamental para el desarrollo integral de las personas. Además, fomenta la "
            + "creatividad y permite comprender diversos aspectos de la realidad. Asimismo, desempeña un "
            + "papel crucial en el ámbito educativo, ya que contribuye al bienestar emocional. Por otro lado, "
            + "es importante destacar que la lectura no solo enriquece el vocabulario, sino también la "
            + "capacidad crítica. En conclusión, promover la lectura es esencial para construir una "
            + "sociedad más justa, sostenible y preparada para los desafíos del futuro.");
        var conversational = TextSample.Create(
            "Mi abuela leía el periódico entero cada mañana, de la primera a la última página, con la radio "
            + "puesta. Yo no. A mí me costaba terminar un libro; me dormía a la tercera página. Fue en "
            + "quinto de secundaria, con una novela de Vargas Llosa que me prestó un primo, cuando por fin "
            + "me enganché. La leí en dos noches. Después vinieron otras, unas buenas y otras que dejé a "
            + "medias, y está bien así. Nadie me obligó, y creo que por eso se quedó la costumbre.");

        var a = await _sut.AnalyzeAsync(formulaic);
        var b = await _sut.AnalyzeAsync(conversational);

        Assert.True(a.HasData && b.HasData);
        Assert.True(a.NormalizedScore > b.NormalizedScore);
    }
}
