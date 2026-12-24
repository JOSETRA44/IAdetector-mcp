using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using IAdetector.Infrastructure.Serialization;

namespace IAdetector.Infrastructure.Ensemble;

/// <summary>
/// Acceso a los perfiles de calibración embebidos (inglés, español y enrutado por registro del
/// español) y a su huella de versión. La huella — calculada sobre TODOS ellos — la usa la caché de
/// resultados: si se republica cualquier calibración, todas las entradas anteriores dejan de
/// coincidir automáticamente en vez de devolver veredictos calculados con pesos viejos.
/// </summary>
public static class EnsembleWeightsResource
{
    private const string EnglishResourceName = "IAdetector.Infrastructure.Ensemble.EnsembleWeights.json";
    private const string SpanishResourceName = "IAdetector.Infrastructure.Ensemble.EnsembleWeightsEs.json";

    // Sin punto antes de «Es»: un sufijo «.es.json» haría que MSBuild lo tratara como recurso de
    // cultura y lo compilara a un ensamblado satélite en vez de embeberlo aquí.
    private const string SpanishRegisterRoutingResourceName = "IAdetector.Infrastructure.Ensemble.RegisterRoutingEs.json";

    private static readonly Lazy<string> LazyVersion = new(ComputeVersion, isThreadSafe: true);

    /// <summary>
    /// Primeros 16 hex del SHA-256 combinado de ambos perfiles, del modelo estilométrico en
    /// español (señal es-stylometry) y del perfil de enrutado por registro: identifica la
    /// calibración vigente.
    /// </summary>
    public static string Version => LazyVersion.Value;

    /// <summary>Perfil calibrado sobre HC3 (inglés).</summary>
    public static EnsembleWeightsData Load() => LoadResource(EnglishResourceName);

    /// <summary>Perfil calibrado sobre el corpus en español de la Fase 3.2 (ver docs/SPANISH.md).</summary>
    public static EnsembleWeightsData LoadSpanish() => LoadResource(SpanishResourceName);

    /// <summary>
    /// Enrutador de registro y perfil informal del español (v1.3.0, fase noticias; ver
    /// <see cref="RegisterRoutedEnsembleScorer"/> y docs/SPANISH.md).
    /// </summary>
    public static RegisterRoutingProfile LoadSpanishRegisterRouting()
    {
        using var stream = OpenStream(SpanishRegisterRoutingResourceName);
        return JsonSerializer.Deserialize(stream, IAdetectorJsonContext.Default.RegisterRoutingProfile)
            ?? throw new InvalidOperationException($"{SpanishRegisterRoutingResourceName} embebido vacío o inválido.");
    }

    private static EnsembleWeightsData LoadResource(string resourceName)
    {
        using var stream = OpenStream(resourceName);
        return JsonSerializer.Deserialize(stream, IAdetectorJsonContext.Default.EnsembleWeightsData)
            ?? throw new InvalidOperationException($"{resourceName} embebido vacío o inválido.");
    }

    private static Stream OpenStream(string resourceName) =>
        Assembly.GetExecutingAssembly().GetManifestResourceStream(resourceName)
            ?? throw new InvalidOperationException($"No se encontró el recurso embebido '{resourceName}'.");

    private static string ComputeVersion()
    {
        using var english = OpenStream(EnglishResourceName);
        using var spanish = OpenStream(SpanishResourceName);
        using var stylometry = Signals.SpanishStylometryAnalyzer.OpenResource();
        using var routing = OpenStream(SpanishRegisterRoutingResourceName);
        using var combined = new MemoryStream();
        english.CopyTo(combined);
        spanish.CopyTo(combined);
        stylometry.CopyTo(combined);
        routing.CopyTo(combined);
        return Convert.ToHexString(SHA256.HashData(combined.ToArray()))[..16].ToLowerInvariant();
    }
}
