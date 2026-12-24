using System.Text.Json.Serialization;

namespace IAdetector.Core.Domain;

/// <summary>
/// Resultado agregado de analizar un texto: veredicto final, probabilidad de IA,
/// confianza (qué tan de acuerdo están las señales entre sí) y el desglose por señal.
/// </summary>
/// <param name="RegisterRouting">
/// Mezcla del enrutado por registro que produjo <paramref name="AiProbability"/> (solo español, desde
/// v1.3.0); null en el resto. No se serializa cuando es null, así que la salida en inglés no cambia.
/// </param>
public sealed record DetectionResult(
    Verdict Verdict,
    double AiProbability,
    double Confidence,
    IReadOnlyList<SignalScore> Signals,
    ChunkInfo? ChunkInfo = null,
    TextLanguage DetectedLanguage = TextLanguage.Unknown,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] RegisterRouting? RegisterRouting = null);
