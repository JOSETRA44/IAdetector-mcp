namespace IAdetector.Core.Domain;

/// <summary>
/// Mezcla que aplicó el enrutado por registro del español (v1.3.0, docs/SPANISH.md) para llegar a la
/// probabilidad del resultado: <c>AiProbability = (1 − InformalWeight)·FormalProbability +
/// InformalWeight·InformalProbability</c>. La rellena el motor con los mismos valores que usó en el
/// cálculo; no es una reconstrucción posterior. Solo existe en resultados en español con alguna señal
/// con datos; fuera de ahí es <see langword="null"/>.
/// </summary>
/// <param name="InformalWeight">s = P(informal | texto) según el enrutador de registro, 0..1.</param>
/// <param name="FormalProbability">P del perfil formal (el de producción de la v1.2.0).</param>
/// <param name="InformalProbability">P del perfil informal.</param>
/// <param name="InformalStylometry">
/// Valor que el perfil informal usó en lugar de la puntuación de <c>es-stylometry</c> (su estilometría
/// propia sobre los mismos rasgos; 0,5 si esa señal no tenía datos), o <see langword="null"/> si la
/// lista de señales no traía <c>es-stylometry</c>.
/// </param>
public sealed record RegisterRouting(
    double InformalWeight,
    double FormalProbability,
    double InformalProbability,
    double? InformalStylometry);
