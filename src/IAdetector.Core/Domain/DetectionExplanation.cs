using System.Text.Json.Serialization;

namespace IAdetector.Core.Domain;

/// <summary>
/// Rango típico de la puntuación normalizada de una señal en texto humano de referencia
/// (percentiles 10, 50 y 90 del corpus de calibración, solo sobre muestras en las que la
/// señal midió de verdad). Es una referencia de ese corpus, no una verdad universal.
/// </summary>
public sealed record HumanRange(double P10, double Median, double P90, int Samples);

/// <summary>Estados posibles de una señal en una <see cref="SignalDiagnostic"/>.</summary>
public static class SignalStatus
{
    /// <summary>La señal no pudo medir el texto (HasData = false).</summary>
    public const string NoData = "sin_datos";

    /// <summary>La puntuación cae entre los percentiles 10 y 90 humanos.</summary>
    public const string InHumanRange = "en_rango_humano";

    /// <summary>La puntuación supera el percentil 90 humano: más «de IA» que el 90% del texto humano de referencia.</summary>
    public const string AboveHumanRange = "mas_ia_que_el_rango_humano";

    /// <summary>La puntuación queda bajo el percentil 10 humano: aún más «humana» que lo típico.</summary>
    public const string BelowHumanRange = "mas_humano_que_lo_tipico";

    /// <summary>No hay rango de referencia calculado para esta señal.</summary>
    public const string NoReference = "sin_referencia";
}

/// <summary>
/// Diagnóstico accionable de una señal: qué midió, cuánto empuja el resultado final
/// (contribución al logit del ensemble calibrado), dónde cae frente al rango humano de
/// referencia y qué hacer si está fuera de rango. Es la base del bucle de reescritura:
/// un agente puede ordenar las señales por contribución y atacar primero la que más
/// empuja, en vez de reescribir a ciegas.
/// </summary>
/// <param name="Coefficient">Coeficiente calibrado de la señal (β), o null si el ensemble no la conoce.</param>
/// <param name="LogitContribution">β × puntuación normalizada: cuánto suma esta señal al logit (antes de la sigmoide). Null si no hay coeficiente.</param>
/// <param name="Reference">Rango humano de referencia de la puntuación normalizada, o null si no se calculó.</param>
/// <param name="Recommendation">Qué hacer con esta señal; vacío si está en rango o sin referencia.</param>
/// <param name="MixedLogitContribution">
/// Solo en español con enrutado por registro: <c>(1 − s)·contribución formal + s·contribución
/// informal</c>, con s el peso del enrutador. Es lo que ordena las acciones priorizadas en ese caso.
/// Es un criterio de orden, no una descomposición exacta de la probabilidad (esa está en
/// <see cref="DetectionExplanation.RegisterRouting"/>). En ese caso <paramref name="Coefficient"/> y
/// <paramref name="LogitContribution"/> son los del perfil formal. Null (y ausente del JSON) en el resto.
/// </param>
public sealed record SignalDiagnostic(
    string Name,
    bool HasData,
    double RawValue,
    double NormalizedScore,
    double? Coefficient,
    double? LogitContribution,
    HumanRange? Reference,
    string Status,
    string Recommendation,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? MixedLogitContribution = null);

/// <summary>Contribución de una señal al logit de un perfil del enrutado por registro.</summary>
/// <param name="Score">Valor que el perfil usó: la puntuación normalizada de la señal o, para
/// <c>es-stylometry</c> en el perfil informal, la estilometría informal.</param>
/// <param name="Coefficient">Coeficiente de la señal en ese perfil.</param>
/// <param name="LogitContribution"><paramref name="Coefficient"/> × <paramref name="Score"/>.</param>
public sealed record ProfileSignalContribution(string Name, double Score, double Coefficient, double LogitContribution);

/// <summary>
/// Un perfil del enrutado por registro, desglosado: <c>Logit = Intercept + Σ Signals.LogitContribution</c>,
/// <c>Probability = sigmoid(Logit)</c> y <c>WeightedProbability = Weight × Probability</c>, lo que este
/// perfil aporta a la probabilidad final.
/// </summary>
/// <param name="Profile">«formal» o «informal».</param>
/// <param name="Weight">Peso del perfil en la mezcla: 1 − s para el formal, s para el informal.</param>
/// <param name="Probability">P del perfil tal como la calculó el motor.</param>
public sealed record RegisterProfileExplanation(
    string Profile,
    double Weight,
    double Intercept,
    double Logit,
    double Probability,
    double WeightedProbability,
    IReadOnlyList<ProfileSignalContribution> Signals);

/// <summary>
/// La mezcla que el motor aplicó a un texto en español (v1.3.0): peso del enrutador y desglose de
/// cada perfil, de forma que <c>AiProbability = Formal.WeightedProbability +
/// Informal.WeightedProbability</c> reproduce la probabilidad devuelta.
/// </summary>
/// <param name="InformalWeight">s = P(informal | texto) según el enrutador de registro.</param>
/// <param name="AiProbability">(1 − s)·P_formal + s·P_informal: la probabilidad final del resultado.</param>
/// <param name="Summary">Resumen legible de la mezcla con sus números.</param>
public sealed record RegisterRoutingExplanation(
    double InformalWeight,
    RegisterProfileExplanation Formal,
    RegisterProfileExplanation Informal,
    double AiProbability,
    string Summary);

/// <summary>
/// Explicación completa y prescriptiva de una detección: el resultado, el diagnóstico por
/// señal y las acciones priorizadas (las señales fuera del rango humano ordenadas por su
/// contribución al logit, de mayor a menor).
/// </summary>
/// <param name="RegisterRouting">
/// Solo en español con enrutado por registro (v1.3.0): la mezcla aplicada, que reconcilia con
/// <paramref name="AiProbability"/>. Null (y ausente del JSON) en el resto.
/// </param>
public sealed record DetectionExplanation(
    Verdict Verdict,
    double AiProbability,
    double Confidence,
    int SignalsWithData,
    int SignalsTotal,
    IReadOnlyList<SignalDiagnostic> Signals,
    IReadOnlyList<string> PrioritizedActions,
    TextLanguage Language,
    IReadOnlyList<string> Warnings,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] RegisterRoutingExplanation? RegisterRouting = null);
