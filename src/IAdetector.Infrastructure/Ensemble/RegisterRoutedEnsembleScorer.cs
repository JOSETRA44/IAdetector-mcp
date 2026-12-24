using IAdetector.Core.Abstractions;
using IAdetector.Core.Domain;
using IAdetector.Infrastructure.Signals;

namespace IAdetector.Infrastructure.Ensemble;

/// <summary>
/// Ensemble del motor desde v1.3.0: para texto en español, mezcla dos perfiles según el registro del
/// texto (fase noticias, variante «tres-clases mezcla-suave», ver docs/SPANISH.md).
/// <list type="number">
/// <item>Un enrutador multinomial {formal-otro, noticias, informal} sobre los mismos rasgos de
/// <see cref="SpanishStylometryAnalyzer"/> da <c>s = P(informal | texto)</c>.</item>
/// <item>El perfil formal es el de producción tal cual (<see cref="CalibratedEnsembleScorer"/>:
/// <c>EnsembleWeightsEs.json</c> + <c>SpanishStylometry.json</c>, sin cambios). El perfil informal
/// tiene estilometría y ensemble propios, entrenados con humanizado e informal.</item>
/// <item>Probabilidad final: <c>p = (1 − s)·P_formal + s·P_informal</c>.</item>
/// </list>
/// Fuera del español, o sin ninguna señal con datos, devuelve el resultado de producción sin tocar,
/// así que el inglés no cambia. La confianza (acuerdo entre señales) es la de producción: no depende
/// del perfil. En español el resultado lleva además <see cref="DetectionResult.RegisterRouting"/>: s,
/// P_formal, P_informal y la estilometría informal usada, que <see cref="DetectionExplainer"/> desglosa.
/// <para>
/// Los parámetros viajan en <c>RegisterRoutingEs.json</c>; el contrato con la réplica Python
/// (<c>scripts/calibration/es_noticias_candidato.py</c>) lo vigila el test de paridad.
/// </para>
/// </summary>
public sealed class RegisterRoutedEnsembleScorer : IEnsembleScorer
{
    private readonly RegisterRoutingProfile _profile;
    private readonly IEnsembleScorer _production;
    private readonly SpanishStylometryAnalyzer _stylometry;
    private readonly int _informalClass;

    /// <summary>Motor instalado: producción embebida + perfil de enrutado embebido.</summary>
    public RegisterRoutedEnsembleScorer()
        : this(new CalibratedEnsembleScorer(), new SpanishStylometryAnalyzer(), EnsembleWeightsResource.LoadSpanishRegisterRouting())
    {
    }

    /// <param name="production">Perfil formal (y único fuera del español).</param>
    /// <param name="stylometry">Calcula los rasgos que leen el enrutador y la estilometría informal.</param>
    /// <param name="profile">Enrutador y perfil informal; se valida contra los rasgos de <paramref name="stylometry"/>.</param>
    public RegisterRoutedEnsembleScorer(IEnsembleScorer production, SpanishStylometryAnalyzer stylometry, RegisterRoutingProfile profile)
    {
        ArgumentNullException.ThrowIfNull(production);
        ArgumentNullException.ThrowIfNull(stylometry);
        ArgumentNullException.ThrowIfNull(profile);
        profile.Validate(stylometry.FeatureNames);
        _production = production;
        _stylometry = stylometry;
        _profile = profile;
        _informalClass = profile.Router.Classes.ToList().IndexOf(RegisterRoutingProfile.InformalClass);
    }

    public DetectionResult Combine(TextSample sample, IReadOnlyList<SignalScore> scores, ChunkInfo? chunkInfo = null)
    {
        var production = _production.Combine(sample, scores, chunkInfo);
        if (LanguageDetector.Detect(sample) != TextLanguage.Spanish || scores.Count == 0 || scores.All(s => !s.HasData))
        {
            return production;
        }

        // Los rasgos se calculan sobre el texto completo, también cuando el caso de uso lo fragmentó
        // (> 2 500 palabras): el enrutador se entrenó con textos enteros, mucho más cortos. Ese caso
        // queda fuera de lo medido (docs/SPANISH.md).
        var features = _stylometry.ComputeFeatures(sample);
        var s = RouterInformal(features);
        var informalStylometry = InformalStylometryOrDefault(scores, features);
        var informal = InformalProbability(scores, informalStylometry);
        var p = ((1 - s) * production.AiProbability) + (s * informal);

        // La mezcla viaja con el resultado tal como se calculó, para que explain_detection pueda
        // desglosarla sin recalcular nada (y sin acceso al texto): son los mismos valores de arriba.
        var routing = new RegisterRouting(s, production.AiProbability, informal, informalStylometry);
        return production with { AiProbability = p, Verdict = EnsembleMath.DetermineVerdict(p), RegisterRouting = routing };
    }

    /// <summary>
    /// Peso del perfil informal: <c>s = softmax(intercept + coef · z)[informal]</c> con
    /// <c>z = (x − media) / escala</c>.
    /// </summary>
    public double RouterInformal(double[] features)
    {
        ArgumentNullException.ThrowIfNull(features);
        var router = _profile.Router;
        var logits = new double[router.Classes.Count];
        for (var k = 0; k < logits.Length; k++)
        {
            var z = router.Intercept[k];
            for (var i = 0; i < features.Length; i++)
            {
                z += router.Coef[k][i] * ((features[i] - router.Mean[i]) / router.Scale[i]);
            }

            logits[k] = z;
        }

        var max = logits.Max();
        var sum = logits.Sum(l => Math.Exp(l - max));
        return Math.Exp(logits[_informalClass] - max) / sum;
    }

    /// <summary>Probabilidad de la estilometría del perfil informal (la análoga a la señal es-stylometry).</summary>
    public double InformalStylometry(double[] features)
    {
        ArgumentNullException.ThrowIfNull(features);
        var st = _profile.InformalProfile.Stylometry;
        var z = st.Intercept;
        for (var i = 0; i < features.Length; i++)
        {
            z += st.Coef[i] * ((features[i] - st.Mean[i]) / st.Scale[i]);
        }

        return Sigmoid(z);
    }

    /// <summary>
    /// P_informal: el ensemble informal sobre las señales base y la estilometría informal en lugar de
    /// la de producción. Si la señal es-stylometry no tiene datos (texto por debajo de su mínimo de
    /// palabras), su valor es el 0,5 convencional, igual que en producción y en la réplica Python.
    /// </summary>
    public double InformalProbability(IReadOnlyList<SignalScore> scores, double[] features)
    {
        ArgumentNullException.ThrowIfNull(scores);
        return InformalProbability(scores, InformalStylometryOrDefault(scores, features));
    }

    /// <summary>
    /// Valor que el perfil informal usa en el término de es-stylometry: su estilometría propia si la
    /// señal tiene datos, el 0,5 convencional si no, y <see langword="null"/> si la señal no está.
    /// </summary>
    private double? InformalStylometryOrDefault(IReadOnlyList<SignalScore> scores, double[] features)
    {
        var style = scores.FirstOrDefault(x => x.Name == SpanishStylometryAnalyzer.SignalName);
        return style is null ? null : style.HasData ? InformalStylometry(features) : 0.5;
    }

    /// <summary>
    /// P_informal con la estilometría informal ya calculada. Si es <see langword="null"/> (la lista de
    /// señales no trae es-stylometry), ese término no suma, como hace producción con una señal ausente.
    /// </summary>
    public double InformalProbability(IReadOnlyList<SignalScore> scores, double? informalStylometry)
    {
        ArgumentNullException.ThrowIfNull(scores);
        var ensemble = _profile.InformalProfile.Ensemble;
        var z = ensemble.Intercept;
        foreach (var score in scores)
        {
            if (score.Name != SpanishStylometryAnalyzer.SignalName && ensemble.Weights.TryGetValue(score.Name, out var weight))
            {
                z += weight * score.NormalizedScore;
            }
        }

        if (informalStylometry is { } style && ensemble.Weights.TryGetValue(SpanishStylometryAnalyzer.SignalName, out var styleWeight))
        {
            z += styleWeight * style;
        }

        return Sigmoid(z);
    }

    private static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-z));
}
