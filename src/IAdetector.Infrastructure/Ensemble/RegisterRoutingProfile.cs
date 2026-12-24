namespace IAdetector.Infrastructure.Ensemble;

/// <summary>
/// Forma de <c>RegisterRoutingEs.json</c>: el perfil de enrutado por registro del español adoptado en
/// v1.3.0 (fase noticias, variante «tres-clases mezcla-suave»). Lo escribe
/// <c>scripts/calibration/es_noticias_candidato.py</c> a partir del experimento
/// <c>es_noticias_experiment.py</c>; el test de paridad con la réplica Python lo vigila.
/// Los campos del JSON que no están aquí (estado, regla, C de cada ajuste) son documentación.
/// </summary>
/// <param name="Version">Identificador del juego de parámetros (no es la versión del paquete).</param>
/// <param name="Variant">Variante de la rejilla de la fase que se adoptó.</param>
/// <param name="Features">Nombres de los rasgos, en el orden de <c>SpanishStylometry.json</c>.</param>
/// <param name="Router">Enrutador multinomial de registro.</param>
/// <param name="InformalProfile">Perfil que puntúa el registro informal.</param>
public sealed record RegisterRoutingProfile(
    string Version,
    string Variant,
    IReadOnlyList<string> Features,
    RegisterRouterModel Router,
    InformalRegisterProfile InformalProfile)
{
    /// <summary>Nombre de la clase del enrutador cuya probabilidad es el peso del perfil informal.</summary>
    public const string InformalClass = "informal";

    /// <summary>
    /// Comprueba que el perfil es coherente consigo mismo y con la estilometría instalada: mismos
    /// rasgos, en el mismo orden. Si se reentrena <c>SpanishStylometry.json</c> sin regenerar este
    /// perfil, el enrutador leería rasgos desalineados en silencio; aquí falla al arrancar.
    /// </summary>
    public void Validate(IReadOnlyList<string> stylometryFeatures)
    {
        var n = Features.Count;
        if (!Features.SequenceEqual(stylometryFeatures, StringComparer.Ordinal))
        {
            throw new InvalidOperationException(
                "RegisterRoutingEs.json no corresponde a SpanishStylometry.json: los rasgos difieren en nombre u orden.");
        }

        if (Router.Mean.Count != n || Router.Scale.Count != n || Router.Coef.Count != Router.Classes.Count
            || Router.Coef.Any(c => c.Count != n) || Router.Intercept.Count != Router.Classes.Count
            || !Router.Classes.Contains(InformalClass))
        {
            throw new InvalidOperationException("RegisterRoutingEs.json incoherente: el enrutador no tiene el tamaño de los rasgos.");
        }

        var st = InformalProfile.Stylometry;
        if (st.Mean.Count != n || st.Scale.Count != n || st.Coef.Count != n)
        {
            throw new InvalidOperationException("RegisterRoutingEs.json incoherente: la estilometría informal no tiene el tamaño de los rasgos.");
        }
    }
}

/// <summary>
/// Regresión logística multinomial sobre los rasgos estandarizados:
/// <c>softmax(Intercept + Coef · (x − Mean) / Scale)</c>, una fila de <c>Coef</c> por clase.
/// </summary>
public sealed record RegisterRouterModel(
    IReadOnlyList<string> Classes,
    IReadOnlyList<double> Mean,
    IReadOnlyList<double> Scale,
    IReadOnlyList<IReadOnlyList<double>> Coef,
    IReadOnlyList<double> Intercept);

/// <summary>
/// Perfil del registro informal: una estilometría propia (mismos rasgos, otros coeficientes) y un
/// ensemble propio con la misma forma que <see cref="EnsembleWeightsData"/>.
/// </summary>
public sealed record InformalRegisterProfile(LinearStylometryModel Stylometry, EnsembleWeightsData Ensemble);

/// <summary>Regresión logística binaria sobre los rasgos estandarizados.</summary>
public sealed record LinearStylometryModel(
    IReadOnlyList<double> Mean,
    IReadOnlyList<double> Scale,
    IReadOnlyList<double> Coef,
    double Intercept);
