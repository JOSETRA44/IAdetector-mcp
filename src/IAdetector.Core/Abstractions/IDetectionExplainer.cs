using IAdetector.Core.Domain;

namespace IAdetector.Core.Abstractions;

/// <summary>
/// Convierte un <see cref="DetectionResult"/> en una <see cref="DetectionExplanation"/>
/// accionable: contribuciones reales al resultado, comparación con los rangos humanos de
/// referencia y guía de reescritura por señal. Lo implementa Infrastructure porque
/// necesita los coeficientes calibrados y los rangos de referencia del corpus.
/// </summary>
public interface IDetectionExplainer
{
    /// <param name="result">Detección a explicar.</param>
    /// <param name="wordCount">
    /// Palabras del texto analizado, si se conocen. Permite avisar cuando el texto es tan
    /// corto que el veredicto es menos fiable (medido en español, docs/SPANISH.md).
    /// </param>
    DetectionExplanation Explain(DetectionResult result, int? wordCount = null);
}
