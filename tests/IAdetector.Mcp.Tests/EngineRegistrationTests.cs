using IAdetector.Core.Abstractions;
using IAdetector.Infrastructure.DependencyInjection;
using IAdetector.Infrastructure.Ensemble;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace IAdetector.Mcp.Tests;

/// <summary>
/// El motor que sirven la CLI y el servidor MCP es el de v1.3.0: si alguien vuelve a registrar
/// el ensemble sin enrutado por registro, el español deja de usar el perfil adoptado sin que
/// ningún otro test lo note.
/// </summary>
public class EngineRegistrationTests
{
    [Fact]
    public void Infrastructure_RegistersRegisterRoutedEnsembleScorer()
    {
        using var provider = new ServiceCollection().AddIAdetectorInfrastructure().BuildServiceProvider();

        var scorer = provider.GetRequiredService<IEnsembleScorer>();

        Assert.IsType<RegisterRoutedEnsembleScorer>(scorer);
        Assert.Same(scorer, provider.GetRequiredService<IEnsembleScorer>());
    }
}
