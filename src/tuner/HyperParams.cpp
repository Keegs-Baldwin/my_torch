#include "tuner/HyperParams.hpp"

Network buildNetwork(
    const HyperParams& params,
    const Network& base,
    unsigned int seed
)
{
    std::vector<std::size_t> sizes = {base.getInputSize()};
    sizes.insert(sizes.end(), params.hiddenLayers.begin(), params.hiddenLayers.end());
    sizes.push_back(base.getOutputSize());

    Network network(
        sizes,
        params.activation,
        base.getLayers().back().activation,
        base.getLoss(),
        params.learningRate,
        base.getEpochs(),
        params.batchSize,
        base.getDecayRate(),
        params.optimizer,
        seed
    );
    network.setPatience(base.getPatience());
    network.setValSplit(base.getValSplit());
    network.setDropout(params.dropout);
    return network;
}

std::string formatHiddenLayers(const HyperParams& params)
{
    std::string text;

    for (const std::size_t size : params.hiddenLayers) {
        text += (text.empty() ? "" : "-") + std::to_string(size);
    }
    return text;
}
