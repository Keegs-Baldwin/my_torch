#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "nn/Network.hpp"


struct HyperParams {
    std::vector<std::size_t> hiddenLayers;
    ActivationType activation = ActivationType::ReLU;
    std::size_t batchSize = 32;
    double learningRate = 0.001;
    double dropout = 0.0;
    OptimizerConfig optimizer;
};

Network buildNetwork(
    const HyperParams& params,
    const Network& base,
    unsigned int seed
);

std::string formatHiddenLayers(const HyperParams& params);
