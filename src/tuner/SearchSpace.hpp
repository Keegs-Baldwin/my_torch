#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include "tuner/HyperParams.hpp"

struct Range {
    double min;
    double max;
};

// Every value the tuner may try. Change them here to search somewhere else.
struct SearchSpace {
    std::vector<std::size_t> layerSizes = {64, 128, 256, 512, 768};
    int minHiddenLayers = 1;
    int maxHiddenLayers = 3;
    std::vector<ActivationType> activations = {
        ActivationType::ReLU,
        ActivationType::Tanh,
        ActivationType::Sigmoid
    };
    std::vector<std::size_t> batchSizes = {16, 32, 64, 128};
    std::vector<OptimizerType> optimizers = {OptimizerType::Adam};

    // SGD needs a much larger learning rate than Adam, so each has its own range.
    Range adamLearningRate = {1e-4, 5e-3};
    Range adamBeta1 = {0.8, 0.95};
    std::vector<double> adamBeta2 = {0.99, 0.999, 0.9999};

    Range sgdLearningRate = {1e-3, 0.05};
    std::vector<double> sgdMomentum = {0.0, 0.5, 0.9, 0.95};

    double weightDecayChance = 0.75;
    Range weightDecay = {1e-3, 0.1};
    std::vector<double> dropouts = {0.0, 0.1, 0.2, 0.3};

    HyperParams sample(std::mt19937& rng) const;
};
