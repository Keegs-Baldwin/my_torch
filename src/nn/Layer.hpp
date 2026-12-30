#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include "nn/Activation.hpp"
#include "nn/Loss.hpp"
#include "nn/Optimizer.hpp"

enum class LayerType {
    Input,
    Hidden,
    Output
};

class Layer {
public:
    Layer(
        std::size_t inSize,
        std::size_t outSize,
        LayerType type,
        ActivationType activation,
        LossType loss = LossType::MeanSquaredError
    );

    Layer(
        std::size_t inSize,
        std::size_t outSize,
        std::vector<double> weights,
        std::vector<double> biases,
        LayerType type,
        ActivationType activation,
        LossType loss = LossType::MeanSquaredError
    );

    // Forward propagation
    void forward(const std::vector<double>& previousOutputs);
    // Same result, but only reads the inputs listed in `active` (the non-zero ones)
    void forward(
        const std::vector<double>& previousOutputs,
        const std::vector<std::size_t>& active
    );

    void applyDropout(double rate, std::mt19937& rng);

    // Calculate deltas during backpropagation
    void calculateDeltas(
        const Layer* nextLayer,
        const std::vector<double>& targets = {}
    );

    // Accumulate gradients for mini-batch SGD
    void accumulateGradients(const std::vector<double>& previousOutputs);
    // Same result, but only reads the inputs listed in `active` (the non-zero ones)
    void accumulateGradients(
        const std::vector<double>& previousOutputs,
        const std::vector<std::size_t>& active
    );

    // Apply accumulated mini-batch gradients and reset accumulators.
    // timestep = number of batches applied so far, starting at 1 (Adam bias correction)
    void applyGradients(
        const OptimizerConfig& opt,
        double lr,
        std::size_t timestep,
        std::size_t batchSize
    );

    double* weightRow(std::size_t rowIdx)
    {
        return &this->weights[rowIdx * this->inSize];
    }

    const double* weightRow(std::size_t rowIdx) const
    {
        return &this->weights[rowIdx * this->inSize];
    }

    std::size_t inSize = 0;
    std::size_t outSize = 0;

    std::vector<double> weights;
    std::vector<double> biases;
    std::vector<double> weightGrads;
    std::vector<double> biasGrads;
    std::vector<double> firstMoment;
    std::vector<double> biasFirstMoment;
    std::vector<double> secondMoment;
    std::vector<double> biasSecondMoment;
    std::vector<double> z;
    std::vector<double> outputs;
    std::vector<double> dropoutMask;
    std::vector<double> deltas;

    LayerType type = LayerType::Hidden;
    ActivationType activation = ActivationType::Sigmoid;
    LossType loss = LossType::MeanSquaredError;
};
