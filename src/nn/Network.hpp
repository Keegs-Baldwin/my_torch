#pragma once

#include <cstddef>
#include <functional>
#include <random>
#include <vector>

#include "nn/Layer.hpp"

class Network {
public:
    Network(
        const std::vector<std::size_t>& sizes,
        ActivationType hidden,
        ActivationType output,
        LossType loss = LossType::CategoricalCrossEntropy,
        double learningRate = 0.01,
        int epochs = 20,
        std::size_t batchSize = 32,
        double decayRate = 1.0,
        OptimizerConfig optimizer = {},
        unsigned int seed = std::random_device{}()
    );
    Network(
        std::vector<Layer> layers,
        LossType loss,
        double learningRate = 0.01,
        int epochs = 20,
        std::size_t batchSize = 32,
        double decayRate = 1.0,
        OptimizerConfig optimizer = {}
    );

    std::vector<double> predict(const std::vector<double>& inputs);

    using SampleProvider = std::function<void(
        std::size_t index,
        std::vector<double>& inputs,
        std::vector<double>& targets
    )>;
    using ProgressCallback = std::function<void(
        std::size_t done,
        std::size_t total,
        double avgLoss
    )>;

    // Runs one shuffled mini-batch epoch and returns the average loss.
    // Samples are fetched lazily through `provider`, so callers never have
    // to hold the whole encoded dataset in memory.
    double trainEpoch(
        std::size_t sampleCount,
        const SampleProvider& provider,
        int epoch,
        const ProgressCallback& onProgress = nullptr
    );
    double trainEpoch(
        const std::vector<std::vector<double>>& inputs,
        const std::vector<std::vector<double>>& targets,
        int epoch,
        const ProgressCallback& onProgress = nullptr
    );
    double accumulate(
        const std::vector<double>& inputs,
        const std::vector<double>& targets
    );

    // Average loss over a dataset, without touching the weights.
    double evaluateLoss(std::size_t sampleCount, const SampleProvider& provider);

    const std::vector<Layer>& getLayers() const { return this->layers; }
    LossType getLoss() const { return this->loss; }
    double getLearningRate() const { return this->learningRate; }
    double getLearningRateAt(int epoch) const;
    double getDecayRate() const { return this->decayRate; }
    const OptimizerConfig& getOptimizer() const { return this->optimizer; }
    int getEpochs() const { return this->epochs; }
    std::size_t getBatchSize() const { return this->batchSize; }
    int getPatience() const { return this->patience; }
    void setPatience(int patience);
    double getValSplit() const { return this->valSplit; }
    void setValSplit(double valSplit);
    double getDropout() const { return this->dropout; }
    void setDropout(double dropout);

    std::size_t getInputSize() const { return this->layers.front().outSize; }
    std::size_t getOutputSize() const { return this->layers.back().outSize; }

private:
    std::vector<Layer> layers;
    std::vector<std::size_t> activeInputs; // non-zero inputs of the last predict()
    LossType loss = LossType::CategoricalCrossEntropy;
    double learningRate = 0.01;
    int epochs = 20;
    std::size_t batchSize = 32;
    double decayRate = 1.0;
    OptimizerConfig optimizer;
    int patience = 0;
    double valSplit = 0.1;
    double dropout = 0.0;
    std::size_t timestep = 0; // batches applied so far (Adam bias correction)
    std::mt19937 rng{std::random_device{}()};
};
