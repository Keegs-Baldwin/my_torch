#include "nn/Network.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

Network::Network(
    const std::vector<std::size_t>& sizes,
    ActivationType hidden,
    ActivationType output,
    LossType loss,
    double learningRate,
    int epochs,
    std::size_t batchSize,
    double decayRate,
    OptimizerConfig optimizer,
    unsigned int seed
)
    : loss(loss),
      learningRate(learningRate),
      epochs(epochs),
      batchSize(batchSize > 0 ? batchSize : 1),
      decayRate(decayRate),
      optimizer(optimizer),
      rng(seed)
{
    if (sizes.size() < 2) {
        throw std::invalid_argument(
            "Network needs at least an input and an output layer"
        );
    }

    this->layers.emplace_back(
        0,
        sizes[0],
        LayerType::Input,
        ActivationType::Linear,
        loss
    );

    for (std::size_t l = 1; l < sizes.size(); ++l) {
        const std::size_t inSize = sizes[l - 1];
        const std::size_t outSize = sizes[l];
        const bool isOutput = l == sizes.size() - 1;
        const ActivationType act = isOutput ? output : hidden;


        const double scale = (act == ActivationType::ReLU) ? 2.0 : 1.0;
        const double limit = std::sqrt(scale / static_cast<double>(inSize));
        std::uniform_real_distribution<double> dist(-limit, limit);

        std::vector<double> weights(outSize * inSize);
        for (double& weight : weights) {
            weight = dist(this->rng);
        }

        std::vector<double> biases(outSize, 0.0);

        this->layers.emplace_back(
            inSize,
            outSize,
            std::move(weights),
            std::move(biases),
            isOutput ? LayerType::Output : LayerType::Hidden,
            act,
            loss
        );
    }
}

Network::Network(
    std::vector<Layer> layers,
    LossType loss,
    double learningRate,
    int epochs,
    std::size_t batchSize,
    double decayRate,
    OptimizerConfig optimizer
)
    : layers(std::move(layers)),
      loss(loss),
      learningRate(learningRate),
      epochs(epochs),
      batchSize(batchSize > 0 ? batchSize : 1),
      decayRate(decayRate),
      optimizer(optimizer)
{
    if (this->layers.size() < 2) {
        throw std::invalid_argument(
            "Network needs at least an input and an output layer"
        );
    }

    for (std::size_t l = 1; l < this->layers.size(); ++l) {
        if (this->layers[l].inSize != this->layers[l - 1].outSize) {
            throw std::invalid_argument(
                "Layer inSize must match previous layer outSize"
            );
        }
    }
}

std::vector<double> Network::predict(const std::vector<double>& inputs)
{
    Layer& inputLayer = this->layers.front();

    if (inputs.size() != inputLayer.outSize) {
        throw std::invalid_argument(
            "Input size must match input layer size"
        );
    }

    inputLayer.outputs = inputs;

    // Boards are mostly zeros, so the first layer only reads the non-zero inputs.
    this->activeInputs.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i] != 0.0) {
            this->activeInputs.push_back(i);
        }
    }
    this->layers[1].forward(inputs, this->activeInputs);

    for (std::size_t l = 2; l < this->layers.size(); ++l) {
        this->layers[l].forward(this->layers[l - 1].outputs);
    }

    return this->layers.back().outputs;
}

double Network::getLearningRateAt(int epoch) const
{
    return this->learningRate * std::pow(this->decayRate, epoch);
}

double Network::trainEpoch(
    std::size_t sampleCount,
    const SampleProvider& provider,
    int epoch,
    const ProgressCallback& onProgress
)
{
    if (sampleCount == 0) {
        throw std::invalid_argument("Cannot train on an empty dataset");
    }

    std::vector<std::size_t> indices(sampleCount);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), this->rng);

    const double lr = this->getLearningRateAt(epoch);
    std::vector<double> inputs;
    std::vector<double> targets;
    double totalLoss = 0.0;
    std::size_t currentBatch = 0;

    for (std::size_t i = 0; i < sampleCount; ++i) {
        provider(indices[i], inputs, targets);
        totalLoss += this->accumulate(inputs, targets);
        ++currentBatch;

        const bool last = i + 1 == sampleCount;
        if (currentBatch == this->batchSize || last) {
            ++this->timestep;
            for (std::size_t l = 1; l < this->layers.size(); ++l) {
                this->layers[l].applyGradients(
                    this->optimizer, lr, this->timestep, currentBatch
                );
            }
            currentBatch = 0;
        }

        if (onProgress && ((i + 1) % 1000 == 0 || last)) {
            onProgress(i + 1, sampleCount, totalLoss / static_cast<double>(i + 1));
        }
    }

    return totalLoss / static_cast<double>(sampleCount);
}

double Network::trainEpoch(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    int epoch,
    const ProgressCallback& onProgress
)
{
    if (inputs.size() != targets.size()) {
        throw std::invalid_argument("Inputs and targets must match in size");
    }
    return this->trainEpoch(
        inputs.size(),
        [&](std::size_t idx, std::vector<double>& in, std::vector<double>& tgt) {
            in = inputs[idx];
            tgt = targets[idx];
        },
        epoch,
        onProgress
    );
}

double Network::accumulate(
    const std::vector<double>& inputs,
    const std::vector<double>& targets
)
{
    if (this->dropout <= 0.0) {
        const std::vector<double> outputs = this->predict(inputs);
        const double error = calculateLoss(outputs, targets, this->loss);

        this->layers.back().calculateDeltas(nullptr, targets);

        for (std::size_t l = this->layers.size() - 1; l-- > 1;) {
            this->layers[l].calculateDeltas(&this->layers[l + 1]);
        }

        this->layers[1].accumulateGradients(inputs, this->activeInputs);
        for (std::size_t l = 2; l < this->layers.size(); ++l) {
            this->layers[l].accumulateGradients(this->layers[l - 1].outputs);
        }

        return error;
    }

    Layer& inputLayer = this->layers.front();
    if (inputs.size() != inputLayer.outSize) {
        throw std::invalid_argument(
            "Input size must match input layer size"
        );
    }

    inputLayer.outputs = inputs;
    this->activeInputs.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i] != 0.0) {
            this->activeInputs.push_back(i);
        }
    }

    this->layers[1].forward(inputs, this->activeInputs);
    this->layers[1].applyDropout(this->dropout, this->rng);

    for (std::size_t l = 2; l < this->layers.size(); ++l) {
        this->layers[l].forward(this->layers[l - 1].outputs);
        this->layers[l].applyDropout(this->dropout, this->rng);
    }

    const double error = calculateLoss(this->layers.back().outputs, targets, this->loss);

    this->layers.back().calculateDeltas(nullptr, targets);

    for (std::size_t l = this->layers.size() - 1; l-- > 1;) {
        this->layers[l].calculateDeltas(&this->layers[l + 1]);
    }

    this->layers[1].accumulateGradients(inputs, this->activeInputs);
    for (std::size_t l = 2; l < this->layers.size(); ++l) {
        this->layers[l].accumulateGradients(this->layers[l - 1].outputs);
    }

    return error;
}

double Network::evaluateLoss(
    std::size_t sampleCount,
    const SampleProvider& provider
)
{
    if (sampleCount == 0) {
        throw std::invalid_argument("Cannot evaluate on an empty dataset");
    }

    std::vector<double> inputs;
    std::vector<double> targets;
    double totalLoss = 0.0;

    for (std::size_t i = 0; i < sampleCount; ++i) {
        provider(i, inputs, targets);
        totalLoss += calculateLoss(this->predict(inputs), targets, this->loss);
    }
    return totalLoss / static_cast<double>(sampleCount);
}

void Network::setPatience(int patience)
{
    if (patience < 0) {
        throw std::invalid_argument("patience must be >= 0");
    }
    this->patience = patience;
}

void Network::setValSplit(double valSplit)
{
    if (valSplit <= 0.0 || valSplit >= 1.0) {
        throw std::invalid_argument("val_split must be between 0 and 1");
    }
    this->valSplit = valSplit;
}

void Network::setDropout(double dropout)
{
    if (dropout < 0.0 || dropout >= 1.0) {
        throw std::invalid_argument("dropout must be in [0, 1)");
    }
    this->dropout = dropout;
}
