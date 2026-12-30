#include "tuner/SearchSpace.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace {
    template <typename T>
    const T& pick(const std::vector<T>& values, std::mt19937& rng)
    {
        std::uniform_int_distribution<std::size_t> index(0, values.size() - 1);
        return values[index(rng)];
    }

    double uniform(const Range& range, std::mt19937& rng)
    {
        return std::uniform_real_distribution<double>(range.min, range.max)(rng);
    }

    // Tries 0.0001-0.001 as often as 0.001-0.01: what matters is the scale.
    double logUniform(const Range& range, std::mt19937& rng)
    {
        return std::exp(uniform({std::log(range.min), std::log(range.max)}, rng));
    }
}

HyperParams SearchSpace::sample(std::mt19937& rng) const
{
    HyperParams params;

    std::uniform_int_distribution<int> layerCount(
        this->minHiddenLayers,
        this->maxHiddenLayers
    );
    params.hiddenLayers.resize(static_cast<std::size_t>(layerCount(rng)));
    for (std::size_t& size : params.hiddenLayers) {
        size = pick(this->layerSizes, rng);
    }
    // Layers never get wider going deeper, which removes many equivalent shapes.
    std::sort(
        params.hiddenLayers.begin(),
        params.hiddenLayers.end(),
        std::greater<std::size_t>()
    );

    params.activation = pick(this->activations, rng);
    params.batchSize = pick(this->batchSizes, rng);
    params.dropout = pick(this->dropouts, rng);
    params.optimizer.type = pick(this->optimizers, rng);

    if (params.optimizer.type == OptimizerType::Adam) {
        params.learningRate = logUniform(this->adamLearningRate, rng);
        params.optimizer.beta1 = uniform(this->adamBeta1, rng);
        params.optimizer.beta2 = pick(this->adamBeta2, rng);
    } else {
        params.learningRate = logUniform(this->sgdLearningRate, rng);
        params.optimizer.beta1 = pick(this->sgdMomentum, rng);
    }

    if (uniform({0.0, 1.0}, rng) < this->weightDecayChance) {
        params.optimizer.weightDecay = logUniform(this->weightDecay, rng);
    }
    return params;
}
