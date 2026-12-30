#include "nn/Layer.hpp"
#include "nn/Math.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

Layer::Layer(
    std::size_t inSize,
    std::size_t outSize,
    LayerType type,
    ActivationType activation,
    LossType loss
)
    : inSize(inSize),
      outSize(outSize),
      weights(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biases(type == LayerType::Input ? 0 : outSize, 0.0),
      weightGrads(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasGrads(type == LayerType::Input ? 0 : outSize, 0.0),
      firstMoment(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasFirstMoment(type == LayerType::Input ? 0 : outSize, 0.0),
      secondMoment(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasSecondMoment(type == LayerType::Input ? 0 : outSize, 0.0),
      z(outSize, 0.0),
      outputs(outSize, 0.0),
      dropoutMask(outSize, 1.0),
      deltas(outSize, 0.0),
      type(type),
      activation(activation),
      loss(loss)
{
}

Layer::Layer(
    std::size_t inSize,
    std::size_t outSize,
    std::vector<double> weights,
    std::vector<double> biases,
    LayerType type,
    ActivationType activation,
    LossType loss
)
    : inSize(inSize),
      outSize(outSize),
      weights(std::move(weights)),
      biases(std::move(biases)),
      weightGrads(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasGrads(type == LayerType::Input ? 0 : outSize, 0.0),
      firstMoment(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasFirstMoment(type == LayerType::Input ? 0 : outSize, 0.0),
      secondMoment(type == LayerType::Input ? 0 : outSize * inSize, 0.0),
      biasSecondMoment(type == LayerType::Input ? 0 : outSize, 0.0),
      z(outSize, 0.0),
      outputs(outSize, 0.0),
      dropoutMask(outSize, 1.0),
      deltas(outSize, 0.0),
      type(type),
      activation(activation),
      loss(loss)
{
    if (type != LayerType::Input) {
        if (this->weights.size() != outSize * inSize) {
            throw std::invalid_argument(
                "Layer weights size must equal outSize * inSize"
            );
        }
        if (this->biases.size() != outSize) {
            throw std::invalid_argument(
                "Layer biases size must equal outSize"
            );
        }
    }
}

void Layer::forward(const std::vector<double>& previousOutputs)
{
    if (previousOutputs.size() != this->inSize) {
        throw std::invalid_argument(
            "Previous layer output size must match layer inSize"
        );
    }

    const double* prevData = previousOutputs.data();

    for (std::size_t j = 0; j < this->outSize; ++j) {
        this->z[j] =
            Math::dotProduct(this->weightRow(j), prevData, this->inSize)
            + this->biases[j];
    }

    activateLayer(this->z, this->outputs, this->activation);
    std::fill(this->dropoutMask.begin(), this->dropoutMask.end(), 1.0);
}

void Layer::forward(
    const std::vector<double>& previousOutputs,
    const std::vector<std::size_t>& active
)
{
    for (std::size_t j = 0; j < this->outSize; ++j) {
        const double* row = this->weightRow(j);
        double sum = 0.0;

        for (const std::size_t i : active) {
            sum += row[i] * previousOutputs[i];
        }

        this->z[j] = sum + this->biases[j];
    }

    activateLayer(this->z, this->outputs, this->activation);
    std::fill(this->dropoutMask.begin(), this->dropoutMask.end(), 1.0);
}

void Layer::applyDropout(double rate, std::mt19937& rng)
{
    if (this->type != LayerType::Hidden || rate <= 0.0) {
        return;
    }

    const double scale = 1.0 / (1.0 - rate);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (std::size_t j = 0; j < this->outSize; ++j) {
        if (dist(rng) < rate) {
            this->dropoutMask[j] = 0.0;
            this->outputs[j] = 0.0;
        } else {
            this->dropoutMask[j] = scale;
            this->outputs[j] *= scale;
        }
    }
}

void Layer::calculateDeltas(
    const Layer* nextLayer,
    const std::vector<double>& targets
)
{
    if (this->type == LayerType::Input) {
        return;
    }
    //output layer
    if (this->type == LayerType::Output) {
        if (targets.size() != this->outSize) {
            throw std::invalid_argument(
                "Target size must match output layer size"
            );
        }

        // Exact & numerically stable gradient for Softmax + Cross-Entropy
        if (this->activation == ActivationType::Softmax &&
            this->loss == LossType::CategoricalCrossEntropy) {
            for (std::size_t j = 0; j < this->outSize; ++j) {
                this->deltas[j] = this->outputs[j] - targets[j];
            }
            return;
        }

        const std::vector<double> gradients =
            lossDerivative(this->outputs, targets, this->loss);

        for (std::size_t j = 0; j < this->outSize; ++j) {
            this->deltas[j] =
                gradients[j] *
                activationDerivative(
                    this->z[j],
                    this->outputs[j],
                    this->activation
                );
        }

        return;
    }
    //
    if (nextLayer == nullptr || nextLayer->inSize != this->outSize) {
        throw std::invalid_argument(
            "Next layer dimensions are incompatible"
        );
    }

    std::fill(this->deltas.begin(), this->deltas.end(), 0.0);

    for (std::size_t k = 0; k < nextLayer->outSize; ++k) {
        const double nextDelta = nextLayer->deltas[k];
        const double* nextRow = nextLayer->weightRow(k);

        for (std::size_t j = 0; j < this->outSize; ++j) {
            this->deltas[j] += nextRow[j] * nextDelta;
        }
    }

    for (std::size_t j = 0; j < this->outSize; ++j) {
        const double mask = this->dropoutMask[j];
        if (mask == 0.0) {
            this->deltas[j] = 0.0;
            continue;
        }
        const double unscaledOutput = this->outputs[j] / mask;
        this->deltas[j] *= mask * activationDerivative(
            this->z[j],
            unscaledOutput,
            this->activation
        );
    }
}

void Layer::accumulateGradients(const std::vector<double>& previousOutputs)
{
    if (this->type == LayerType::Input) {
        return;
    }

    if (previousOutputs.size() != this->inSize) {
        throw std::invalid_argument(
            "Previous layer output size must match layer inSize"
        );
    }

    const double* prevData = previousOutputs.data();

    for (std::size_t j = 0; j < this->outSize; ++j) {
        const double delta = this->deltas[j];
        double* gradRow = &this->weightGrads[j * this->inSize];

        for (std::size_t i = 0; i < this->inSize; ++i) {
            gradRow[i] += delta * prevData[i];
        }

        this->biasGrads[j] += delta;
    }
}

void Layer::accumulateGradients(
    const std::vector<double>& previousOutputs,
    const std::vector<std::size_t>& active
)
{
    for (std::size_t j = 0; j < this->outSize; ++j) {
        const double delta = this->deltas[j];
        double* gradRow = &this->weightGrads[j * this->inSize];

        for (const std::size_t i : active) {
            gradRow[i] += delta * previousOutputs[i];
        }

        this->biasGrads[j] += delta;
    }
}

namespace {
    void stepParams(
        std::vector<double>& params,
        std::vector<double>& grads,
        std::vector<double>& m,
        std::vector<double>& v,
        const OptimizerConfig& opt,
        double lr,
        double invBatch,
        double correction1,
        double correction2,
        double weightDecay
    )
    {
        for (std::size_t i = 0; i < params.size(); ++i) {
            const double g = grads[i] * invBatch;
            grads[i] = 0.0;

            if (weightDecay > 0.0) {
                params[i] -= lr * weightDecay * params[i];
            }

            if (opt.type == OptimizerType::SGD) {
                // momentum: m = beta1 * m + lr * g
                m[i] = opt.beta1 * m[i] + lr * g;
                params[i] -= m[i];
                continue;
            }

            // Adam
            m[i] = opt.beta1 * m[i] + (1.0 - opt.beta1) * g;     // momentum
            v[i] = opt.beta2 * v[i] + (1.0 - opt.beta2) * g * g; // RMS
            const double mHat = m[i] / correction1;
            const double vHat = v[i] / correction2;
            params[i] -= lr * mHat / (std::sqrt(vHat) + opt.epsilon);
        }
    }
}

void Layer::applyGradients(
    const OptimizerConfig& opt,
    double lr,
    std::size_t timestep,
    std::size_t batchSize
)
{
    if (this->type == LayerType::Input || batchSize == 0) {
        return;
    }

    const double invBatch = 1.0 / static_cast<double>(batchSize);
    const double t = static_cast<double>(timestep);
    const double correction1 = 1.0 - std::pow(opt.beta1, t);
    const double correction2 = 1.0 - std::pow(opt.beta2, t);

    stepParams(this->weights, this->weightGrads, this->firstMoment,
        this->secondMoment, opt, lr, invBatch, correction1, correction2, opt.weightDecay);
    stepParams(this->biases, this->biasGrads, this->biasFirstMoment,
        this->biasSecondMoment, opt, lr, invBatch, correction1, correction2, 0.0);
}
