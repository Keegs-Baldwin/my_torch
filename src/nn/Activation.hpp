#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

enum class ActivationType {
    Sigmoid,
    ReLU,
    Tanh,
    Linear,
    Softmax
};

inline std::string activationName(ActivationType type)
{
    switch (type) {
        case ActivationType::Sigmoid: return "Sigmoid";
        case ActivationType::ReLU: return "ReLU";
        case ActivationType::Tanh: return "Tanh";
        case ActivationType::Linear: return "Linear";
        case ActivationType::Softmax: return "Softmax";
    }

    throw std::invalid_argument("Unknown activation type");
}

inline ActivationType parseActivation(const std::string& name)
{
    if (name == "Sigmoid" || name == "sigmoid") return ActivationType::Sigmoid;
    if (name == "ReLU" || name == "relu") return ActivationType::ReLU;
    if (name == "Tanh" || name == "tanh") return ActivationType::Tanh;
    if (name == "Linear" || name == "linear") return ActivationType::Linear;
    if (name == "Softmax" || name == "softmax") return ActivationType::Softmax;

    throw std::runtime_error("Unknown activation: " + name);
}

inline double activate(double z, ActivationType type)
{
    switch (type) {
        case ActivationType::Sigmoid:
            return 1.0 / (1.0 + std::exp(-z));

        case ActivationType::ReLU:
            return z > 0.0 ? z : 0.0;

        case ActivationType::Tanh:
            return std::tanh(z);

        case ActivationType::Linear:
            return z;

        case ActivationType::Softmax:
            throw std::invalid_argument(
                "Softmax requires full layer vector (use activateLayer)"
            );
    }

    throw std::invalid_argument("Unknown activation type");
}

inline void activateLayer(
    const std::vector<double>& z,
    std::vector<double>& outputs,
    ActivationType type
)
{
    outputs.resize(z.size());

    if (z.empty()) {
        return;
    }

    if (type == ActivationType::Softmax) {
        const double maxZ = *std::max_element(z.begin(), z.end());
        double sumExp = 0.0;

        for (std::size_t i = 0; i < z.size(); ++i) {
            outputs[i] = std::exp(z[i] - maxZ);
            sumExp += outputs[i];
        }

        for (std::size_t i = 0; i < z.size(); ++i) {
            outputs[i] /= sumExp;
        }
        return;
    }

    for (std::size_t i = 0; i < z.size(); ++i) {
        outputs[i] = activate(z[i], type);
    }
}

inline double activationDerivative(
    double z,
    double output,
    ActivationType type
)
{
    switch (type) {
        case ActivationType::Sigmoid:
            return output * (1.0 - output);

        case ActivationType::ReLU:
            return z > 0.0 ? 1.0 : 0.0;

        case ActivationType::Tanh:
            return 1.0 - output * output;

        case ActivationType::Linear:
            return 1.0;

        case ActivationType::Softmax:
            return output * (1.0 - output);
    }

    throw std::invalid_argument("Unknown activation type");
}
