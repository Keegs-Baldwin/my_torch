#include "nn/Loss.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
    constexpr double EPSILON = 1e-12;

    void validateInputs(
        const std::vector<double>& outputs,
        const std::vector<double>& targets,
        LossType type
    ) {
        if (outputs.empty() || outputs.size() != targets.size()) {
            throw std::invalid_argument(
                "Outputs and targets must have the same non-zero size"
            );
        }

        if (type == LossType::BinaryCrossEntropy ||
            type == LossType::CategoricalCrossEntropy) {
            for (double target : targets) {
                if (target < 0.0 || target > 1.0) {
                    throw std::invalid_argument(
                        "Cross-entropy targets must be between 0 and 1"
                    );
                }
            }
        }
    }

    double clampProbability(double value) {
        return std::max(
            EPSILON,
            std::min(value, 1.0 - EPSILON)
        );
    }
}

std::string lossName(LossType type)
{
    switch (type) {
        case LossType::MeanSquaredError: return "MeanSquaredError";
        case LossType::BinaryCrossEntropy: return "BinaryCrossEntropy";
        case LossType::CategoricalCrossEntropy: return "CategoricalCrossEntropy";
    }

    throw std::invalid_argument("Unknown loss type");
}

LossType parseLoss(const std::string& name)
{
    if (name == "MSE" || name == "MeanSquaredError") {
        return LossType::MeanSquaredError;
    }
    if (name == "BCE" || name == "BinaryCrossEntropy") {
        return LossType::BinaryCrossEntropy;
    }
    if (name == "CCE" || name == "CategoricalCrossEntropy") {
        return LossType::CategoricalCrossEntropy;
    }

    throw std::runtime_error("Unknown loss: " + name);
}

double calculateLoss(
    const std::vector<double>& outputs,
    const std::vector<double>& targets,
    LossType type
) {
    validateInputs(outputs, targets, type);

    double total = 0.0;

    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const double output = outputs[i];
        const double target = targets[i];

        switch (type) {
            case LossType::MeanSquaredError: {
                const double error = output - target;
                total += error * error;
                break;
            }

            case LossType::BinaryCrossEntropy: {
                const double probability = clampProbability(output);

                total -=
                    target * std::log(probability)
                    + (1.0 - target) * std::log(1.0 - probability);

                break;
            }

            case LossType::CategoricalCrossEntropy: {
                if (target > 0.0) {
                    total -= target * std::log(clampProbability(output));
                }
                break;
            }
        }
    }

    if (type == LossType::CategoricalCrossEntropy) {
        return total;
    }

    return total / static_cast<double>(outputs.size());
}

std::vector<double> lossDerivative(
    const std::vector<double>& outputs,
    const std::vector<double>& targets,
    LossType type
) {
    validateInputs(outputs, targets, type);

    std::vector<double> derivatives;
    derivatives.reserve(outputs.size());

    const double count = static_cast<double>(outputs.size());

    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const double output = outputs[i];
        const double target = targets[i];

        switch (type) {
            case LossType::MeanSquaredError:
                derivatives.push_back(
                    2.0 * (output - target) / count
                );
                break;

            case LossType::BinaryCrossEntropy: {
                const double probability = clampProbability(output);

                const double derivative =
                    -target / probability
                    + (1.0 - target) / (1.0 - probability);

                derivatives.push_back(derivative / count);
                break;
            }

            case LossType::CategoricalCrossEntropy: {
                const double probability = clampProbability(output);
                derivatives.push_back(-target / probability);
                break;
            }
        }
    }

    return derivatives;
}
