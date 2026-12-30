#pragma once

#include <string>
#include <vector>

enum class LossType {
    MeanSquaredError,
    BinaryCrossEntropy,
    CategoricalCrossEntropy
};

std::string lossName(LossType type);

LossType parseLoss(const std::string& name);

double calculateLoss(
    const std::vector<double>& outputs,
    const std::vector<double>& targets,
    LossType type
);

std::vector<double> lossDerivative(
    const std::vector<double>& outputs,
    const std::vector<double>& targets,
    LossType type
);
