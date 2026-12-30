#pragma once

#include <optional>
#include <stdexcept>
#include <string>

enum class OptimizerType {
    SGD,  // plain SGD, with optional momentum (beta1)
    Adam
};

struct OptimizerConfig {
    OptimizerType type = OptimizerType::SGD;
    double beta1 = 0.0;       // SGD: momentum factor | Adam: 1st moment decay
    double beta2 = 0.999;     // Adam only: 2nd moment (RMS) decay
    double epsilon = 1e-8;    // Adam only: avoids division by zero
    double weightDecay = 0.0; // decoupled L2 (AdamW); 0 = off
};

inline std::string optimizerName(OptimizerType type)
{
    switch (type) {
        case OptimizerType::SGD: return "SGD";
        case OptimizerType::Adam: return "Adam";
    }

    throw std::invalid_argument("Unknown optimizer type");
}

inline OptimizerType parseOptimizer(const std::string& name)
{
    if (name == "SGD" || name == "sgd") return OptimizerType::SGD;
    if (name == "Adam" || name == "adam") return OptimizerType::Adam;

    throw std::runtime_error("Unknown optimizer: " + name);
}


inline OptimizerConfig makeOptimizer(
    OptimizerType type,
    std::optional<double> beta1,
    std::optional<double> beta2,
    std::optional<double> epsilon,
    std::optional<double> weightDecay = std::nullopt
)
{
    OptimizerConfig opt;
    opt.type = type;
    opt.beta1 = beta1.value_or(type == OptimizerType::Adam ? 0.9 : 0.0);
    opt.beta2 = beta2.value_or(opt.beta2);
    opt.epsilon = epsilon.value_or(opt.epsilon);
    opt.weightDecay = weightDecay.value_or(opt.weightDecay);

    if (opt.beta1 < 0.0 || opt.beta1 >= 1.0 || opt.beta2 < 0.0 || opt.beta2 >= 1.0) {
        throw std::invalid_argument("beta1/momentum and beta2 must be in [0, 1)");
    }
    if (opt.epsilon <= 0.0) {
        throw std::invalid_argument("epsilon must be > 0");
    }
    if (opt.weightDecay < 0.0) {
        throw std::invalid_argument("weight_decay must be >= 0");
    }
    return opt;
}
