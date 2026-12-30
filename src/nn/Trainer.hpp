#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include "nn/Network.hpp"

class Trainer {
public:
    using SampleProvider = Network::SampleProvider;
    using BatchCallback = std::function<void(
        int epoch,
        std::size_t done,
        std::size_t total,
        double avgLoss
    )>;
    using EpochCallback = std::function<void(
        int epoch,
        double trainLoss,
        std::optional<double> valLoss
    )>;

    explicit Trainer(const Network& net);
    Trainer(int epochs, int patience = 0);

    void train(
        Network& net,
        std::size_t trainCount,
        const SampleProvider& trainProvider,
        std::size_t valCount = 0,
        const SampleProvider& valProvider = nullptr,
        const BatchCallback& onBatch = nullptr,
        const EpochCallback& onEpoch = nullptr
    );

    bool shouldStop(const Network& net, double validationLoss, int epoch);
    void restoreBest(Network& net) const;

    bool earlyStoppingEnabled() const { return this->patience > 0; }
    bool stoppedEarly() const { return this->earlyStopped; }
    int getEpochs() const { return this->epochs; }
    int getPatience() const { return this->patience; }
    int getBestEpoch() const { return this->bestEpoch; }
    double getBestLoss() const { return this->bestLoss; }
    const std::vector<double>& getTrainLosses() const { return this->trainLosses; }
    const std::vector<double>& getValLosses() const { return this->valLosses; }

private:
    // so tiny random wiggles don't reset the patience counter.
    static constexpr double MIN_IMPROVEMENT = 1e-4;

    int epochs = 20;
    int patience = 0;
    std::optional<Network> bestNetwork;
    double bestLoss = 0.0;
    int bestEpoch = 0;
    int epochsWithoutImprovement = 0;
    bool earlyStopped = false;
    std::vector<double> trainLosses;
    std::vector<double> valLosses;
};
