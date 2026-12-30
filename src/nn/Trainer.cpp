#include "nn/Trainer.hpp"

Trainer::Trainer(const Network& net)
    : epochs(net.getEpochs()),
      patience(net.getPatience())
{
}

Trainer::Trainer(int epochs, int patience)
    : epochs(epochs),
      patience(patience)
{
}

void Trainer::train(
    Network& net,
    std::size_t trainCount,
    const SampleProvider& trainProvider,
    std::size_t valCount,
    const SampleProvider& valProvider,
    const BatchCallback& onBatch,
    const EpochCallback& onEpoch
)
{
    this->bestNetwork.reset();
    this->bestLoss = 0.0;
    this->bestEpoch = 0;
    this->epochsWithoutImprovement = 0;
    this->earlyStopped = false;
    this->trainLosses.clear();
    this->valLosses.clear();

    const bool useValidation = valCount > 0 && valProvider != nullptr;

    for (int epoch = 0; epoch < this->epochs; ++epoch) {
        Network::ProgressCallback progressCb = nullptr;
        if (onBatch) {
            progressCb = [&](std::size_t done, std::size_t total, double avgLoss) {
                onBatch(epoch, done, total, avgLoss);
            };
        }

        const double trainLoss = net.trainEpoch(
            trainCount,
            trainProvider,
            epoch,
            progressCb
        );
        this->trainLosses.push_back(trainLoss);

        std::optional<double> valLoss;
        bool stopNow = false;

        if (useValidation) {
            const double evaluatedValLoss = net.evaluateLoss(valCount, valProvider);
            this->valLosses.push_back(evaluatedValLoss);
            valLoss = evaluatedValLoss;
            stopNow = this->shouldStop(net, evaluatedValLoss, epoch);
        }

        if (onEpoch) {
            onEpoch(epoch, trainLoss, valLoss);
        }

        if (stopNow) {
            this->earlyStopped = true;
            break;
        }
    }

    if (useValidation) {
        this->restoreBest(net);
    }
}

bool Trainer::shouldStop(const Network& net, double validationLoss, int epoch)
{
    const bool firstEpoch = !this->bestNetwork.has_value();
    const bool improved =
        validationLoss < this->bestLoss - MIN_IMPROVEMENT;

    if (firstEpoch || improved) {
        this->bestNetwork = net;
        this->bestLoss = validationLoss;
        this->bestEpoch = epoch;
        this->epochsWithoutImprovement = 0;
        return false;
    }

    ++this->epochsWithoutImprovement;
    return this->earlyStoppingEnabled() &&
           this->epochsWithoutImprovement >= this->patience;
}

void Trainer::restoreBest(Network& net) const
{
    if (this->bestNetwork.has_value()) {
        net = *this->bestNetwork;
    }
}
