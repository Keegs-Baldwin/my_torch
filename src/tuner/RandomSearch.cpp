#include "tuner/RandomSearch.hpp"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nn/Parallel.hpp"
#include "nn/Trainer.hpp"
#include "tuner/SearchSpace.hpp"

namespace {
    double computeAccuracy(
        Network& network,
        std::size_t count,
        const Network::SampleProvider& samples
    )
    {
        std::vector<double> inputs;
        std::vector<double> targets;
        std::size_t correct = 0;

        for (std::size_t i = 0; i < count; ++i) {
            samples(i, inputs, targets);
            const std::vector<double> outputs = network.predict(inputs);

            const auto predicted = std::max_element(outputs.begin(), outputs.end());
            const auto expected = std::max_element(targets.begin(), targets.end());
            if (std::distance(outputs.begin(), predicted) ==
                std::distance(targets.begin(), expected)) {
                ++correct;
            }
        }
        return static_cast<double>(correct) / static_cast<double>(count);
    }

    std::vector<Trial> sampleTrials(std::size_t count, std::mt19937& rng)
    {
        const SearchSpace space;
        std::vector<Trial> trials(count);

        for (std::size_t i = 0; i < count; ++i) {
            trials[i].id = static_cast<int>(i + 1);
            trials[i].params = space.sample(rng);
            trials[i].seed = static_cast<unsigned int>(rng());
        }
        return trials;
    }

    void runTrial(
        Trial& trial,
        Network& network,
        std::size_t trainCount,
        int epochs,
        const SearchData& data
    )
    {
        const auto start = std::chrono::steady_clock::now();
        Trainer trainer(epochs, network.getPatience());

        trainer.train(
            network,
            trainCount,
            data.train,
            data.validationCount,
            data.validation
        );

        trial.valLoss = trainer.getBestLoss();
        trial.bestEpoch = trainer.getBestEpoch() + 1;
        trial.epochsRun = static_cast<int>(trainer.getTrainLosses().size());
        if (!trial.failed()) {
            trial.valAccuracy =
                computeAccuracy(network, data.validationCount, data.validation);
        }

        const std::chrono::duration<double> elapsed =
            std::chrono::steady_clock::now() - start;
        trial.seconds = elapsed.count();
    }

    // Runs the trials in parallel
    std::optional<SearchResult> runStage(
        std::vector<Trial>& trials,
        std::size_t trainCount,
        int epochs,
        const Network& base,
        const SearchData& data,
        std::size_t jobs,
        const TrialCallback& onTrial
    )
    {
        std::optional<SearchResult> best;
        std::mutex mutex;

        parallelFor(trials.size(), jobs, [&](std::size_t i) {
            Trial& trial = trials[i];
            Network network = buildNetwork(trial.params, base, trial.seed);
            runTrial(trial, network, trainCount, epochs, data);

            const std::lock_guard<std::mutex> lock(mutex);
            if (onTrial) {
                onTrial(trial);
            }
            if (!trial.failed() && (!best || trial.valLoss < best->trial.valLoss)) {
                best = SearchResult{trial, std::move(network)};
            }
        });
        return best;
    }

    std::vector<Trial> selectFinalists(const std::vector<Trial>& trials, std::size_t count)
    {
        std::vector<Trial> finalists;

        std::copy_if(trials.begin(), trials.end(), std::back_inserter(finalists),
            [](const Trial& trial) { return !trial.failed(); });
        std::sort(finalists.begin(), finalists.end(),
            [](const Trial& a, const Trial& b) { return a.valLoss < b.valLoss; });

        finalists.resize(std::min(count, finalists.size()));
        for (Trial& finalist : finalists) {
            finalist.stage = 2;
        }
        return finalists;
    }
}

SearchResult runRandomSearch(
    const Network& base,
    const SearchData& data,
    const SearchOptions& options,
    const TrialCallback& onTrial
)
{
    std::mt19937 rng(options.seed);
    std::vector<Trial> explored = sampleTrials(options.trials, rng);
    const std::size_t subsetCount = std::min(options.subsetSize, data.trainCount);

    const int stage1Epochs = std::min(base.getEpochs(), options.stage1Epochs);
    runStage(explored, subsetCount, stage1Epochs, base, data, options.jobs, onTrial);

    std::vector<Trial> finalists = selectFinalists(explored, options.finalists);
    std::optional<SearchResult> best =
        runStage(finalists, data.trainCount, base.getEpochs(), base, data, options.jobs, onTrial);

    if (!best) {
        throw std::runtime_error("Every trial diverged: no configuration to keep");
    }
    return std::move(*best);
}
