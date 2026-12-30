#pragma once

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>

#include "nn/Network.hpp"
#include "tuner/HyperParams.hpp"

struct SearchOptions {
    std::size_t trials = 60;        // random configurations tried in stage 1
    std::size_t finalists = 5;      // best of stage 1, retrained in stage 2
    std::size_t subsetSize = 100000; // training samples used in stage 1
    int stage1Epochs = 30;          // max epochs in stage 1 (stage 2 uses base config epochs)
    std::size_t jobs = 14;          // trials run at the same time
    unsigned int seed = 42;         // same seed and data: same search
};

// Training samples must be in random order: stage 1 uses the first subsetSize.
struct SearchData {
    std::size_t trainCount = 0;
    Network::SampleProvider train;
    std::size_t validationCount = 0;
    Network::SampleProvider validation;
};

struct Trial {
    int id = 0;
    int stage = 1;
    unsigned int seed = 0;
    HyperParams params;
    double valLoss = std::numeric_limits<double>::quiet_NaN();
    double valAccuracy = 0.0;
    int bestEpoch = 0;
    int epochsRun = 0;
    double seconds = 0.0;

    // Training diverged, so the trial cannot be ranked.
    bool failed() const { return !std::isfinite(this->valLoss); }
};

struct SearchResult {
    Trial trial;
    Network network;
};

using TrialCallback = std::function<void(const Trial&)>;

// Stage 1 tries random configurations on a subset of the training data. A small
// subset favours small networks, so stage 2 retrains the best ones on all of it
// and picks the lowest validation loss. `base` provides everything not searched.
// onTrial is called once per finished trial, never from two threads at once.
SearchResult runRandomSearch(
    const Network& base,
    const SearchData& data,
    const SearchOptions& options,
    const TrialCallback& onTrial = nullptr
);
