#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

struct ChessSample {
    std::string board;
    std::string turn;
    std::string label;
};

std::vector<double> encodeFEN(
    const std::string& board,
    const std::string& turn,
    std::size_t inputSize
);

std::vector<double> encodeLabel(
    const std::string& label,
    std::size_t outputSize
);

std::string decodeLabel(const std::vector<double>& outputs);

std::vector<ChessSample> loadChessFile(
    const std::string& path,
    bool requireLabels
);

using SampleProvider = std::function<void(
    std::size_t index,
    std::vector<double>& inputs,
    std::vector<double>& targets
)>;

SampleProvider makeSampleProvider(
    const std::vector<ChessSample>& samples,
    std::size_t inputSize,
    std::size_t outputSize
);

// Fixed seed: the same file always gives the same split.
std::vector<ChessSample> splitValidation(
    std::vector<ChessSample>& samples,
    double fraction
);
