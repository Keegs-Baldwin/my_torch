#include "chess/Chess.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
    const std::string PIECES = "PNBRQKpnbrqk";
}

std::vector<double> encodeFEN(
    const std::string& board,
    const std::string& turn,
    std::size_t inputSize
)
{
    if (inputSize != 769) {
        throw std::runtime_error(
            "Network input size must be 769 for FEN encoding"
        );
    }

    std::vector<double> inputs(inputSize, 0.0);
    std::size_t square = 0;

    for (char c : board) {
        if (c == '/') {
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            square += static_cast<std::size_t>(c - '0');
            continue;
        }
        if (square >= 64) {
            throw std::runtime_error("FEN board has more than 64 squares");
        }

        const std::size_t idx = PIECES.find(c);
        if (idx == std::string::npos) {
            throw std::runtime_error(std::string("Invalid FEN piece: ") + c);
        }
        inputs[square * 12 + idx] = 1.0;
        ++square;
    }

    if (square != 64) {
        throw std::runtime_error("FEN board does not have 64 squares");
    }

    inputs.back() = (turn == "w") ? 1.0 : 0.0;

    return inputs;
}

std::vector<double> encodeLabel(
    const std::string& label,
    std::size_t outputSize
)
{
    if (outputSize == 2) {
        if (label == "Nothing") return {1.0, 0.0};
        if (label.rfind("Check", 0) == 0) return {0.0, 1.0};
        throw std::runtime_error("Unknown chess label: " + label);
    }

    if (outputSize == 3) {
        if (label == "Nothing") return {1.0, 0.0, 0.0};
        if (label.rfind("Checkmate", 0) == 0) return {0.0, 0.0, 1.0};
        if (label.rfind("Check", 0) == 0) return {0.0, 1.0, 0.0};
        throw std::runtime_error("Unknown chess label: " + label);
    }

    if (outputSize == 5) {
        if (label == "Nothing") return {1.0, 0.0, 0.0, 0.0, 0.0};
        if (label == "Check White") return {0.0, 1.0, 0.0, 0.0, 0.0};
        if (label == "Check Black") return {0.0, 0.0, 1.0, 0.0, 0.0};
        if (label == "Checkmate White") return {0.0, 0.0, 0.0, 1.0, 0.0};
        if (label == "Checkmate Black") return {0.0, 0.0, 0.0, 0.0, 1.0};
        throw std::runtime_error("Unknown chess label: " + label);
    }

    throw std::runtime_error("Network output size must be 2, 3, or 5");
}

std::string decodeLabel(const std::vector<double>& outputs)
{
    const auto maxIt = std::max_element(outputs.begin(), outputs.end());
    const std::size_t best = static_cast<std::size_t>(
        std::distance(outputs.begin(), maxIt)
    );

    if (outputs.size() == 2) {
        static const char* const LABELS_2[2] = {
            "Nothing", "Check"
        };
        return LABELS_2[best];
    }

    if (outputs.size() == 3) {
        static const char* const LABELS_3[3] = {
            "Nothing", "Check", "Checkmate"
        };
        return LABELS_3[best];
    }

    if (outputs.size() == 5) {
        static const char* const LABELS_5[5] = {
            "Nothing",
            "Check White",
            "Check Black",
            "Checkmate White",
            "Checkmate Black"
        };
        return LABELS_5[best];
    }

    throw std::runtime_error("Unsupported output size in decodeLabel");
}

std::vector<ChessSample> loadChessFile(
    const std::string& path,
    bool requireLabels
)
{
    std::ifstream in(path);

    if (!in) {
        throw std::runtime_error("Cannot open chessfile: " + path);
    }

    std::vector<ChessSample> samples;
    std::string line;

    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string board, turn, castling, enPassant, halfmove, fullmove;

        if (!(ss >> board >> turn >> castling >> enPassant >> halfmove >> fullmove)) {
            throw std::runtime_error("Invalid FEN line: " + line);
        }

        std::string label;
        std::getline(ss >> std::ws, label);

        // Trim trailing whitespace / carriage return
        while (!label.empty() && std::isspace(static_cast<unsigned char>(label.back()))) {
            label.pop_back();
        }

        if (requireLabels && label.empty()) {
            throw std::runtime_error("Missing training label in line: " + line);
        }

        samples.push_back({board, turn, label});
    }

    if (samples.empty()) {
        throw std::runtime_error("Chess file is empty: " + path);
    }

    return samples;
}

SampleProvider makeSampleProvider(
    const std::vector<ChessSample>& samples,
    std::size_t inputSize,
    std::size_t outputSize
)
{
    return [&samples, inputSize, outputSize](
        std::size_t index,
        std::vector<double>& inputs,
        std::vector<double>& targets
    ) {
        const ChessSample& sample = samples[index];
        inputs = encodeFEN(sample.board, sample.turn, inputSize);
        targets = encodeLabel(sample.label, outputSize);
    };
}

std::vector<ChessSample> splitValidation(
    std::vector<ChessSample>& samples,
    double fraction
)
{
    //seed X so the same file get teh same split
    std::mt19937 rng(42);
    std::shuffle(samples.begin(), samples.end(), rng);

    const std::size_t validationCount =
        static_cast<std::size_t>(static_cast<double>(samples.size()) * fraction);
    if (validationCount == 0 || validationCount >= samples.size()) {
        throw std::invalid_argument("Not enough samples for a validation split");
    }

    // The last `validationCount` shuffled samples become the validation set.
    const std::size_t trainCount = samples.size() - validationCount;
    std::vector<ChessSample> validation(
        samples.begin() + static_cast<std::ptrdiff_t>(trainCount),
        samples.end()
    );
    samples.resize(trainCount);
    return validation;
}
