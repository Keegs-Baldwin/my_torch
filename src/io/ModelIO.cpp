#include "io/ModelIO.hpp"

#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

// .nn file format (lines starting with '#' are comments):
//   MYTORCH <version>
//   loss <name>
//   learning_rate <value>
//   decay_rate <value>   (optional)
//   optimizer <SGD|Adam> (optional, default SGD)
//   momentum <value>     (optional, SGD only; alias of beta1)
//   beta1 <value>        (optional, Adam)
//   beta2 <value>        (optional, Adam)
//   epsilon <value>      (optional, Adam)
//   weight_decay <value> (optional, decoupled L2; 0 = off)
//   epochs <count>       (optional)
//   batch_size <count>   (optional)
//   patience <count>     (optional, early stopping; 0 = off)
//   val_split <value>    (optional, early stopping; default 0.1)
//   dropout <value>      (optional, hidden layer dropout in [0, 1); 0 = off)
//   layers <count>
//   per layer: layer <type> <activation> <outSize>
//   per row:   <bias> <weight>...

namespace {
    const std::string MAGIC = "MYTORCH";
    constexpr int VERSION = 2;

    std::string layerTypeName(LayerType type)
    {
        switch (type) {
            case LayerType::Input: return "Input";
            case LayerType::Hidden: return "Hidden";
            case LayerType::Output: return "Output";
        }

        throw std::invalid_argument("Unknown layer type");
    }

    LayerType parseLayerType(const std::string& name)
    {
        if (name == "Input") return LayerType::Input;
        if (name == "Hidden") return LayerType::Hidden;
        if (name == "Output") return LayerType::Output;

        throw std::runtime_error("Unknown layer type in model file: " + name);
    }

    // Skip whitespace and '#' comment lines before the next token
    void skipComments(std::istream& in)
    {
        while (in >> std::ws && in.peek() == '#') {
            in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        }
    }

    template <typename T>
    T readField(std::istream& in, const std::string& key)
    {
        std::string word;
        T value{};

        skipComments(in);
        if (!(in >> word) || word != key || !(in >> value)) {
            throw std::runtime_error("Model file: expected '" + key + "'");
        }
        return value;
    }
}

void saveNetwork(const Network& network, const std::string& path)
{
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open " + path + " for writing");
    }

    const std::vector<Layer>& layers = network.getLayers();
    std::size_t parameters = 0;

    out << MAGIC << ' ' << VERSION << '\n' << "# Architecture:";
    for (std::size_t l = 0; l < layers.size(); ++l) {
        out << (l == 0 ? " " : " -> ") << layers[l].outSize;
        parameters += layers[l].weights.size() + layers[l].biases.size();
    }
    out << '\n' << "# Parameters: " << parameters << "\n\n";

    const OptimizerConfig& opt = network.getOptimizer();
    out.precision(15);
    out << "loss " << lossName(network.getLoss()) << '\n'
        << "learning_rate " << network.getLearningRate() << '\n'
        << "decay_rate " << network.getDecayRate() << '\n'
        << "optimizer " << optimizerName(opt.type) << '\n';
    if (opt.type == OptimizerType::Adam) {
        out << "beta1 " << opt.beta1 << '\n'
            << "beta2 " << opt.beta2 << '\n'
            << "epsilon " << opt.epsilon << '\n';
    } else {
        out << "momentum " << opt.beta1 << '\n';
    }
    if (opt.weightDecay > 0.0) {
        out << "weight_decay " << opt.weightDecay << '\n';
    }
    out << "epochs " << network.getEpochs() << '\n'
        << "batch_size " << network.getBatchSize() << '\n';
    if (network.getPatience() > 0) {
        out << "patience " << network.getPatience() << '\n'
            << "val_split " << network.getValSplit() << '\n';
    }
    if (network.getDropout() > 0.0) {
        out << "dropout " << network.getDropout() << '\n';
    }
    out << "layers " << layers.size() << '\n';

    out.precision(std::numeric_limits<double>::max_digits10);

    for (std::size_t l = 0; l < layers.size(); ++l) {
        const Layer& layer = layers[l];

        out << "\n# Layer " << l << ": ";
        if (layer.type == LayerType::Input) {
            out << layer.outSize << " inputs\n";
        } else {
            out << layer.inSize << " -> " << layer.outSize << ", "
                << layer.outSize << " rows of: bias + "
                << layer.inSize << " weights\n";
        }

        out << "layer " << layerTypeName(layer.type) << ' '
            << activationName(layer.activation) << ' '
            << layer.outSize << '\n';

        if (layer.type == LayerType::Input) {
            continue;
        }

        for (std::size_t j = 0; j < layer.outSize; ++j) {
            out << layer.biases[j];

            const double* row = layer.weightRow(j);
            for (std::size_t i = 0; i < layer.inSize; ++i) {
                out << ' ' << row[i];
            }
            out << '\n';
        }
    }

    if (!out) {
        throw std::runtime_error("Failed to write " + path);
    }
}

Network loadNetwork(const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open " + path + " for reading");
    }

    std::string magic;
    int version = 0;
    if (!(in >> magic >> version) || magic != MAGIC || version != VERSION) {
        throw std::runtime_error(path + " is not a valid model file");
    }

    const LossType loss = parseLoss(readField<std::string>(in, "loss"));
    const double learningRate = readField<double>(in, "learning_rate");

    double decayRate = 1.0;
    OptimizerType optimizer = OptimizerType::SGD;
    std::optional<double> beta1;
    std::optional<double> beta2;
    std::optional<double> epsilon;
    std::optional<double> weightDecay;
    double tmp = 0.0;
    int epochs = 20;
    std::size_t batchSize = 32;
    int patience = 0;
    double valSplit = 0.1;
    double dropout = 0.0;
    std::size_t layerCount = 0;

    skipComments(in);
    std::string nextKey;
    while (in >> nextKey) {
        if (nextKey == "decay_rate") {
            if (!(in >> decayRate)) {
                throw std::runtime_error("Model file: invalid 'decay_rate'");
            }
        } else if (nextKey == "optimizer") {
            std::string name;
            if (!(in >> name)) {
                throw std::runtime_error("Model file: invalid 'optimizer'");
            }
            optimizer = parseOptimizer(name);
        } else if (nextKey == "momentum" || nextKey == "beta1"
                   || nextKey == "beta2" || nextKey == "epsilon"
                   || nextKey == "weight_decay") {
            if (!(in >> tmp)) {
                throw std::runtime_error("Model file: invalid '" + nextKey + "'");
            }
            if (nextKey == "beta2") {
                beta2 = tmp;
            } else if (nextKey == "epsilon") {
                epsilon = tmp;
            } else if (nextKey == "weight_decay") {
                weightDecay = tmp;
            } else {
                beta1 = tmp;
            }
        } else if (nextKey == "epochs") {
            if (!(in >> epochs)) {
                throw std::runtime_error("Model file: invalid 'epochs'");
            }
        } else if (nextKey == "batch_size") {
            if (!(in >> batchSize)) {
                throw std::runtime_error("Model file: invalid 'batch_size'");
            }
        } else if (nextKey == "patience") {
            if (!(in >> patience)) {
                throw std::runtime_error("Model file: invalid 'patience'");
            }
        } else if (nextKey == "val_split") {
            if (!(in >> valSplit)) {
                throw std::runtime_error("Model file: invalid 'val_split'");
            }
        } else if (nextKey == "dropout") {
            if (!(in >> dropout)) {
                throw std::runtime_error("Model file: invalid 'dropout'");
            }
        } else if (nextKey == "layers") {
            if (!(in >> layerCount)) {
                throw std::runtime_error("Model file: invalid 'layers'");
            }
            break;
        } else {
            throw std::runtime_error("Model file: unexpected key '" + nextKey + "'");
        }
        skipComments(in);
    }

    std::vector<Layer> layers;
    layers.reserve(layerCount);

    for (std::size_t l = 0; l < layerCount; ++l) {
        const LayerType type = parseLayerType(readField<std::string>(in, "layer"));
        std::string actName;
        std::size_t outSize = 0;
        if (!(in >> actName >> outSize)) {
            throw std::runtime_error("Model file is truncated or corrupted");
        }

        const ActivationType activation = parseActivation(actName);

        if (type == LayerType::Input) {
            layers.emplace_back(0, outSize, type, activation, loss);
            continue;
        }

        if (layers.empty()) {
            throw std::runtime_error("Model must start with an input layer");
        }

        const std::size_t inSize = layers.back().outSize;
        std::vector<double> weights(outSize * inSize);
        std::vector<double> biases(outSize);

        for (std::size_t j = 0; j < outSize; ++j) {
            in >> biases[j];
            for (std::size_t i = 0; i < inSize; ++i) {
                in >> weights[j * inSize + i];
            }
        }

        if (!in) {
            throw std::runtime_error("Model file is truncated or corrupted");
        }

        layers.emplace_back(
            inSize,
            outSize,
            std::move(weights),
            std::move(biases),
            type,
            activation,
            loss
        );
    }

    Network net(std::move(layers), loss, learningRate, epochs, batchSize, decayRate,
        makeOptimizer(optimizer, beta1, beta2, epsilon, weightDecay));
    net.setPatience(patience);
    net.setValSplit(valSplit);
    net.setDropout(dropout);
    return net;
}
