#include "io/Config.hpp"

#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

Network createFromConfig(const std::string& configPath)
{
    std::ifstream in(configPath);
    if (!in) {
        throw std::runtime_error("Cannot open config file: " + configPath);
    }

    std::vector<std::size_t> sizes = {769, 128, 3};
    ActivationType hidden = ActivationType::ReLU;
    ActivationType output = ActivationType::Softmax;
    LossType loss = LossType::CategoricalCrossEntropy;
    double lr = 0.01;
    int epochs = 20;
    std::size_t batchSize = 32;
    double decayRate = 1.0;
    OptimizerType optimizer = OptimizerType::SGD;
    std::optional<double> beta1;
    std::optional<double> beta2;
    std::optional<double> epsilon;
    std::optional<double> weightDecay;
    int patience = 0;
    double valSplit = 0.1;
    double dropout = 0.0;
    double tmp = 0.0;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::stringstream ss(line);
        std::string key, val;
        if (!(ss >> key)) {
            continue;
        }

        if (key == "layers") {
            sizes.clear();
            for (std::size_t sz = 0; ss >> sz;) {
                sizes.push_back(sz);
            }
        } else if (key == "hidden" && (ss >> val)) {
            hidden = parseActivation(val);
        } else if (key == "output" && (ss >> val)) {
            output = parseActivation(val);
        } else if (key == "loss" && (ss >> val)) {
            loss = parseLoss(val);
        } else if (key == "lr") {
            ss >> lr;
        } else if (key == "epochs") {
            ss >> epochs;
        } else if (key == "batch_size") {
            ss >> batchSize;
        } else if (key == "decay" || key == "decay_rate") {
            ss >> decayRate;
        } else if (key == "optimizer" && (ss >> val)) {
            optimizer = parseOptimizer(val);
        } else if ((key == "momentum" || key == "beta1") && (ss >> tmp)) {
            beta1 = tmp;
        } else if (key == "beta2" && (ss >> tmp)) {
            beta2 = tmp;
        } else if (key == "epsilon" && (ss >> tmp)) {
            epsilon = tmp;
        } else if (key == "weight_decay" && (ss >> tmp)) {
            weightDecay = tmp;
        } else if (key == "patience") {
            ss >> patience;
        } else if (key == "val_split") {
            ss >> valSplit;
        } else if (key == "dropout") {
            ss >> dropout;
        } else {
            throw std::runtime_error("Unknown config key: " + key);
        }
    }

    Network net(sizes, hidden, output, loss, lr, epochs, batchSize, decayRate,
        makeOptimizer(optimizer, beta1, beta2, epsilon, weightDecay));
    net.setPatience(patience);
    net.setValSplit(valSplit);
    net.setDropout(dropout);
    return net;
}

void saveConfig(const Network& network, const std::string& configPath)
{
    std::ofstream out(configPath);
    if (!out) {
        throw std::runtime_error("Cannot open config file: " + configPath);
    }

    const std::vector<Layer>& layers = network.getLayers();
    const OptimizerConfig& opt = network.getOptimizer();

    out.precision(15);
    out << "layers";
    for (const Layer& layer : layers) {
        out << ' ' << layer.outSize;
    }
    out << '\n';

    if (layers.size() > 2) {
        out << "hidden " << activationName(layers[1].activation) << '\n';
    }
    out << "output " << activationName(layers.back().activation) << '\n'
        << "loss " << lossName(network.getLoss()) << '\n'
        << "lr " << network.getLearningRate() << '\n'
        << "epochs " << network.getEpochs() << '\n'
        << "batch_size " << network.getBatchSize() << '\n'
        << "decay " << network.getDecayRate() << '\n'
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
    if (network.getDropout() > 0.0) {
        out << "dropout " << network.getDropout() << '\n';
    }

    out << "patience " << network.getPatience() << '\n'
        << "val_split " << network.getValSplit() << '\n';

    if (!out) {
        throw std::runtime_error("Failed to write " + configPath);
    }
}
