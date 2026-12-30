#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "chess/Chess.hpp"
#include "io/ModelIO.hpp"
#include "nn/Network.hpp"
#include "nn/Trainer.hpp"

namespace {
    void printHelp()
    {
        std::cout
            << "USAGE\n"
            << "\t./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE\n\n"
            << "DESCRIPTION\n"
            << "\t--train\t\tLaunch the neural network in training mode. Each chessboard in FILE must\n"
            << "contain inputs to send to the neural network in FEN notation and the expected output separated by\n"
            << "space. If specified, the newly trained neural network will be saved in SAVEFILE. Otherwise,\n"
            << "it will be saved in the original LOADFILE.\n\n"
            << "\t--predict\tLaunch the neural network in prediction mode. Each chessboard in FILE must\n"
            << "contain inputs to send to the neural network in FEN notation, and optionally an expected output.\n\n"
            << "\t--save\t\tSave neural network into SAVEFILE. Only works in train mode.\n\n"
            << "\tLOADFILE\tFile containing an artificial neural network\n"
            << "\tCHESSFILE\tFile containing chessboards\n";
    }

    void runPredict(Network& net, const std::string& chessFile)
    {
        const std::vector<ChessSample> samples = loadChessFile(chessFile, false);
        const std::size_t inSize = net.getInputSize();

        for (const ChessSample& sample : samples) {
            const std::vector<double> inputs =
                encodeFEN(sample.board, sample.turn, inSize);
            const std::vector<double> outputs = net.predict(inputs);
            std::cout << decodeLabel(outputs) << '\n';
        }
    }

    void runTrain(
        Network& net,
        const std::string& chessFile,
        const std::string& savePath
    )
    {
        std::vector<ChessSample> trainSet = loadChessFile(chessFile, true);
        Trainer trainer(net);

        // With early stopping on, part of the file is held out for validation.
        std::vector<ChessSample> validationSet;
        if (trainer.earlyStoppingEnabled()) {
            validationSet = splitValidation(trainSet, net.getValSplit());
        }

        const std::size_t inSize = net.getInputSize();
        const std::size_t outSize = net.getOutputSize();
        const SampleProvider trainData = makeSampleProvider(trainSet, inSize, outSize);
        const SampleProvider validationData = makeSampleProvider(validationSet, inSize, outSize);
        const int epochs = trainer.getEpochs();

        trainer.train(
            net,
            trainSet.size(),
            trainData,
            validationSet.size(),
            validationData,
            [&](int epoch, std::size_t done, std::size_t total, double currentLoss) {
                std::cout << "\rEpoch " << (epoch + 1) << "/" << epochs
                          << " [" << done << "/" << total << "]"
                          << " - loss: " << currentLoss
                          << " - lr: " << net.getLearningRateAt(epoch)
                          << std::flush;
            },
            [&](int, double, std::optional<double> valLoss) {
                if (valLoss.has_value()) {
                    std::cout << " - val_loss: " << *valLoss << '\n';
                } else {
                    std::cout << '\n';
                }
            }
        );

        if (trainer.stoppedEarly()) {
            std::cout << "Early stopping: val_loss has not improved for "
                      << trainer.getPatience() << " epochs\n";
        }

        if (trainer.earlyStoppingEnabled()) {
            std::cout << "Keeping weights from epoch " << (trainer.getBestEpoch() + 1)
                      << " (val_loss " << trainer.getBestLoss() << ")\n";
        }

        saveNetwork(net, savePath);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        printHelp();
        return 0;
    }

    bool trainMode = false;
    bool predictMode = false;
    std::string saveFile;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--train") {
            trainMode = true;
        } else if (arg == "--predict") {
            predictMode = true;
        } else if (arg == "--save") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --save requires a filename\n";
                return 84;
            }
            saveFile = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Error: Unknown option " << arg << '\n';
            return 84;
        } else {
            positional.push_back(arg);
        }
    }

    if (trainMode == predictMode ||
        (predictMode && !saveFile.empty()) ||
        positional.size() != 2) {
        std::cerr << "Error: Invalid arguments. Try './my_torch_analyzer --help'\n";
        return 84;
    }

    const std::string& loadFile = positional[0];
    const std::string& chessFile = positional[1];
    const std::string targetSave = saveFile.empty() ? loadFile : saveFile;

    try {
        Network net = loadNetwork(loadFile);

        if (predictMode) {
            runPredict(net, chessFile);
        } else {
            runTrain(net, chessFile, targetSave);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 84;
    }

    return 0;
}
