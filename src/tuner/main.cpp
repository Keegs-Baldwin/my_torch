#include <algorithm>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess/Chess.hpp"
#include "io/Config.hpp"
#include "io/ModelIO.hpp"
#include "tuner/RandomSearch.hpp"

namespace fs = std::filesystem;

namespace {
    const fs::path OUT_DIR = "models/tuning";

    void printHelp()
    {
        std::cout
            << "USAGE\n"
            << "\t./my_torch_tuner BASE_CONFIG TRAINFILE\n\n"
            << "DESCRIPTION\n"
            << "\tRandom search for the configuration with the lowest validation loss.\n"
            << "\tBASE_CONFIG\tConfig providing everything that is not searched: input and\n"
            << "\t\t\toutput size, loss, output activation, epochs, decay, patience,\n"
            << "\t\t\tval_split.\n"
            << "\tTRAINFILE\tLabelled chessboards. val_split of them are held out for\n"
            << "\t\t\tvalidation. Never pass the test file here.\n\n"
            << "OUTPUT\n"
            << "\t" << OUT_DIR.string() << "/results.csv\tEvery trial, written as soon as it finishes\n"
            << "\t" << OUT_DIR.string() << "/best.conf\tConfiguration of the best network\n"
            << "\t" << OUT_DIR.string() << "/best.nn\tThe best network, trained\n";
    }

    void writeCsvRow(std::ostream& csv, const Trial& trial)
    {
        const OptimizerConfig& opt = trial.params.optimizer;

        csv << trial.stage << ',' << trial.id << ','
            << std::fixed << std::setprecision(6) << trial.valLoss << ','
            << trial.valAccuracy << ','
            << trial.bestEpoch << ',' << trial.epochsRun << ','
            << std::setprecision(1) << trial.seconds << ','
            << formatHiddenLayers(trial.params) << ','
            << activationName(trial.params.activation) << ','
            << trial.params.batchSize << ','
            << optimizerName(opt.type) << ','
            << std::defaultfloat << std::setprecision(6) << trial.params.learningRate << ','
            << opt.beta1 << ',';
        if (opt.type == OptimizerType::Adam) {
            csv << opt.beta2;
        }
        csv << ',' << opt.weightDecay
            << ',' << trial.params.dropout
            << ',' << trial.seed << '\n' << std::flush;
    }

    void printTrial(std::size_t done, std::size_t total, const Trial& trial)
    {
        std::cout << '[' << done << '/' << total << "] stage " << trial.stage
                  << " trial " << trial.id << ": ";

        if (trial.failed()) {
            std::cout << "diverged";
        } else {
            std::cout << std::fixed << "val_loss " << std::setprecision(4) << trial.valLoss
                      << ", val_acc " << std::setprecision(2) << trial.valAccuracy * 100.0 << '%';
        }
        std::cout << std::defaultfloat << std::setprecision(6)
                  << " | " << formatHiddenLayers(trial.params)
                  << ' ' << activationName(trial.params.activation)
                  << ' ' << optimizerName(trial.params.optimizer.type)
                  << " lr=" << trial.params.learningRate
                  << " wd=" << trial.params.optimizer.weightDecay
                  << " drop=" << trial.params.dropout
                  << " batch=" << trial.params.batchSize
                  << " | " << static_cast<int>(trial.seconds) << "s\n" << std::flush;
    }

    void runTuner(const std::string& baseConfigPath, const std::string& trainPath)
    {
        const fs::path csvPath = OUT_DIR / "results.csv";
        const fs::path configPath = OUT_DIR / "best.conf";
        const fs::path modelPath = OUT_DIR / "best.nn";

        if (fs::exists(csvPath)) {
            throw std::runtime_error(
                csvPath.string() + " already exists: move or delete it first"
            );
        }

        const Network base = createFromConfig(baseConfigPath);
        std::vector<ChessSample> trainSet = loadChessFile(trainPath, true);
        const std::vector<ChessSample> validationSet =
            splitValidation(trainSet, base.getValSplit());

        const std::size_t inSize = base.getInputSize();
        const std::size_t outSize = base.getOutputSize();
        SearchData data;
        data.trainCount = trainSet.size();
        data.train = makeSampleProvider(trainSet, inSize, outSize);
        data.validationCount = validationSet.size();
        data.validation = makeSampleProvider(validationSet, inSize, outSize);

        fs::create_directories(OUT_DIR);
        std::ofstream csv(csvPath);
        if (!csv) {
            throw std::runtime_error("Cannot open " + csvPath.string() + " for writing");
        }
        csv << "stage,trial,val_loss,val_accuracy,best_epoch,epochs_run,seconds,"
            << "hidden_layers,activation,batch_size,optimizer,lr,beta1,beta2,weight_decay,dropout,seed\n";

        const SearchOptions options;
        const std::size_t total = options.trials + std::min(options.finalists, options.trials);
        std::size_t done = 0;

        const SearchResult best = runRandomSearch(
            base,
            data,
            options,
            [&](const Trial& trial) {
                writeCsvRow(csv, trial);
                printTrial(++done, total, trial);
            }
        );

        saveNetwork(best.network, modelPath.string());
        saveConfig(best.network, configPath.string());

        std::cout << "\nBest: trial " << best.trial.id
                  << ", val_loss " << best.trial.valLoss
                  << " (" << configPath.string() << ", " << modelPath.string() << ")\n"
                  << "Score it once on the test set:\n"
                  << "  ./my_torch_benchmark " << modelPath.string() << " <version> \"notes\"\n";
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        printHelp();
        return 0;
    }

    if (argc != 3) {
        std::cerr << "Error: Invalid arguments. Try './my_torch_tuner --help'\n";
        return 84;
    }

    try {
        runTuner(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 84;
    }

    return 0;
}
