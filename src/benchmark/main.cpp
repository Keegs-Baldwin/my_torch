#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "chess/Chess.hpp"
#include "io/ModelIO.hpp"
#include "nn/Loss.hpp"
#include "nn/Network.hpp"
#include "nn/Trainer.hpp"

namespace fs = std::filesystem;

namespace {
    struct EvalMetrics {
        double avgLoss = 0.0;
        double accBin = 0.0;
        double accFull = 0.0;
        double accColor = 0.0;
        std::size_t cBin = 0;
        std::size_t cFull = 0;
        std::size_t cColor = 0;
        std::size_t total = 0;
        double elapsedMs = 0.0;
    };

    void printHelp()
    {
        std::cout
            << "USAGE\n"
            << "\t./my_torch_benchmark [--train TRAINFILE] [--save SAVEFILE] [--date YYYY-MM-DD] "
            << "<model_file.nn> <version_name> [notes] [eval_chessfile]\n\n"
            << "DESCRIPTION\n"
            << "\t--train TRAINFILE\tTrain the model on TRAINFILE before benchmarking and log\n"
            << "\t\t\t\tper-epoch curves to benchmarks/logs/<version_name>.csv.\n"
            << "\t--save SAVEFILE\t\tAlso save the trained network to SAVEFILE.\n"
            << "\t--date YYYY-MM-DD\tOverride the date recorded in the benchmark tables.\n\n"
            << "\tEvaluates the neural network on eval_chessfile (default: tests/test.txt),\n"
            << "\tarchives the model in benchmarks/models/<version_name>.nn,\n"
            << "\tand updates benchmarks/RESULTS.md and benchmarks/results.csv.\n";
    }

    EvalMetrics evaluateNetwork(
        Network& net,
        const std::vector<ChessSample>& samples
    )
    {
        EvalMetrics m{};
        m.total = samples.size();
        const std::size_t inSize = net.getInputSize();
        const std::size_t outSize = net.getOutputSize();
        double totalLoss = 0.0;

        const auto t0 = std::chrono::steady_clock::now();

        for (const ChessSample& sample : samples) {
            const std::vector<double> inputs =
                encodeFEN(sample.board, sample.turn, inSize);
            const std::vector<double> outputs = net.predict(inputs);
            const std::string pred = decodeLabel(outputs);

            const std::vector<double> targets =
                encodeLabel(sample.label, outSize);
            totalLoss += calculateLoss(outputs, targets, net.getLoss());

            const std::string predBase = pred.substr(0, pred.find(' '));
            const std::string labelBase =
                sample.label.substr(0, sample.label.find(' '));

            if ((predBase == "Nothing") == (labelBase == "Nothing")) {
                ++m.cBin;
            }
            if (predBase == labelBase) {
                ++m.cFull;
            }
            if (pred == sample.label) {
                ++m.cColor;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        m.elapsedMs =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        const double n = static_cast<double>(samples.size());
        m.avgLoss = totalLoss / n;
        m.accBin = (static_cast<double>(m.cBin) / n) * 100.0;
        m.accFull = (static_cast<double>(m.cFull) / n) * 100.0;
        m.accColor = (static_cast<double>(m.cColor) / n) * 100.0;
        return m;
    }

    void trainAndLogEpochs(
        Network& net,
        const std::string& trainFile,
        const std::vector<ChessSample>& evalSamples,
        const std::string& logCsvPath
    )
    {
        std::vector<ChessSample> trainSet = loadChessFile(trainFile, true);
        Trainer trainer(net);

        // Validation is taken from the TRAIN file, never from the test file,
        // so the test score stays an honest measure of unseen boards.
        std::vector<ChessSample> validationSet;
        if (trainer.earlyStoppingEnabled()) {
            validationSet = splitValidation(trainSet, net.getValSplit());
        }

        const std::size_t inSize = net.getInputSize();
        const std::size_t outSize = net.getOutputSize();
        const SampleProvider trainData = makeSampleProvider(trainSet, inSize, outSize);
        const SampleProvider validationData =
            makeSampleProvider(validationSet, inSize, outSize);
        const int epochs = trainer.getEpochs();

        std::ofstream logOut(logCsvPath);
        if (!logOut) {
            throw std::runtime_error("Cannot open log file: " + logCsvPath);
        }
        // val_loss is the last column (left empty when early stopping is off)
        // so scripts reading the older columns by position keep working.
        logOut << "epoch,train_loss,test_loss,acc_check_nothing,acc_full,acc_full_color,val_loss\n";

        trainer.train(
            net,
            trainSet.size(),
            trainData,
            validationSet.size(),
            validationData,
            nullptr,
            [&](int epoch, double avgTrainLoss, std::optional<double> valLoss) {
                const EvalMetrics eval = evaluateNetwork(net, evalSamples);

                logOut << (epoch + 1) << ","
                       << std::fixed << std::setprecision(6)
                       << avgTrainLoss << "," << eval.avgLoss << ","
                       << std::setprecision(2)
                       << eval.accBin << "," << eval.accFull << "," << eval.accColor << ",";

                std::cout << "\rEpoch " << (epoch + 1) << "/" << epochs
                          << " - train_loss: " << std::setprecision(4) << avgTrainLoss
                          << " - test_loss: " << eval.avgLoss
                          << " - acc_full: " << std::setprecision(2) << eval.accFull << "%"
                          << " - lr: " << net.getLearningRateAt(epoch);

                if (valLoss.has_value()) {
                    logOut << std::setprecision(6) << *valLoss;
                    std::cout << " - val_loss: " << std::setprecision(4) << *valLoss;
                }
                logOut << '\n' << std::flush;
                std::cout << std::flush;
            }
        );

        if (trainer.stoppedEarly()) {
            std::cout << "\nEarly stopping: val_loss has not improved for "
                      << trainer.getPatience() << " epochs";
        }
        std::cout << '\n';

        if (trainer.earlyStoppingEnabled()) {
            std::cout << "Keeping weights from epoch " << (trainer.getBestEpoch() + 1)
                      << " (val_loss " << trainer.getBestLoss() << ")\n";
        }
    }

    std::string todayDateString()
    {
        const std::time_t now = std::time(nullptr);
        std::tm tmNow{};
        localtime_r(&now, &tmNow);
        std::ostringstream oss;
        oss << std::put_time(&tmNow, "%Y-%m-%d");
        return oss.str();
    }

    std::string buildArchString(const Network& net)
    {
        const auto& layers = net.getLayers();
        std::ostringstream oss;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (i > 0) {
                oss << " -> ";
            }
            oss << layers[i].outSize;
        }
        return oss.str();
    }

    std::size_t countParameters(const Network& net)
    {
        std::size_t total = 0;
        for (const Layer& layer : net.getLayers()) {
            total += layer.weights.size() + layer.biases.size();
        }
        return total;
    }

    void updateMarkdownTable(
        const std::string& mdPath,
        const std::string& versionName,
        const std::string& row
    )
    {
        std::vector<std::string> lines;
        if (fs::exists(mdPath)) {
            std::ifstream in(mdPath);
            std::string line;
            while (std::getline(in, line)) {
                lines.push_back(line);
            }
        } else {
            lines = {
                "# Model Performance Benchmarks",
                "",
                "This document tracks model versions, hyperparameters, and evaluation accuracy across all three Epitech Moulinette evaluation suites:",
                "- **01 - Check/Nothing**: Binary accuracy (`Check` vs `Nothing`)",
                "- **02 - Full**: 3-class accuracy (`Nothing`, `Check`, `Checkmate`)",
                "- **03 - Full + Color**: 5-class accuracy (`Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`)",
                "",
                "## Results Table",
                "",
                "| Version | Date | Architecture | Params | Loss | LR | Epochs | Batch | 01 Check/Nothing | 02 Full (3-Class) | 03 Full+Color (5-Class) | Time (ms) | Notes |",
                "| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
            };
        }

        const std::string prefix = "| `" + versionName + "` |";
        bool updated = false;
        for (std::string& line : lines) {
            if (line.rfind(prefix, 0) == 0) {
                line = row;
                updated = true;
                break;
            }
        }
        if (!updated) {
            lines.push_back(row);
        }

        std::ofstream out(mdPath);
        for (const std::string& line : lines) {
            out << line << '\n';
        }
    }

    void updateCsvTable(
        const std::string& csvPath,
        const std::string& versionName,
        const std::string& row
    )
    {
        std::vector<std::string> lines;
        if (fs::exists(csvPath)) {
            std::ifstream in(csvPath);
            std::string line;
            while (std::getline(in, line)) {
                lines.push_back(line);
            }
        } else {
            lines = {
                "version,date,architecture,params,loss,lr,epochs,batch_size,acc_check_nothing,acc_full,acc_full_color,time_ms,notes"
            };
        }

        const std::string prefix = versionName + ",";
        bool updated = false;
        for (std::string& line : lines) {
            if (line.rfind(prefix, 0) == 0) {
                line = row;
                updated = true;
                break;
            }
        }
        if (!updated) {
            lines.push_back(row);
        }

        std::ofstream out(csvPath);
        for (const std::string& line : lines) {
            out << line << '\n';
        }
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        printHelp();
        return 0;
    }

    std::string dateStr = todayDateString();
    std::string trainFile;
    std::string saveFile;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--date") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --date requires YYYY-MM-DD\n";
                return 84;
            }
            dateStr = argv[++i];
        } else if (arg == "--train") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --train requires a training file\n";
                return 84;
            }
            trainFile = argv[++i];
        } else if (arg == "--save") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --save requires a filename\n";
                return 84;
            }
            saveFile = argv[++i];
        } else {
            positional.push_back(arg);
        }
    }

    if (positional.size() < 2 || positional.size() > 4) {
        std::cerr << "Error: Invalid arguments. Try './my_torch_benchmark --help'\n";
        return 84;
    }

    const std::string modelPath = positional[0];
    const std::string versionName = positional[1];
    const std::string notes = (positional.size() >= 3) ? positional[2] : "-";
    const std::string evalFile = (positional.size() >= 4) ? positional[3] : "tests/test.txt";

    try {
        fs::create_directories("benchmarks/models");
        fs::create_directories("benchmarks/logs");
        fs::create_directories("benchmarks/plots");

        Network net = loadNetwork(modelPath);
        const std::vector<ChessSample> samples = loadChessFile(evalFile, true);
        const std::string archivePath = "benchmarks/models/" + versionName + ".nn";
        const std::string logCsvPath = "benchmarks/logs/" + versionName + ".csv";

        if (!trainFile.empty()) {
            trainAndLogEpochs(net, trainFile, samples, logCsvPath);
            saveNetwork(net, archivePath);
            if (!saveFile.empty()) {
                saveNetwork(net, saveFile);
            }
        } else {
            if (!fs::exists(archivePath) ||
                !fs::equivalent(modelPath, archivePath)) {
                fs::copy_file(
                    modelPath,
                    archivePath,
                    fs::copy_options::overwrite_existing
                );
            }
        }

        const EvalMetrics eval = evaluateNetwork(net, samples);
        const double accBin = eval.accBin;
        const double accFull = eval.accFull;
        const double accColor = eval.accColor;
        const double elapsedMs = eval.elapsedMs;
        const std::size_t cBin = eval.cBin;
        const std::size_t cFull = eval.cFull;
        const std::size_t cColor = eval.cColor;

        const std::string arch = buildArchString(net);
        const std::size_t params = countParameters(net);
        const std::string lossStr = lossName(net.getLoss());

        std::ostringstream mdRow;
        mdRow << std::fixed << std::setprecision(2)
              << "| `" << versionName << "` | " << dateStr << " | `" << arch
              << "` | " << params << " | " << lossStr << " | "
              << std::defaultfloat << net.getLearningRate() << " | "
              << net.getEpochs() << " | " << net.getBatchSize()
              << std::fixed << std::setprecision(2)
              << " | **" << accBin << "%** | **" << accFull << "%** | **"
              << accColor << "%** | " << std::setprecision(0) << elapsedMs
              << " ms | " << notes << " |";

        std::ostringstream csvRow;
        csvRow << versionName << "," << dateStr << "," << arch << ","
               << params << "," << lossStr << "," << net.getLearningRate()
               << "," << net.getEpochs() << "," << net.getBatchSize() << ","
               << std::fixed << std::setprecision(2) << accBin << ","
               << accFull << "," << accColor << "," << elapsedMs << ",\""
               << notes << "\"";

        const std::string mdPath = "benchmarks/RESULTS.md";
        const std::string csvPath = "benchmarks/results.csv";
        updateMarkdownTable(mdPath, versionName, mdRow.str());
        updateCsvTable(csvPath, versionName, csvRow.str());

        std::cout << std::fixed << std::setprecision(2)
                  << "Benchmarked '" << versionName << "' on " << samples.size()
                  << " boards (" << evalFile << "):\n"
                  << "  01 - Check/Nothing : " << accBin << "% (" << cBin << "/" << samples.size() << ")\n"
                  << "  02 - Full (3-Class): " << accFull << "% (" << cFull << "/" << samples.size() << ")\n"
                  << "  03 - Full + Color  : " << accColor << "% (" << cColor << "/" << samples.size() << ")\n"
                  << "  Inference Time     : " << std::setprecision(1) << elapsedMs << " ms\n"
                  << "  Saved snapshot     : " << archivePath << "\n"
                  << "  Updated tables     : " << mdPath << ", " << csvPath << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 84;
    }

    return 0;
}
