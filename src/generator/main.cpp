#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#include "io/Config.hpp"
#include "io/ModelIO.hpp"

namespace {
    void printHelp()
    {
        std::cout
            << "USAGE\n"
            << "\t./my_torch_generator [--out DIR] config_file_1 nb_1 [config_file_2 nb_2...]\n\n"
            << "DESCRIPTION\n"
            << "\tconfig_file_i\tConfiguration file containing description of a neural network we want to\n"
            << "generate.\n"
            << "\tnb_i\t\tNumber of neural networks to generate based on the configuration file.\n"
            << "\t--out DIR\tDirectory to write the generated networks to (default: models/).\n";
    }

    std::string stripExtension(const std::string& path)
    {
        const std::size_t slash = path.find_last_of("/\\");
        const std::string filename =
            (slash == std::string::npos) ? path : path.substr(slash + 1);
        const std::size_t dot = filename.find_last_of('.');

        return (dot == std::string::npos) ? filename : filename.substr(0, dot);
    }
}

int main(int argc, char **argv)
{
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        printHelp();
        return 0;
    }

    std::filesystem::path outDir = "models";
    int first = 1;
    if (argc >= 3 && std::string(argv[1]) == "--out") {
        outDir = argv[2];
        first = 3;
    }

    if (argc - first < 2 || (argc - first) % 2 != 0) {
        std::cerr << "Invalid arguments. Try './my_torch_generator --help'\n";
        return 84;
    }

    try {
        std::filesystem::create_directories(outDir);

        for (int i = first; i < argc; i += 2) {
            const std::string configPath = argv[i];
            const int count = std::stoi(argv[i + 1]);

            if (count <= 0) {
                throw std::runtime_error("Number of networks must be positive");
            }

            const std::string baseName = stripExtension(configPath);

            for (int n = 1; n <= count; ++n) {
                Network net = createFromConfig(configPath);
                const std::filesystem::path outPath =
                    outDir / (baseName + "_" + std::to_string(n) + ".nn");
                saveNetwork(net, outPath.string());
                std::cout << "Generated " << outPath.string() << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 84;
    }

    return 0;
}
