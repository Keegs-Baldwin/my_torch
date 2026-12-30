#pragma once

#include <string>

#include "nn/Network.hpp"

// Generate a new random network from a .conf configuration file
Network createFromConfig(const std::string& configPath);

// Write a network's hyperparameters (not its weights) as a .conf file
void saveConfig(const Network& network, const std::string& configPath);
