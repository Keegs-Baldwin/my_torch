#pragma once

#include <string>

#include "nn/Network.hpp"


void saveNetwork(const Network& network, const std::string& path);

// Rebuild
Network loadNetwork(const std::string& path);

