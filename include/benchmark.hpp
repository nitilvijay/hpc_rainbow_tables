#pragma once

#include <string>

#include "config.hpp"

namespace rainbow {

// Runs the requested benchmark matrix and writes one CSV row per measured
// repetition to results/raw/. Returns 0 on success.
int run_benchmark(const Config& cfg);

// Human-readable CPU model string (used in CSV rows).
std::string detect_hardware();

}  // namespace rainbow
