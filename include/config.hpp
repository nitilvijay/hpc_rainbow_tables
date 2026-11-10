#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rainbow {

// Fixed algorithm constants (defaults; all can be overridden on the command line).
constexpr uint32_t kPlaintext = 0x12345678u;   // fixed known plaintext P
constexpr uint32_t kMasterSeed = 0xC0FFEE12u;  // default reduction-function seed
constexpr uint32_t kDefaultKeyspaceBits = 20;  // keyspace is [0, 2^20)

struct Config {
    std::string mode = "benchmark";      // sequential | openmp | cuda | benchmark
    std::string operation = "all";       // generate | lookup | all
    uint32_t keyspace_bits = kDefaultKeyspaceBits;
    uint32_t chain_length = 256;         // T
    uint32_t chains_per_table = 4096;    // M
    uint32_t table_count = 4;            // L
    uint32_t batch_size = 256;           // number of target ciphertexts
    std::vector<int> threads{1, 2, 4, 8};
    std::vector<int> block_sizes{256, 128, 512};
    uint32_t seed = kMasterSeed;
    int repetitions = 5;
    std::string output_dir = "results";
    std::string start_keys_path;         // load if exists, otherwise generate and save
    std::string target_mode = "random";  // hit | random | mixed
    std::string hardware_label;          // optional explicit label for CSV rows
};

inline uint32_t keyspace_mask(uint32_t bits) {
    return bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
}

}  // namespace rainbow
