#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"
#include "reduction.hpp"
#include "toy_cipher.hpp"

namespace rainbow {

struct ChainRecord {
    uint32_t start_key;
    uint32_t endpoint;
};
static_assert(sizeof(ChainRecord) == 8, "ChainRecord must occupy exactly 8 bytes");

struct Table {
    uint32_t table_id = 0;
    std::vector<ChainRecord> records;  // sorted by (endpoint, start_key)
};

// Result of one independent lookup task (target, table, assumed position).
// POD layout shared with CUDA.
struct TaskResult {
    uint32_t recovered_key;
    uint32_t successes;         // verified recoveries for this task
    uint32_t endpoint_matches;  // records whose endpoint matched
    uint32_t verifications;     // records regenerated and checked
};

struct TargetResult {
    uint32_t target_ciphertext = 0;
    uint32_t recovered_key = 0;
    bool recovered = false;
    uint64_t endpoint_matches = 0;
    uint64_t verifications = 0;
    uint64_t successes = 0;
    uint64_t false_alarms = 0;
};

struct BatchResult {
    std::vector<TargetResult> targets;
    uint64_t recovered_targets = 0;
    uint64_t endpoint_matches = 0;
    uint64_t verifications = 0;
    uint64_t false_alarms = 0;

    double success_rate() const {
        return targets.empty()
                   ? 0.0
                   : static_cast<double>(recovered_targets) / static_cast<double>(targets.size());
    }
};

// One chain transformation: key -> R(E(key)).
RAINBOW_HD inline uint32_t chain_step(uint32_t key, uint32_t table_id, uint32_t position,
                                      uint32_t master_seed, uint32_t mask) {
    uint32_t ciphertext = toy_encrypt(key, kPlaintext);
    return reduce_ciphertext(ciphertext, table_id, position, master_seed, mask);
}

RAINBOW_HD inline uint32_t generate_chain(uint32_t start_key, uint32_t table_id,
                                          uint32_t chain_length, uint32_t master_seed,
                                          uint32_t mask) {
    uint32_t key = start_key;
    for (uint32_t position = 0; position < chain_length; ++position) {
        key = chain_step(key, table_id, position, master_seed, mask);
    }
    return key;
}

// Key at a given position of a chain, starting from its start key.
inline uint32_t chain_key_at(uint32_t start_key, uint32_t table_id, uint32_t position,
                             uint32_t master_seed, uint32_t mask) {
    uint32_t key = start_key;
    for (uint32_t i = 0; i < position; ++i) {
        key = chain_step(key, table_id, i, master_seed, mask);
    }
    return key;
}

// ---------------------------------------------------------------------------
// Key dataset + target dataset (src/key_generation.cpp)
// ---------------------------------------------------------------------------
std::vector<uint32_t> generate_start_keys(uint32_t count, uint32_t keyspace_bits, uint32_t seed);
void save_start_keys(const std::string& path, const std::vector<uint32_t>& keys);
std::vector<uint32_t> load_start_keys(const std::string& path, uint32_t expected_count);

// Build target ciphertexts. `original_keys` (optional) receives the key used to
// produce each ciphertext; `is_hit` flags guaranteed-hit targets.
std::vector<uint32_t> make_targets(const Config& cfg, const std::vector<uint32_t>& start_keys,
                                   std::vector<uint32_t>* original_keys, std::vector<uint8_t>* is_hit);

// ---------------------------------------------------------------------------
// Generation, sorting, lookup (src/sequential.cpp, src/openmp.cpp, src/lookup.cpp)
// ---------------------------------------------------------------------------
void generate_tables_sequential(const std::vector<uint32_t>& start_keys, const Config& cfg,
                                std::vector<Table>& tables);
void generate_tables_openmp(const std::vector<uint32_t>& start_keys, const Config& cfg,
                            std::vector<Table>& tables, int thread_count);

void sort_tables(std::vector<Table>& tables);

bool verify_candidate(uint32_t table_id, uint32_t start_key, uint32_t position,
                      uint32_t target_ciphertext, uint32_t master_seed, uint32_t mask,
                      uint32_t chain_length, uint32_t& recovered_key);

// One independent lookup task: (target ciphertext, table, assumed position).
TaskResult run_lookup_task(const Table& table, uint32_t target_ciphertext, uint32_t position,
                           const Config& cfg);

BatchResult lookup_sequential(const std::vector<Table>& tables, const std::vector<uint32_t>& targets,
                              const Config& cfg);
BatchResult lookup_openmp(const std::vector<Table>& tables, const std::vector<uint32_t>& targets,
                          const Config& cfg, int thread_count);

// Aggregate per-task results (same layout used by the CUDA kernels).
BatchResult aggregate_tasks(const std::vector<TaskResult>& tasks, const std::vector<uint32_t>& targets,
                            uint32_t table_count, uint32_t chain_length);

bool openmp_enabled();
int max_openmp_threads();

}  // namespace rainbow
