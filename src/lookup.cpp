#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rainbow_common.hpp"
#include "table.hpp"

namespace rainbow {

bool verify_candidate(uint32_t table_id, uint32_t start_key, uint32_t position,
                      uint32_t target_ciphertext, uint32_t master_seed, uint32_t mask,
                      uint32_t chain_length, uint32_t& recovered_key) {
    if (position >= chain_length) return false;

    uint32_t key = start_key;
    for (uint32_t i = 0; i < position; ++i) {
        key = chain_step(key, table_id, i, master_seed, mask);
    }

    if (toy_encrypt(key, kPlaintext) == target_ciphertext) {
        recovered_key = key;
        return true;
    }
    return false;
}

TaskResult run_lookup_task(const Table& table, uint32_t target_ciphertext, uint32_t position,
                           const Config& cfg) {
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);
    TaskResult result{0u, 0u, 0u, 0u};

    // Step A: build the candidate endpoint by applying the assumed reduction at
    // `position` and then completing the chain suffix.
    uint32_t candidate = reduce_ciphertext(target_ciphertext, table.table_id, position, cfg.seed, mask);
    for (uint32_t i = position + 1; i < cfg.chain_length; ++i) {
        candidate = chain_step(candidate, table.table_id, i, cfg.seed, mask);
    }

    // Step B: all records whose stored endpoint equals the candidate.
    auto range = endpoint_range(table, candidate);
    for (auto record = range.first; record != range.second; ++record) {
        ++result.endpoint_matches;
        ++result.verifications;

        // Step C: regenerate and verify; never trust an endpoint match alone.
        uint32_t recovered_key = 0;
        if (verify_candidate(table.table_id, record->start_key, position, target_ciphertext,
                             cfg.seed, mask, cfg.chain_length, recovered_key)) {
            if (result.successes == 0) result.recovered_key = recovered_key;
            ++result.successes;
        }
    }
    return result;
}

BatchResult aggregate_tasks(const std::vector<TaskResult>& tasks,
                            const std::vector<uint32_t>& targets, uint32_t table_count,
                            uint32_t chain_length) {
    const size_t per_target = static_cast<size_t>(table_count) * chain_length;
    if (tasks.size() != targets.size() * per_target) {
        throw std::invalid_argument("task result count does not match batch * tables * chain_length");
    }

    BatchResult batch;
    batch.targets.resize(targets.size());
    for (size_t b = 0; b < targets.size(); ++b) {
        TargetResult& target = batch.targets[b];
        target.target_ciphertext = targets[b];
        const TaskResult* base = tasks.data() + b * per_target;
        for (size_t t = 0; t < per_target; ++t) {
            const TaskResult& task = base[t];
            target.endpoint_matches += task.endpoint_matches;
            target.verifications += task.verifications;
            target.successes += task.successes;
            if (task.successes > 0 && !target.recovered) {
                target.recovered = true;
                target.recovered_key = task.recovered_key;
            }
        }
        target.false_alarms = target.verifications - target.successes;
        batch.endpoint_matches += target.endpoint_matches;
        batch.verifications += target.verifications;
        batch.false_alarms += target.false_alarms;
        if (target.recovered) ++batch.recovered_targets;
    }
    return batch;
}

BatchResult lookup_sequential(const std::vector<Table>& tables, const std::vector<uint32_t>& targets,
                              const Config& cfg) {
    const size_t per_target = static_cast<size_t>(cfg.table_count) * cfg.chain_length;
    std::vector<TaskResult> tasks(targets.size() * per_target);

    for (size_t b = 0; b < targets.size(); ++b) {
        for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
            for (uint32_t position = 0; position < cfg.chain_length; ++position) {
                size_t index = b * per_target + static_cast<size_t>(table_id) * cfg.chain_length +
                               position;
                tasks[index] = run_lookup_task(tables[table_id], targets[b], position, cfg);
            }
        }
    }
    return aggregate_tasks(tasks, targets, cfg.table_count, cfg.chain_length);
}

}  // namespace rainbow
