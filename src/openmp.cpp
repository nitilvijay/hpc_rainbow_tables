#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rainbow_common.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rainbow {

bool openmp_enabled() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

int max_openmp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void generate_tables_openmp(const std::vector<uint32_t>& start_keys, const Config& cfg,
                            std::vector<Table>& tables, int thread_count) {
    const size_t expected = static_cast<size_t>(cfg.table_count) * cfg.chains_per_table;
    if (start_keys.size() != expected) {
        throw std::invalid_argument("start-key count does not match table_count * chains_per_table");
    }
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);
    const uint32_t chains_per_table = cfg.chains_per_table;

    tables.resize(cfg.table_count);
    for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
        tables[table_id].table_id = table_id;
        tables[table_id].records.resize(chains_per_table);
    }

    const long long total = static_cast<long long>(expected);

#ifdef _OPENMP
    if (thread_count > 0) omp_set_num_threads(thread_count);
#pragma omp parallel for schedule(static)
#endif
    for (long long chain_id = 0; chain_id < total; ++chain_id) {
        const uint32_t table_id = static_cast<uint32_t>(chain_id / chains_per_table);
        const uint32_t chain_index = static_cast<uint32_t>(chain_id % chains_per_table);
        const uint32_t start_key = start_keys[static_cast<size_t>(chain_id)];
        tables[table_id].records[chain_index] = ChainRecord{
            start_key,
            generate_chain(start_key, table_id, cfg.chain_length, cfg.seed, mask),
        };
    }
    (void)thread_count;
}

BatchResult lookup_openmp(const std::vector<Table>& tables, const std::vector<uint32_t>& targets,
                          const Config& cfg, int thread_count) {
    const size_t per_target = static_cast<size_t>(cfg.table_count) * cfg.chain_length;
    std::vector<TaskResult> tasks(targets.size() * per_target);
    const long long total = static_cast<long long>(tasks.size());

#ifdef _OPENMP
    if (thread_count > 0) omp_set_num_threads(thread_count);
#pragma omp parallel for schedule(static)
#endif
    for (long long task_index = 0; task_index < total; ++task_index) {
        const size_t b = static_cast<size_t>(task_index) / per_target;
        const size_t within = static_cast<size_t>(task_index) % per_target;
        const uint32_t table_id = static_cast<uint32_t>(within / cfg.chain_length);
        const uint32_t position = static_cast<uint32_t>(within % cfg.chain_length);
        tasks[static_cast<size_t>(task_index)] =
            run_lookup_task(tables[table_id], targets[b], position, cfg);
    }
    (void)thread_count;

    return aggregate_tasks(tasks, targets, cfg.table_count, cfg.chain_length);
}

}  // namespace rainbow
