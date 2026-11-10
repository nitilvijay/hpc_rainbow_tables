#include <cstdint>
#include <vector>

#include "rainbow_common.hpp"
#include "test_common.hpp"

#ifdef RAINBOW_HAS_CUDA
#include "rainbow_cuda.hpp"
#endif

namespace {

bool same_tables(const std::vector<rainbow::Table>& a, const std::vector<rainbow::Table>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].records.size() != b[i].records.size()) return false;
        for (size_t j = 0; j < a[i].records.size(); ++j) {
            if (a[i].records[j].start_key != b[i].records[j].start_key ||
                a[i].records[j].endpoint != b[i].records[j].endpoint) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

void test_equivalence() {
    using namespace rainbow;
    Config cfg;
    const uint32_t count = cfg.table_count * cfg.chains_per_table;
    std::vector<uint32_t> starts = generate_start_keys(count, cfg.keyspace_bits, cfg.seed);

    std::vector<Table> sequential;
    generate_tables_sequential(starts, cfg, sequential);
    sort_tables(sequential);

    if (openmp_enabled()) {
        for (int threads : {1, 2, 4}) {
            std::vector<Table> openmp;
            generate_tables_openmp(starts, cfg, openmp, threads);
            sort_tables(openmp);
            CHECK(same_tables(sequential, openmp));
        }
        std::printf("  sequential == OpenMP (1,2,4 threads)\n");
    } else {
        std::printf("  OpenMP not enabled; skipping CPU equivalence check\n");
    }

#ifdef RAINBOW_HAS_CUDA
    if (cuda::available()) {
        std::vector<ChainRecord> records;
        double kernel_ms = 0;
        double end_to_end_ms = 0;
        cuda::generate_records(starts, cfg, records, 256, kernel_ms, end_to_end_ms);
        std::vector<Table> gpu(cfg.table_count);
        for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
            gpu[table_id].table_id = table_id;
            const size_t base = static_cast<size_t>(table_id) * cfg.chains_per_table;
            gpu[table_id].records.assign(records.begin() + base,
                                         records.begin() + base + cfg.chains_per_table);
        }
        sort_tables(gpu);
        CHECK(same_tables(sequential, gpu));
        std::printf("  sequential == CUDA (kernel %.3f ms)\n", kernel_ms);

        // Also compare lookup results for a small hit batch.
        std::vector<uint32_t> targets;
        for (uint32_t b = 0; b < 16; ++b) {
            uint32_t table_id = b % cfg.table_count;
            uint32_t chain = (b * 131u) % cfg.chains_per_table;
            uint32_t position = (b * 17u) % cfg.chain_length;
            uint32_t start = starts[static_cast<size_t>(table_id) * cfg.chains_per_table + chain];
            uint32_t key = chain_key_at(start, table_id, position, cfg.seed,
                                        keyspace_mask(cfg.keyspace_bits));
            targets.push_back(toy_encrypt(key, kPlaintext));
        }
        BatchResult cpu_result = lookup_sequential(sequential, targets, cfg);

        double upload_ms = 0;
        cuda::DeviceTables* device_tables = cuda::upload_tables(sequential, cfg, upload_ms);
        double lookup_kernel_ms = 0;
        double lookup_e2e_ms = 0;
        auto tasks = cuda::lookup_batch(device_tables, targets, cfg, 256, lookup_kernel_ms,
                                        lookup_e2e_ms);
        BatchResult gpu_result =
            aggregate_tasks(tasks, targets, cfg.table_count, cfg.chain_length);
        cuda::free_tables(device_tables);

        CHECK(cpu_result.recovered_targets == gpu_result.recovered_targets);
        CHECK(cpu_result.verifications == gpu_result.verifications);
        for (size_t i = 0; i < targets.size(); ++i) {
            CHECK(cpu_result.targets[i].recovered == gpu_result.targets[i].recovered);
            if (cpu_result.targets[i].recovered) {
                CHECK(cpu_result.targets[i].recovered_key == gpu_result.targets[i].recovered_key);
            }
        }
        std::printf("  CUDA lookup matches sequential lookup\n");
    } else {
        std::printf("  No CUDA device; skipping GPU equivalence check\n");
    }
#else
    std::printf("  CUDA not built; skipping GPU equivalence check\n");
#endif
}
