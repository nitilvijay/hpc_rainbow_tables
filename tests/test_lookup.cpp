#include <cstdint>
#include <iterator>
#include <vector>

#include "rainbow_common.hpp"
#include "table.hpp"
#include "test_common.hpp"

void test_lookup() {
    using namespace rainbow;
    Config cfg;  // defaults, but a small lookup batch keeps the test quick
    cfg.batch_size = 64;
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);
    const uint32_t count = cfg.table_count * cfg.chains_per_table;

    std::vector<uint32_t> starts = generate_start_keys(count, cfg.keyspace_bits, cfg.seed);
    std::vector<Table> tables;
    generate_tables_sequential(starts, cfg, tables);
    sort_tables(tables);

    // --- Guaranteed-hit targets taken from real chain positions ---------------
    const uint32_t hits = 8;
    std::vector<uint32_t> hit_targets;
    std::vector<uint32_t> hit_keys;
    for (uint32_t b = 0; b < hits; ++b) {
        uint32_t table_id = b % cfg.table_count;
        uint32_t chain = (b * 977u) % cfg.chains_per_table;
        uint32_t position = (b * 37u) % cfg.chain_length;
        uint32_t start = starts[static_cast<size_t>(table_id) * cfg.chains_per_table + chain];
        uint32_t key = chain_key_at(start, table_id, position, cfg.seed, mask);
        hit_targets.push_back(toy_encrypt(key, kPlaintext));
        hit_keys.push_back(key);
    }

    BatchResult hit_result = lookup_sequential(tables, hit_targets, cfg);
    CHECK(hit_result.recovered_targets == hits);
    for (size_t i = 0; i < hit_targets.size(); ++i) {
        CHECK(hit_result.targets[i].recovered);
        CHECK(toy_encrypt(hit_result.targets[i].recovered_key, kPlaintext) == hit_targets[i]);
        CHECK(hit_result.targets[i].recovered_key == hit_keys[i]);
    }

    // --- Random-key targets: every reported key must verify -------------------
    Config random_cfg = cfg;
    random_cfg.target_mode = "random";
    std::vector<uint32_t> original_keys;
    std::vector<uint32_t> random_targets =
        make_targets(random_cfg, starts, &original_keys, nullptr);
    BatchResult random_result = lookup_sequential(tables, random_targets, cfg);

    uint64_t recovered_count = 0;
    for (const TargetResult& result : random_result.targets) {
        if (!result.recovered) continue;
        ++recovered_count;
        CHECK(toy_encrypt(result.recovered_key, kPlaintext) == result.target_ciphertext);
    }
    CHECK(recovered_count == random_result.recovered_targets);
    CHECK(random_result.false_alarms + random_result.recovered_targets <=
          random_result.verifications + random_result.recovered_targets);
    CHECK(random_result.verifications >= random_result.recovered_targets);
    std::printf("  random-key recovery: %llu/%zu (%.2f%%), verifications=%llu, false alarms=%llu\n",
                static_cast<unsigned long long>(random_result.recovered_targets),
                random_targets.size(), 100.0 * random_result.success_rate(),
                static_cast<unsigned long long>(random_result.verifications),
                static_cast<unsigned long long>(random_result.false_alarms));

    // --- Verification rejects a wrong start key -------------------------------
    uint32_t table_id = 0;
    uint32_t start = starts[0];
    uint32_t position = 5;
    uint32_t key = chain_key_at(start, table_id, position, cfg.seed, mask);
    uint32_t target = toy_encrypt(key, kPlaintext);
    uint32_t recovered = 0;
    CHECK(verify_candidate(table_id, start, position, target, cfg.seed, mask, cfg.chain_length,
                           recovered));
    CHECK(recovered == key);
    uint32_t wrong_start = (start + 1u) & mask;
    CHECK(!verify_candidate(table_id, wrong_start, position, target, cfg.seed, mask,
                            cfg.chain_length, recovered));

    // --- Duplicate endpoints are all returned by the endpoint index -----------
    Table duplicates;
    duplicates.table_id = 0;
    duplicates.records = {{1u, 100u}, {2u, 100u}, {4u, 100u}, {3u, 200u}};
    auto range = endpoint_range(duplicates, 100u);
    CHECK(std::distance(range.first, range.second) == 3);
    auto missing = endpoint_range(duplicates, 999u);
    CHECK(missing.first == missing.second);
}
