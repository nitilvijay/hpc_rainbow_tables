#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "rainbow_common.hpp"
#include "test_common.hpp"

namespace {

bool same_record(const rainbow::ChainRecord& a, const rainbow::ChainRecord& b) {
    return a.start_key == b.start_key && a.endpoint == b.endpoint;
}

bool same_tables(const std::vector<rainbow::Table>& a, const std::vector<rainbow::Table>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].records.size() != b[i].records.size()) return false;
        for (size_t j = 0; j < a[i].records.size(); ++j) {
            if (!same_record(a[i].records[j], b[i].records[j])) return false;
        }
    }
    return true;
}

}  // namespace

void test_generation() {
    using namespace rainbow;
    Config cfg;  // defaults: N=2^20, T=256, M=4096, L=4
    const uint32_t count = cfg.table_count * cfg.chains_per_table;
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);

    std::vector<uint32_t> starts = generate_start_keys(count, cfg.keyspace_bits, cfg.seed);
    REQUIRE(starts.size() == count);

    // Globally unique starting keys, all inside the keyspace.
    std::set<uint32_t> unique(starts.begin(), starts.end());
    CHECK(unique.size() == starts.size());
    bool starts_in_range = true;
    for (uint32_t key : starts) starts_in_range = starts_in_range && key <= mask;
    CHECK(starts_in_range);

    // Reproducible with the same seed, different with another seed.
    std::vector<uint32_t> starts_again = generate_start_keys(count, cfg.keyspace_bits, cfg.seed);
    CHECK(starts_again == starts);
    std::vector<uint32_t> starts_other = generate_start_keys(count, cfg.keyspace_bits, cfg.seed + 1);
    CHECK(starts_other != starts);

    std::vector<Table> tables_a;
    std::vector<Table> tables_b;
    generate_tables_sequential(starts, cfg, tables_a);
    generate_tables_sequential(starts, cfg, tables_b);
    CHECK(same_tables(tables_a, tables_b));  // repeatable

    REQUIRE(tables_a.size() == cfg.table_count);
    bool endpoints_in_range = true;
    bool starts_match_slices = true;
    for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
        const Table& table = tables_a[table_id];
        CHECK(table.table_id == table_id);
        REQUIRE(table.records.size() == cfg.chains_per_table);
        for (uint32_t chain = 0; chain < cfg.chains_per_table; ++chain) {
            endpoints_in_range = endpoints_in_range && table.records[chain].endpoint <= mask;
            starts_match_slices =
                starts_match_slices &&
                (table.records[chain].start_key ==
                 starts[static_cast<size_t>(table_id) * cfg.chains_per_table + chain]);
        }
    }
    CHECK(endpoints_in_range);
    CHECK(starts_match_slices);

    // Sorting must preserve every record, including duplicate endpoints.
    std::vector<std::vector<ChainRecord>> before;
    for (const Table& table : tables_a) before.push_back(table.records);

    sort_tables(tables_a);
    bool sorted = true;
    uint64_t duplicate_endpoints = 0;
    for (const Table& table : tables_a) {
        for (size_t i = 1; i < table.records.size(); ++i) {
            const ChainRecord& prev = table.records[i - 1];
            const ChainRecord& cur = table.records[i];
            if (cur.endpoint < prev.endpoint ||
                (cur.endpoint == prev.endpoint && cur.start_key < prev.start_key)) {
                sorted = false;
            }
            if (cur.endpoint == prev.endpoint) ++duplicate_endpoints;
        }
    }
    CHECK(sorted);

    auto key = [](const ChainRecord& r) {
        return std::make_pair(r.endpoint, r.start_key);
    };
    bool multiset_preserved = true;
    for (size_t t = 0; t < before.size(); ++t) {
        std::sort(before[t].begin(), before[t].end(),
                  [&](const ChainRecord& a, const ChainRecord& b) { return key(a) < key(b); });
        if (before[t].size() != tables_a[t].records.size()) {
            multiset_preserved = false;
            continue;
        }
        for (size_t i = 0; i < before[t].size(); ++i) {
            multiset_preserved = multiset_preserved && same_record(before[t][i], tables_a[t].records[i]);
        }
    }
    CHECK(multiset_preserved);
    // Duplicate endpoints occur naturally; the diagnostic counts them, and the
    // multiset check above proves they were not discarded.
    std::printf("  duplicate endpoint records (adjacent): %llu\n",
                static_cast<unsigned long long>(duplicate_endpoints));
    for (const Table& table : tables_a) {
        std::set<uint32_t> distinct;
        for (const ChainRecord& record : table.records) distinct.insert(record.endpoint);
        std::printf("  table %u: %zu distinct endpoints out of %zu records\n", table.table_id,
                    distinct.size(), table.records.size());
    }
}
