#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rainbow_common.hpp"

namespace rainbow {

void generate_tables_sequential(const std::vector<uint32_t>& start_keys, const Config& cfg,
                                std::vector<Table>& tables) {
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);
    const size_t expected = static_cast<size_t>(cfg.table_count) * cfg.chains_per_table;
    if (start_keys.size() != expected) {
        throw std::invalid_argument("start-key count does not match table_count * chains_per_table");
    }

    tables.resize(cfg.table_count);
    for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
        Table& table = tables[table_id];
        table.table_id = table_id;
        table.records.resize(cfg.chains_per_table);
        const size_t base = static_cast<size_t>(table_id) * cfg.chains_per_table;
        for (uint32_t chain = 0; chain < cfg.chains_per_table; ++chain) {
            uint32_t start_key = start_keys[base + chain];
            table.records[chain] = ChainRecord{
                start_key,
                generate_chain(start_key, table_id, cfg.chain_length, cfg.seed, mask),
            };
        }
    }
}

void sort_tables(std::vector<Table>& tables) {
    for (Table& table : tables) {
        std::sort(table.records.begin(), table.records.end(),
                  [](const ChainRecord& a, const ChainRecord& b) {
                      if (a.endpoint != b.endpoint) return a.endpoint < b.endpoint;
                      return a.start_key < b.start_key;
                  });
    }
}

}  // namespace rainbow
