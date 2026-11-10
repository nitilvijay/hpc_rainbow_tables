#include <algorithm>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "rainbow_common.hpp"

namespace rainbow {
namespace {

// splitmix64: tiny, fully specified PRNG. No implementation-defined behaviour,
// so the same seed produces the same dataset on every machine.
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace

std::vector<uint32_t> generate_start_keys(uint32_t count, uint32_t keyspace_bits, uint32_t seed) {
    if (keyspace_bits == 0 || keyspace_bits > 32) {
        throw std::invalid_argument("keyspace_bits must be in [1, 32]");
    }
    const uint64_t keyspace_size = (keyspace_bits >= 32) ? (1ull << 32) : (1ull << keyspace_bits);
    if (count > keyspace_size) {
        throw std::invalid_argument("requested more unique keys than the keyspace holds");
    }

    std::vector<uint32_t> pool(static_cast<size_t>(keyspace_size));
    std::iota(pool.begin(), pool.end(), 0u);

    // Fisher-Yates with a fixed, portable PRNG.
    uint64_t state = static_cast<uint64_t>(seed) ^ 0x2545F4914F6CDD1Dull;
    for (size_t i = pool.size(); i > 1; --i) {
        uint64_t r = splitmix64(state);
        size_t j = static_cast<size_t>(r % i);
        std::swap(pool[i - 1], pool[j]);
    }

    pool.resize(count);
    return pool;
}

void save_start_keys(const std::string& path, const std::vector<uint32_t>& keys) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write start-key file: " + path);
    }
    const uint32_t magic = 0x5242544Bu;  // "RBTK"
    const uint32_t version = 1;
    const uint32_t count = static_cast<uint32_t>(keys.size());
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(keys.data()),
              static_cast<std::streamsize>(keys.size() * sizeof(uint32_t)));
    if (!out) {
        throw std::runtime_error("failed while writing start-key file: " + path);
    }
}

std::vector<uint32_t> load_start_keys(const std::string& path, uint32_t expected_count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read start-key file: " + path);
    }
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!in || magic != 0x5242544Bu || version != 1) {
        throw std::runtime_error("bad start-key file header: " + path);
    }
    if (count != expected_count) {
        throw std::runtime_error("start-key file has " + std::to_string(count) +
                                 " keys but " + std::to_string(expected_count) + " were expected");
    }
    std::vector<uint32_t> keys(count);
    in.read(reinterpret_cast<char*>(keys.data()),
            static_cast<std::streamsize>(keys.size() * sizeof(uint32_t)));
    if (!in) {
        throw std::runtime_error("truncated start-key file: " + path);
    }
    return keys;
}

namespace {

uint32_t mix_targets(uint64_t& state) {
    return static_cast<uint32_t>(splitmix64(state));
}

}  // namespace

std::vector<uint32_t> make_targets(const Config& cfg, const std::vector<uint32_t>& start_keys,
                                   std::vector<uint32_t>* original_keys,
                                   std::vector<uint8_t>* is_hit) {
    const uint32_t batch = cfg.batch_size;
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);
    const uint64_t keyspace_size = (cfg.keyspace_bits >= 32) ? (1ull << 32)
                                                             : (1ull << cfg.keyspace_bits);
    std::vector<uint32_t> targets(batch);
    if (original_keys) original_keys->assign(batch, 0u);
    if (is_hit) is_hit->assign(batch, 0u);

    uint64_t state = static_cast<uint64_t>(cfg.seed) ^ 0x9E3779B97F4A7C15ull;
    const uint32_t chains_per_table = cfg.chains_per_table;

    for (uint32_t b = 0; b < batch; ++b) {
        const bool want_hit =
            cfg.target_mode == "hit" ||
            (cfg.target_mode == "mixed" && (b % 2u == 0u));

        uint32_t key;
        if (want_hit && !start_keys.empty()) {
            // Deterministic pick of a table, chain and position, then walk the
            // chain to that position. This is validation/diagnostic code only.
            uint32_t table_id = b % cfg.table_count;
            uint32_t chain_index = static_cast<uint32_t>(
                (static_cast<uint64_t>(mix_targets(state)) ) % chains_per_table);
            uint32_t position = static_cast<uint32_t>(
                (static_cast<uint64_t>(mix_targets(state)) ) % cfg.chain_length);
            uint32_t start = start_keys[static_cast<size_t>(table_id) * chains_per_table + chain_index];
            key = chain_key_at(start, table_id, position, cfg.seed, mask);
            if (is_hit) (*is_hit)[b] = 1;
        } else {
            key = static_cast<uint32_t>(mix_targets(state) % keyspace_size) & mask;
        }

        targets[b] = toy_encrypt(key, kPlaintext);
        if (original_keys) (*original_keys)[b] = key;
    }
    return targets;
}

}  // namespace rainbow
