#pragma once

#include <cstdint>

#include "config.hpp"
#include "toy_cipher.hpp"

namespace rainbow {

// Deterministic seed for one (table, position) pair.
RAINBOW_HD inline uint32_t reduction_seed(uint32_t master_seed, uint32_t table_id,
                                          uint32_t position) {
    uint32_t token = ((table_id + 1u) << 16) | (position + 1u);
    return mix32(master_seed ^ token);
}

// Map a 32-bit ciphertext back into the configured keyspace.
// This is a reduction function, not a decryption function.
RAINBOW_HD inline uint32_t reduce_ciphertext(uint32_t ciphertext, uint32_t table_id,
                                             uint32_t position, uint32_t master_seed,
                                             uint32_t mask) {
    uint32_t seed = reduction_seed(master_seed, table_id, position);
    uint32_t x = mix32(ciphertext ^ seed);
    return x & mask;
}

// Default-configuration overload (20-bit keyspace, default master seed).
inline uint32_t reduce_ciphertext(uint32_t ciphertext, uint32_t table_id, uint32_t position) {
    return reduce_ciphertext(ciphertext, table_id, position, kMasterSeed,
                             keyspace_mask(kDefaultKeyspaceBits));
}

}  // namespace rainbow
