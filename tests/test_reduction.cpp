#include <cstdint>
#include <set>

#include "rainbow_common.hpp"
#include "test_common.hpp"

void test_reduction() {
    using namespace rainbow;
    const uint32_t mask = keyspace_mask(kDefaultKeyspaceBits);
    const uint32_t ciphertext = toy_encrypt(0x12345u, kPlaintext);

    // Known answers from the independent Python reference.
    CHECK(reduction_seed(kMasterSeed, 0, 0) == 0x008D10C6u);
    CHECK(reduction_seed(kMasterSeed, 0, 1) == 0x74D39BD0u);
    CHECK(reduction_seed(kMasterSeed, 1, 0) == 0xBD9660A7u);
    CHECK(reduction_seed(kMasterSeed, 3, 255) == 0x650ECE44u);
    CHECK(reduce_ciphertext(ciphertext, 0, 0) == 0x0005223Cu);

    // Deterministic.
    CHECK(reduce_ciphertext(ciphertext, 2, 7, kMasterSeed, mask) ==
          reduce_ciphertext(ciphertext, 2, 7, kMasterSeed, mask));

    // Every reduction lands inside the 20-bit keyspace.
    for (uint32_t table = 0; table < 4; ++table) {
        for (uint32_t position = 0; position < 256; ++position) {
            uint32_t key = reduce_ciphertext(ciphertext, table, position, kMasterSeed, mask);
            CHECK(key <= mask);
            CHECK(key < (1u << 20));
        }
    }

    // Seeds must be distinct for every configured (table, position) pair.
    std::set<uint32_t> seeds;
    for (uint32_t table = 0; table < 4; ++table) {
        for (uint32_t position = 0; position < 256; ++position) {
            seeds.insert(reduction_seed(kMasterSeed, table, position));
        }
    }
    CHECK(seeds.size() == 4u * 256u);

    // A different master seed changes the reduction.
    CHECK(reduce_ciphertext(ciphertext, 0, 0, kMasterSeed ^ 1u, mask) !=
          reduce_ciphertext(ciphertext, 0, 0, kMasterSeed, mask));
}
