#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define RAINBOW_HD __host__ __device__
#else
#define RAINBOW_HD
#endif

namespace rainbow {

// Rotate left. Callers must pass 1 <= r <= 31.
RAINBOW_HD inline uint32_t rotl32(uint32_t x, unsigned int r) {
    return (x << r) | (x >> (32u - r));
}

// 32-bit avalanche mixer. Unsigned wraparound arithmetic is intentional.
RAINBOW_HD inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Toy keyed transformation. Deterministic, non-cryptographic, identical on CPU and GPU.
RAINBOW_HD inline uint32_t toy_encrypt(uint32_t key, uint32_t plaintext) {
    uint32_t x = plaintext ^ (key + 0x9E3779B9u);

    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t round_key = key ^ (0xA5A5A5A5u + r * 0x3C6EF372u);

        x += round_key + (0x9E3779B9u * (r + 1u));
        x = rotl32(x, 5u + 2u * r);
        x ^= x >> (13u + r);

        if ((r & 1u) == 0u) {
            x *= 0x85EBCA6Bu;
        } else {
            x *= 0xC2B2AE35u;
        }

        x ^= rotl32(round_key, 11u + 3u * r);
    }

    return mix32(x ^ key ^ plaintext);
}

}  // namespace rainbow
