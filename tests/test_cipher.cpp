#include <cstdint>

#include "rainbow_common.hpp"
#include "test_common.hpp"

// Expected values were produced by an independent Python implementation of the
// exact specification in toy_cipher.hpp.
void test_cipher() {
    using rainbow::kPlaintext;
    using rainbow::toy_encrypt;

    CHECK(toy_encrypt(0x0u, kPlaintext) == 0xFE75C65Fu);
    CHECK(toy_encrypt(0x1u, kPlaintext) == 0x8B89029Bu);
    CHECK(toy_encrypt(0x12345u, kPlaintext) == 0xB53AB707u);
    CHECK(toy_encrypt(0xFFFFFu, kPlaintext) == 0x3D0E311Cu);
    CHECK(toy_encrypt(0xC0FFEEu, kPlaintext) == 0x71289DB6u);
    CHECK(toy_encrypt(0xABCDEu, kPlaintext) == 0xD169F67Au);

    // Determinism.
    CHECK(toy_encrypt(0x54321u, kPlaintext) == toy_encrypt(0x54321u, kPlaintext));

    // rotl32 wraparound and mix32 sanity.
    CHECK(rainbow::rotl32(0x80000001u, 1) == 0x00000003u);
    CHECK(rainbow::mix32(0u) == 0u);
    CHECK(rainbow::mix32(0xFFFFFFFFu) != rainbow::mix32(0xFFFFFFFEu));
}
