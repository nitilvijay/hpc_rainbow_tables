#pragma once

#include <cstdint>
#include <cstdio>

namespace test {

extern int checks;
extern int failures;

inline void check(bool condition, const char* expression, const char* file, int line) {
    ++checks;
    if (!condition) {
        ++failures;
        std::printf("FAIL %s:%d: %s\n", file, line, expression);
    }
}

}  // namespace test

#define CHECK(condition) ::test::check((condition), #condition, __FILE__, __LINE__)
#define REQUIRE(condition)         \
    do {                           \
        CHECK(condition);          \
        if (!(condition)) return;  \
    } while (false)

void test_cipher();
void test_reduction();
void test_generation();
void test_lookup();
void test_equivalence();
