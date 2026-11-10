#include <cstdio>

#include "test_common.hpp"

namespace test {
int checks = 0;
int failures = 0;
}

int main() {
    test_cipher();
    test_reduction();
    test_generation();
    test_lookup();
    test_equivalence();

    std::printf("\n%d checks, %d failure(s)\n", test::checks, test::failures);
    return test::failures == 0 ? 0 : 1;
}
