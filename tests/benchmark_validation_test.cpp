#include "benchmark_validation.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();

    const struct {
        const char* name;
        float difference;
        float limit;
        bool expected;
    } cases[] = {
        {"exact match", 0.0f, 0.0f, true},
        {"at tolerance boundary", 0.5f, 0.5f, true},
        {"above tolerance", 1.0f, 0.5f, false},
        {"NaN difference", nan, 0.5f, false},
        {"infinite difference with infinite limit", infinity, infinity, false},
    };

    for (const auto& test : cases) {
        if (benchmark_error_within_tolerance(test.difference, test.limit) != test.expected) {
            std::cerr << "Failed: " << test.name << '\n';
            return EXIT_FAILURE;
        }
    }

    std::cout << "All five benchmark validation cases passed\n";
    return EXIT_SUCCESS;
}
