#pragma once

#include <cmath>

// NaN and infinite differences are invalid regardless of the tolerance.
inline bool benchmark_error_within_tolerance(float difference, float limit) {
    return std::isfinite(difference) && difference <= limit;
}
