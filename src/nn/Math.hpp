#pragma once

#include <cstddef>

namespace Math {

// Raw pointer dot product over contiguous memory (auto-vectorizable with -O3)
inline double dotProduct(
    const double* a,
    const double* b,
    std::size_t size
) noexcept
{
    double sum = 0.0;

    for (std::size_t i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

} // namespace Math
