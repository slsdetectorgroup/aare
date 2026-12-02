// SPDX-License-Identifier: MPL-2.0
#pragma once
/*
Axis of evenly spaced bins, shared by Histogram and the pixel histograms so
that they all put a value in the same bin.

Bin policy: a value x in [min, max) is in bin
floor((x - min) * n_bins / (max - min)). A value below min, at or above max,
or NaN is outside the axis.
*/

#include "aare/NDArray.hpp"

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace aare {

/**
 * @brief Axis with n_bins evenly spaced bins over [min, max).
 *
 * The bin of a value is found with one subtraction and one multiplication,
 * see index(). edges() gives where the bins start and end; a value within
 * rounding error of an edge can be counted in the bin on the other side of
 * it.
 * @tparam T Floating-point type of the values.
 */
template <typename T> class UniformAxis {
    static_assert(std::is_floating_point_v<T>,
                  "UniformAxis requires a floating-point type");

    ssize_t m_n_bins;
    T m_min;
    T m_max;
    // n_bins / (max - min), so that index() needs no division
    T m_scale;

  public:
    /**
     * @param n_bins Number of bins, at least one.
     * @param min Lower edge of the first bin.
     * @param max Upper edge of the last bin, which is outside the axis.
     * @throws std::invalid_argument if n_bins is less than one, or min and
     * max are not finite with min < max and a finite max - min.
     */
    UniformAxis(ssize_t n_bins, T min, T max)
        : m_n_bins(n_bins), m_min(min), m_max(max),
          m_scale(static_cast<T>(n_bins) / (max - min)) {
        if (n_bins < 1) {
            throw std::invalid_argument(
                "UniformAxis requires at least one bin");
        }
        if (!std::isfinite(min) || !std::isfinite(max) || !(max > min)) {
            throw std::invalid_argument(
                "UniformAxis requires finite min and max with min < max");
        }
        if (!std::isfinite(m_scale) || !(m_scale > T{0})) {
            throw std::invalid_argument(
                "UniformAxis requires a range max - min that is finite and "
                "not too small for the number of bins");
        }
    }

    ssize_t n_bins() const noexcept { return m_n_bins; }
    /// Lower edge of the first bin
    T min() const noexcept { return m_min; }
    /// Upper edge of the last bin
    T max() const noexcept { return m_max; }

    /**
     * @brief Bin of a value.
     * @return floor((x - min) * n_bins / (max - min)), or -1 if x is below
     * min, at or above max, or NaN.
     */
    ssize_t index(T x) const noexcept {
        if (!(x >= m_min && x < m_max))
            return -1;
        const auto bin = static_cast<ssize_t>((x - m_min) * m_scale);
        // Rounding can give n_bins for a value just below max
        return bin < m_n_bins ? bin : m_n_bins - 1;
    }

    /// Edge i of the n_bins + 1 bin edges: edge(0) is min, edge(n_bins) max
    T edge(ssize_t i) const noexcept {
        if (i == m_n_bins)
            return m_max;
        // The fraction first: i * (max - min) can be too large for T
        return m_min +
               (m_max - m_min) * (static_cast<T>(i) / static_cast<T>(m_n_bins));
    }

    /// The n_bins + 1 bin edges
    NDArray<T, 1> edges() const {
        NDArray<T, 1> result(Shape<1>{m_n_bins + 1});
        for (ssize_t i = 0; i <= m_n_bins; ++i)
            result(i) = edge(i);
        return result;
    }

    /// The n_bins bin centers
    NDArray<T, 1> centers() const {
        NDArray<T, 1> result(Shape<1>{m_n_bins});
        for (ssize_t i = 0; i < m_n_bins; ++i)
            result(i) = (edge(i) + edge(i + 1)) / T{2};
        return result;
    }

    /// Axes are equal if they have the same number of bins, min and max
    bool operator==(const UniformAxis &other) const noexcept {
        return m_n_bins == other.m_n_bins && m_min == other.m_min &&
               m_max == other.m_max;
    }
    bool operator!=(const UniformAxis &other) const noexcept {
        return !(*this == other);
    }
};

} // namespace aare
