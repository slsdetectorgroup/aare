// SPDX-License-Identifier: MPL-2.0
#pragma once
/*
Histogram with a fixed number of dimensions and one axis of evenly spaced
bins per dimension.

Bin policy: that of UniformAxis. A value below the min of its axis, at or
above the max, or NaN is outside the axis. An entry that is outside any axis
is not stored, only counted.
*/

#include "aare/Dtype.hpp"
#include "aare/NDArray.hpp"
#include "aare/NDView.hpp"
#include "aare/hist/UniformAxis.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fmt/format.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace aare {

/**
 * @brief Range of one axis in a HistogramState.
 *
 * The number of bins is the size of that dimension of the values.
 */
struct UniformAxisState {
    /// Lower edge of the first bin
    double min{};
    /// Upper edge of the last bin
    double max{};
};

/**
 * @brief Complete state of a Histogram as plain data.
 *
 * Returned by Histogram::state() and accepted by Histogram::set_state() and
 * the Histogram constructor, so that a histogram can be stored and later
 * filled further.
 * @tparam Ndim Number of dimensions of the histogram.
 */
template <ssize_t Ndim> struct HistogramState {
    /// Type of the bin counts in the histogram the state was taken from.
    /// Not used by set_state()
    Dtype dtype{Dtype::NONE};
    /// One entry for each dimension
    std::vector<UniformAxisState> axes;
    /// Number of entries that were outside the axes
    uint64_t n_outside{};
    /// Bin counts, one dimension for each axis
    NDArray<double, Ndim> values;
};

/**
 * @brief Histogram with Ndim dimensions.
 *
 * Every dimension has a UniformAxis<double>. An entry outside any of the axes
 * is counted in n_outside() and not stored. The histogram is not thread safe:
 * fill one histogram per thread and add them with operator+=.
 * @tparam Ndim Number of dimensions.
 * @tparam T Type of the bin counts. A bin with an integer type stops at the
 * largest value of that type instead of starting again from zero.
 */
template <ssize_t Ndim, typename T = double> class Histogram {
    static_assert(Ndim >= 1, "Histogram requires at least one dimension");
    static_assert(std::is_arithmetic_v<T>,
                  "Histogram requires an arithmetic type for the bin counts");

  public:
    /// Type of the axis of each dimension
    using Axis = UniformAxis<double>;

  private:
    std::array<Axis, Ndim> m_axes;
    NDArray<T, Ndim> m_values;
    uint64_t m_n_outside{};

    static Shape<Ndim> shape_of(const std::array<Axis, Ndim> &axes) {
        Shape<Ndim> shape{};
        for (size_t d = 0; d < axes.size(); ++d)
            shape[d] = axes[d].n_bins();
        return shape;
    }

    // The axis of one dimension of a state, which must have that dimension
    static Axis axis_of(const HistogramState<Ndim> &state, size_t d) {
        try {
            return Axis(state.values.shape(static_cast<ssize_t>(d)),
                        state.axes[d].min, state.axes[d].max);
        } catch (const std::invalid_argument &e) {
            throw std::runtime_error(fmt::format(
                "Invalid Histogram state, axis {}: {}", d, e.what()));
        }
    }

    template <size_t... I>
    static std::array<Axis, Ndim> axes_of(const HistogramState<Ndim> &state,
                                          std::index_sequence<I...>) {
        if (state.axes.size() != static_cast<size_t>(Ndim)) {
            throw std::runtime_error(
                fmt::format("Histogram state has {} axes, expected {}",
                            state.axes.size(), Ndim));
        }
        return {axis_of(state, I)...};
    }

    static std::array<Axis, Ndim> axes_of(const HistogramState<Ndim> &state) {
        return axes_of(state,
                       std::make_index_sequence<static_cast<size_t>(Ndim)>{});
    }

    // Index into the bin counts, or -1 for a point outside the axes
    ssize_t flat_index(const std::array<double, Ndim> &point) const noexcept {
        ssize_t flat = 0;
        for (size_t d = 0; d < point.size(); ++d) {
            const ssize_t bin = m_axes[d].index(point[d]);
            if (bin < 0)
                return -1;
            flat = flat * m_axes[d].n_bins() + bin;
        }
        return flat;
    }

    // A count of a state as T. For an integer T, NaN and negative counts
    // become zero and counts above the largest T become the largest T
    static T count_of(double count) noexcept {
        if constexpr (std::is_integral_v<T>) {
            if (!(count > 0.0))
                return T{0};
            const T largest = std::numeric_limits<T>::max();
            if (count >= static_cast<double>(largest))
                return largest;
        }
        return static_cast<T>(count);
    }

    static NDArray<T, Ndim> values_of(const HistogramState<Ndim> &state) {
        NDArray<T, Ndim> values(state.values.shape());
        for (ssize_t i = 0; i < values.size(); ++i)
            values.data()[i] = count_of(state.values.data()[i]);
        return values;
    }

    void fill_point(const std::array<double, Ndim> &point) noexcept {
        const ssize_t flat = flat_index(point);
        if (flat < 0) {
            ++m_n_outside;
            return;
        }
        auto &cell = m_values.data()[flat];
        if constexpr (std::is_integral_v<T>) {
            if (cell == std::numeric_limits<T>::max())
                return;
        }
        cell += T{1};
    }

  public:
    /**
     * @brief Empty histogram with the given axes.
     * @param axes One axis for each dimension, in the order of the
     * dimensions of values().
     */
    explicit Histogram(const std::array<Axis, Ndim> &axes)
        : m_axes(axes), m_values(shape_of(axes), T{0}) {}

    /**
     * @brief Empty histogram with the given axes, one argument for each
     * dimension.
     */
    template <typename... Axes,
              typename = std::enable_if_t<
                  (sizeof...(Axes) == static_cast<size_t>(Ndim)) &&
                  (std::is_same_v<std::decay_t<Axes>, Axis> && ...)>>
    explicit Histogram(Axes &&...axes)
        : Histogram(std::array<Axis, Ndim>{std::forward<Axes>(axes)...}) {}

    /**
     * @brief Construct a histogram from a state.
     * @throws std::runtime_error if the state is not valid, see set_state().
     */
    explicit Histogram(const HistogramState<Ndim> &state)
        : m_axes(axes_of(state)), m_values(values_of(state)),
          m_n_outside(state.n_outside) {}

    /**
     * @brief Add one entry.
     * @param x One value for each dimension. An entry with a value outside
     * its axis is counted in n_outside() instead.
     */
    template <typename... X>
    std::enable_if_t<(sizeof...(X) == static_cast<size_t>(Ndim)) &&
                     (std::is_arithmetic_v<X> && ...)>
    fill(X... x) noexcept {
        fill_point(std::array<double, Ndim>{static_cast<double>(x)...});
    }

    /**
     * @brief Add many entries.
     * @param columns One array for each dimension, all of the same length.
     * Entry i has the values columns[0][i], columns[1][i], ...
     * @throws std::invalid_argument if the arrays differ in length. The
     * histogram is then left unchanged.
     */
    void fill(const std::array<NDView<const double, 1>, Ndim> &columns) {
        const ssize_t n = columns[0].size();
        for (const auto &column : columns) {
            if (column.size() != n) {
                throw std::invalid_argument(
                    "Histogram::fill requires arrays of the same length");
            }
        }
        std::array<const double *, Ndim> data{};
        for (size_t d = 0; d < columns.size(); ++d)
            data[d] = columns[d].data();

        std::array<double, Ndim> point{};
        for (ssize_t i = 0; i < n; ++i) {
            for (size_t d = 0; d < data.size(); ++d)
                point[d] = data[d][i];
            fill_point(point);
        }
    }

    /// View of the bin counts, one dimension for each axis. Valid as long
    /// as the histogram.
    NDView<const T, Ndim> values() const { return m_values.view(); }

    /// Number of bins along each dimension
    Shape<Ndim> shape() const { return m_values.shape(); }

    /**
     * @brief Axis of one dimension.
     * @throws std::out_of_range if there is no such dimension.
     */
    const Axis &axis(ssize_t dimension) const {
        if (dimension < 0 || dimension >= Ndim) {
            throw std::out_of_range(
                fmt::format("Histogram has {} dimensions, no dimension {}",
                            Ndim, dimension));
        }
        return m_axes[static_cast<size_t>(dimension)];
    }

    /// Number of entries that were outside the axes and are not stored
    uint64_t n_outside() const noexcept { return m_n_outside; }

    /// Set all bin counts and n_outside() to zero. The axes stay.
    void clear() {
        m_values = T{0};
        m_n_outside = 0;
    }

    /**
     * @brief Add the entries of another histogram.
     * @throws std::invalid_argument if the axes differ. The histogram is
     * then left unchanged.
     */
    Histogram &operator+=(const Histogram &other) {
        if (m_axes != other.m_axes) {
            throw std::invalid_argument(
                "Histograms with different axes cannot be added");
        }
        if constexpr (std::is_integral_v<T>) {
            for (ssize_t i = 0; i < m_values.size(); ++i) {
                T &count = m_values.data()[i];
                const T room =
                    static_cast<T>(std::numeric_limits<T>::max() - count);
                count = static_cast<T>(
                    count + std::min(other.m_values.data()[i], room));
            }
        } else {
            m_values += other.m_values;
        }
        m_n_outside += other.m_n_outside;
        return *this;
    }

    /// Axes, bin counts and n_outside() as plain data
    HistogramState<Ndim> state() const {
        HistogramState<Ndim> state;
        state.dtype = Dtype(typeid(T));
        for (const auto &axis : m_axes) {
            state.axes.push_back({axis.min(), axis.max()});
        }
        state.n_outside = m_n_outside;
        state.values = NDArray<double, Ndim>(m_values.shape());
        for (ssize_t i = 0; i < m_values.size(); ++i) {
            state.values.data()[i] = static_cast<double>(m_values.data()[i]);
        }
        return state;
    }

    /**
     * @brief Check that set_state() would accept a state.
     * @throws std::runtime_error if the state is not valid, see set_state().
     */
    static void check_state(const HistogramState<Ndim> &state) {
        axes_of(state);
    }

    /**
     * @brief Replace the axes, the bin counts and n_outside().
     *
     * The counts are converted to T, so the state can come from a histogram
     * with another type of bin counts; its dtype is not used.
     * @param state State with one axis for each dimension, each with
     * finite min < max, and values with at least one bin in each
     * dimension. The values are not checked; for an integer T, NaN and
     * negative values become zero and values above the largest T become
     * the largest T.
     * @throws std::runtime_error if the state is not valid. The histogram
     * is then left unchanged.
     */
    void set_state(const HistogramState<Ndim> &state) {
        *this = Histogram(state);
    }
};

} // namespace aare
