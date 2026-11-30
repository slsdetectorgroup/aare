// SPDX-License-Identifier: MPL-2.0
#pragma once
/*
Histogram with a fixed number of dimensions and one axis of bin edges per
dimension.

Bin policy: bin i of an axis holds edges[i] <= x < edges[i + 1]. A value
below the first edge, at or above the last edge, or NaN is outside the axis.
An entry that is outside any axis is not stored, only counted.
*/

#include "aare/Dtype.hpp"
#include "aare/NDArray.hpp"
#include "aare/NDView.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fmt/format.h>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace aare {

/**
 * @brief One axis of a Histogram: bin edges that increase strictly.
 *
 * Bin i holds edges[i] <= x < edges[i + 1]. The edges alone define the
 * bins; evenly spaced edges are only found faster.
 */
class HistogramAxis {
    std::vector<double> m_edges;
    double m_min{};
    double m_max{};
    // n_bins / (max - min), used to guess the bin of an evenly spaced axis
    double m_scale{};
    bool m_uniform{};

    // How far an edge may be from the evenly spaced position, in bin
    // widths, for the axis to count as uniform. index() corrects the guess
    // by one bin, which covers any deviation below half a bin.
    static constexpr double uniform_tolerance = 1e-9;

    void init() {
        if (m_edges.size() < 2) {
            throw std::invalid_argument(
                "HistogramAxis requires at least two bin edges");
        }
        for (size_t i = 0; i < m_edges.size(); ++i) {
            if (!std::isfinite(m_edges[i])) {
                throw std::invalid_argument(
                    "HistogramAxis requires finite bin edges");
            }
            if (i > 0 && !(m_edges[i] > m_edges[i - 1])) {
                throw std::invalid_argument(
                    "HistogramAxis requires strictly increasing bin edges");
            }
        }
        m_min = m_edges.front();
        m_max = m_edges.back();
        const auto bins = static_cast<double>(m_edges.size() - 1);
        const double width = (m_max - m_min) / bins;
        m_scale = bins / (m_max - m_min);
        m_uniform = std::isfinite(width) && std::isfinite(m_scale);
        for (size_t i = 0; m_uniform && i < m_edges.size(); ++i) {
            const double even = m_min + static_cast<double>(i) * width;
            m_uniform =
                std::abs(m_edges[i] - even) <= uniform_tolerance * width;
        }
    }

  public:
    /**
     * @brief Axis with evenly spaced bins.
     * @param n_bins Number of bins, at least one.
     * @param min Lower edge of the first bin.
     * @param max Upper edge of the last bin, which is outside the axis.
     * @throws std::invalid_argument if n_bins is less than one or min and
     * max are not finite with min < max.
     */
    HistogramAxis(ssize_t n_bins, double min, double max) {
        if (n_bins < 1) {
            throw std::invalid_argument(
                "HistogramAxis requires at least one bin");
        }
        if (!std::isfinite(min) || !std::isfinite(max) || !(max > min)) {
            throw std::invalid_argument(
                "HistogramAxis requires finite min and max with min < max");
        }
        m_edges.resize(static_cast<size_t>(n_bins) + 1);
        const double range = max - min;
        for (ssize_t i = 0; i < n_bins; ++i) {
            m_edges[static_cast<size_t>(i)] =
                min +
                (static_cast<double>(i) * range) / static_cast<double>(n_bins);
        }
        m_edges.back() = max;
        init();
    }

    /**
     * @brief Axis with the given bin edges.
     * @param edges At least two finite edges that increase strictly. The
     * last one is the upper edge of the last bin and is outside the axis.
     * @throws std::invalid_argument if the edges are not valid.
     */
    explicit HistogramAxis(NDView<const double, 1> edges)
        : m_edges(edges.begin(), edges.end()) {
        init();
    }

    /// @copydoc HistogramAxis(NDView<const double, 1>)
    explicit HistogramAxis(std::vector<double> edges)
        : m_edges(std::move(edges)) {
        init();
    }

    ssize_t n_bins() const noexcept {
        return static_cast<ssize_t>(m_edges.size()) - 1;
    }
    /// Lower edge of the first bin
    double min() const noexcept { return m_min; }
    /// Upper edge of the last bin
    double max() const noexcept { return m_max; }
    /// True if the edges are evenly spaced
    bool is_uniform() const noexcept { return m_uniform; }

    /**
     * @brief Bin of a value.
     * @return Index of the bin with edges[i] <= x < edges[i + 1], or -1 if
     * x is outside the axis or NaN.
     */
    ssize_t index(double x) const noexcept {
        if (!(x >= m_min && x < m_max))
            return -1;
        const double *edges = m_edges.data();
        if (m_uniform) {
            auto i = static_cast<ssize_t>((x - m_min) * m_scale);
            i = std::min(i, n_bins() - 1);
            // The guess can be one bin off next to an edge
            if (x < edges[i])
                --i;
            else if (x >= edges[i + 1])
                ++i;
            return i;
        }
        return std::upper_bound(edges, edges + m_edges.size(), x) - edges - 1;
    }

    /// View of the n_bins + 1 bin edges. Valid as long as the axis.
    NDView<const double, 1> edges() const {
        return NDView<const double, 1>(
            m_edges.data(), Shape<1>{static_cast<ssize_t>(m_edges.size())});
    }

    /// The n_bins bin centers
    NDArray<double, 1> centers() const {
        NDArray<double, 1> result(Shape<1>{n_bins()});
        for (ssize_t i = 0; i < n_bins(); ++i) {
            const auto bin = static_cast<size_t>(i);
            result(i) = 0.5 * (m_edges[bin] + m_edges[bin + 1]);
        }
        return result;
    }

    /// Axes are equal if all their edges are equal
    bool operator==(const HistogramAxis &other) const noexcept {
        return m_edges == other.m_edges;
    }
    bool operator!=(const HistogramAxis &other) const noexcept {
        return !(*this == other);
    }
};

/**
 * @brief Bin edges of one axis in a HistogramState.
 */
struct HistogramAxisState {
    /// The n_bins + 1 bin edges
    NDArray<double, 1> edges;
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
    std::vector<HistogramAxisState> axes;
    /// Number of entries that were outside the axes
    uint64_t n_outside{};
    /// Bin counts, one dimension for each axis
    NDArray<double, Ndim> values;
};

/**
 * @brief Histogram with Ndim dimensions.
 *
 * Every dimension has a HistogramAxis. An entry outside any of the axes is
 * counted in n_outside() and not stored. The histogram is not thread safe:
 * fill one histogram per thread and add them with operator+=.
 * @tparam Ndim Number of dimensions.
 * @tparam T Type of the bin counts.
 */
template <ssize_t Ndim, typename T = double> class Histogram {
    static_assert(Ndim >= 1, "Histogram requires at least one dimension");
    static_assert(std::is_arithmetic_v<T>,
                  "Histogram requires an arithmetic type for the bin counts");

    std::array<HistogramAxis, Ndim> m_axes;
    NDArray<T, Ndim> m_values;
    uint64_t m_n_outside{};

    static Shape<Ndim> shape_of(const std::array<HistogramAxis, Ndim> &axes) {
        Shape<Ndim> shape{};
        for (size_t d = 0; d < axes.size(); ++d)
            shape[d] = axes[d].n_bins();
        return shape;
    }

    template <size_t... I>
    static std::array<HistogramAxis, Ndim>
    axes_of(const HistogramState<Ndim> &state, std::index_sequence<I...>) {
        check_state(state);
        return {HistogramAxis(state.axes[I].edges.view())...};
    }

    static std::array<HistogramAxis, Ndim>
    axes_of(const HistogramState<Ndim> &state) {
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

    void fill_point(const std::array<double, Ndim> &point) noexcept {
        const ssize_t flat = flat_index(point);
        if (flat < 0)
            ++m_n_outside;
        else
            m_values.data()[flat] += T{1};
    }

  public:
    /**
     * @brief Empty histogram with the given axes.
     * @param axes One axis for each dimension, in the order of the
     * dimensions of values().
     */
    explicit Histogram(const std::array<HistogramAxis, Ndim> &axes)
        : m_axes(axes), m_values(shape_of(axes), T{0}) {}

    /**
     * @brief Empty histogram with the given axes, one argument for each
     * dimension.
     */
    template <typename... Axes,
              typename = std::enable_if_t<
                  (sizeof...(Axes) == static_cast<size_t>(Ndim)) &&
                  (std::is_same_v<std::decay_t<Axes>, HistogramAxis> && ...)>>
    explicit Histogram(Axes &&...axes)
        : Histogram(
              std::array<HistogramAxis, Ndim>{std::forward<Axes>(axes)...}) {}

    /**
     * @brief Construct a histogram from a state.
     * @throws std::runtime_error if the state is not valid, see set_state().
     */
    explicit Histogram(const HistogramState<Ndim> &state)
        : Histogram(axes_of(state)) {
        set_state(state);
    }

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

        T *values = m_values.data();
        uint64_t n_outside = 0;
        std::array<double, Ndim> point{};
        for (ssize_t i = 0; i < n; ++i) {
            for (size_t d = 0; d < data.size(); ++d)
                point[d] = data[d][i];
            const ssize_t flat = flat_index(point);
            if (flat < 0)
                ++n_outside;
            else
                values[flat] += T{1};
        }
        m_n_outside += n_outside;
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
    const HistogramAxis &axis(ssize_t dimension) const {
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
        m_values += other.m_values;
        m_n_outside += other.m_n_outside;
        return *this;
    }

    /// Axes, bin counts and n_outside() as plain data
    HistogramState<Ndim> state() const {
        HistogramState<Ndim> state;
        state.dtype = Dtype(typeid(T));
        for (const auto &axis : m_axes) {
            state.axes.push_back({NDArray<double, 1>(axis.edges())});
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
        if (state.axes.size() != static_cast<size_t>(Ndim)) {
            throw std::runtime_error(
                fmt::format("Histogram state has {} axes, expected {}",
                            state.axes.size(), Ndim));
        }
        for (size_t d = 0; d < state.axes.size(); ++d) {
            try {
                HistogramAxis axis(state.axes[d].edges.view());
                if (state.values.shape(static_cast<ssize_t>(d)) !=
                    axis.n_bins()) {
                    throw std::invalid_argument(
                        fmt::format("values has {} bins, the edges give {}",
                                    state.values.shape(static_cast<ssize_t>(d)),
                                    axis.n_bins()));
                }
            } catch (const std::invalid_argument &e) {
                throw std::runtime_error(fmt::format(
                    "Invalid Histogram state, axis {}: {}", d, e.what()));
            }
        }
    }

    /**
     * @brief Replace the axes, the bin counts and n_outside().
     *
     * The counts are converted to T, so the state can come from a histogram
     * with another type of bin counts; its dtype is not used.
     * @param state State with one axis of valid edges for each dimension
     * and values of the shape the axes give. The values are not checked.
     * @throws std::runtime_error if the state is not valid. The histogram
     * is then left unchanged.
     */
    void set_state(const HistogramState<Ndim> &state) {
        m_axes = axes_of(state);
        m_values = NDArray<T, Ndim>(state.values.shape());
        for (ssize_t i = 0; i < m_values.size(); ++i) {
            m_values.data()[i] = static_cast<T>(state.values.data()[i]);
        }
        m_n_outside = state.n_outside;
    }
};

} // namespace aare
