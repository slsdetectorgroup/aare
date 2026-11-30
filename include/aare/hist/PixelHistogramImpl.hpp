// SPDX-License-Identifier: MPL-2.0
#pragma once
/*
Basic pixel histogram class with templated axis and storage type.
row, col are integers and the per pixel histogram axis is AxisType.

Bin policy: that of UniformAxis on [xmin, xmax). Values outside this range
and NaN are silently dropped.
*/

#include "aare/NDArray.hpp"
#include "aare/NDView.hpp"
#include "aare/hist/UniformAxis.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace aare {

/**
 * @brief Complete state of a per-pixel histogram as plain data.
 *
 * Returned by PixelHistogram::state() and accepted by
 * PixelHistogram::set_state() and the PixelHistogram constructor, so that a
 * histogram can be stored and later filled further. Unlike the other
 * states it has the storage type of the histogram it was taken from, since
 * the counts are too large to be kept as double as well: a state only goes
 * back into a histogram with the same StorageType. The axis type is not
 * part of it; the range is double.
 * @tparam StorageType Type of the bin counts.
 */
template <typename StorageType> struct PixelHistogramState {
    /// Lower edge of the first bin
    double xmin{};
    /// Upper edge of the last bin
    double xmax{};
    /// Bin counts, shape (rows, cols, n_bins)
    NDArray<StorageType, 3> values;
};

template <typename T, typename StorageType> class PixelHistogramImpl {
    static_assert(std::is_floating_point_v<T>,
                  "PixelHistogramImpl requires a floating-point axis type");
    // First, so that the bins and the range are checked before anything is
    // allocated
    UniformAxis<T> m_axis;
    NDArray<StorageType, 3> m_values;
    int m_rows;
    int m_cols;

    // Shape of the storage, checked before it is allocated
    static Shape<3> checked_shape(int rows, int cols, ssize_t n_bins) {
        if (rows < 1 || cols < 1) {
            throw std::invalid_argument(
                "PixelHistogramImpl requires positive rows and cols");
        }
        return {static_cast<ssize_t>(rows), static_cast<ssize_t>(cols), n_bins};
    }

  public:
    PixelHistogramImpl(int rows, int cols, int n_bins, T xmin, T xmax);

    void fill(const NDView<T, 2> &frame);
    void fill(int row, int col, T value);
    void fill_unchecked(int row, int col, T value);
    // Fill using a row-major pixel index, avoiding repeated 3D stride
    // calculation in tiled worker loops. The index is intentionally unchecked.
    void fill_flat_unchecked(std::size_t pixel, T value);

    NDArray<StorageType, 3> values() const;
    // Replace the counts with a copy of `values`, which must have the
    // [rows x cols x n_bins] shape of the storage. The shape is unchecked.
    void set_values(NDView<const StorageType, 3> values);
    // Zero-copy view of the underlying [rows x cols x n_bins] storage.
    // Lifetime is tied to *this. Use for low-level merge/stitching paths;
    // prefer values() for the public API where you want an owned copy.
    NDView<const StorageType, 3> view() const;
    NDArray<T, 1> bin_centers() const;
    NDArray<T, 1> bin_edges() const;
};

template <typename T, typename StorageType>
PixelHistogramImpl<T, StorageType>::PixelHistogramImpl(int rows, int cols,
                                                       int n_bins, T xmin,
                                                       T xmax)
    : m_axis(n_bins, xmin, xmax),
      m_values(checked_shape(rows, cols, m_axis.n_bins()), StorageType{0}),
      m_rows(rows), m_cols(cols) {}

template <typename T, typename StorageType>
void PixelHistogramImpl<T, StorageType>::fill(const NDView<T, 2> &frame) {
    if (frame.shape(0) != m_rows || frame.shape(1) != m_cols) {
        throw std::invalid_argument(
            "PixelHistogramImpl::fill: frame shape does not match histogram");
    }
    for (int row = 0; row < m_rows; ++row) {
        for (int col = 0; col < m_cols; ++col) {
            fill_unchecked(row, col, frame(row, col));
        }
    }
}

template <typename T, typename StorageType>
void PixelHistogramImpl<T, StorageType>::fill(int row, int col, T value) {
    if (row < 0 || row >= m_rows || col < 0 || col >= m_cols) {
        throw std::out_of_range(
            "PixelHistogramImpl::fill: row or col out of range");
    }
    fill_unchecked(row, col, value);
}

template <typename T, typename StorageType>
void PixelHistogramImpl<T, StorageType>::fill_unchecked(int row, int col,
                                                        T value) {
    const auto pixel =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(m_cols) +
        static_cast<std::size_t>(col);
    fill_flat_unchecked(pixel, value);
}

template <typename T, typename StorageType>
void PixelHistogramImpl<T, StorageType>::fill_flat_unchecked(std::size_t pixel,
                                                             T value) {
    const ssize_t bin = m_axis.index(value);
    if (bin < 0) {
        return;
    }
    auto &cell =
        m_values.data()[pixel * static_cast<std::size_t>(m_axis.n_bins()) +
                        static_cast<std::size_t>(bin)];
    if constexpr (std::is_integral_v<StorageType>) {
        if (cell >= std::numeric_limits<StorageType>::max()) {
            return;
        }
    }
    ++cell;
}

template <typename T, typename StorageType>
NDArray<StorageType, 3> PixelHistogramImpl<T, StorageType>::values() const {
    return m_values;
}

template <typename T, typename StorageType>
void PixelHistogramImpl<T, StorageType>::set_values(
    NDView<const StorageType, 3> values) {
    std::copy_n(values.data(), m_values.size(), m_values.data());
}

template <typename T, typename StorageType>
NDView<const StorageType, 3> PixelHistogramImpl<T, StorageType>::view() const {
    return m_values.view();
}

template <typename T, typename StorageType>
NDArray<T, 1> PixelHistogramImpl<T, StorageType>::bin_centers() const {
    return m_axis.centers();
}

template <typename T, typename StorageType>
NDArray<T, 1> PixelHistogramImpl<T, StorageType>::bin_edges() const {
    return m_axis.edges();
}

} // namespace aare
