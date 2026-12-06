// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "aare/ClusterFile.hpp"
#include "aare/ClusterVector.hpp"
#include "aare/Dtype.hpp"
#include "aare/FastPedestal.hpp"
#include "aare/NDArray.hpp"
#include "aare/NDView.hpp"
#include "aare/Pedestal.hpp"
#include "aare/defs.hpp"
#include <cstddef>
#include <fmt/format.h>
#include <stdexcept>

namespace aare {

/**
 * @brief Complete state of a ClusterFinder as plain data.
 *
 * Returned by ClusterFinder::state() and accepted by
 * ClusterFinder::set_state() and the ClusterFinder constructor, so that a
 * finder can be stored and later continued exactly where it stopped. A
 * state can only be given to a finder with the same cluster size and image
 * shape. It does not depend on the other types of the finder it was taken
 * from: n_sigma and the threshold are always double, and the pedestal is a
 * FastPedestalState. cluster_dtype only records the value type of the
 * clusters, for whoever restores the state and wants the same kind of
 * finder.
 *
 * The threshold is part of the state because it is not kept in step with
 * the pedestal: it is the noise multiplied by n_sigma at the time of the
 * last ClusterFinder::update_threshold(), while finding clusters keeps
 * updating the pedestal.
 *
 * Clusters that were found but not yet taken with
 * ClusterFinder::steal_clusters() are not part of the state.
 */
struct ClusterFinderState {
    /// Value type of the clusters of the finder the state was taken from.
    /// Not used by set_state()
    Dtype cluster_dtype{Dtype::NONE};
    /// Number of columns of a cluster
    uint8_t cluster_size_x{};
    /// Number of rows of a cluster
    uint8_t cluster_size_y{};
    /// Noise multiplier used when the threshold is recomputed
    double n_sigma{};
    /// Per-pixel threshold as last computed, shape (rows, cols). All zero
    /// until the pedestal has been ready once
    NDArray<double, 2> threshold;
    /// State of the pedestal, with the dtype of the pedestal of the finder
    FastPedestalState pedestal;
};

template <typename ClusterType,
          typename = std::enable_if_t<is_cluster_v<ClusterType>>>
struct no_2x2_cluster {
    constexpr static bool value =
        ClusterType::cluster_size_x > 2 && ClusterType::cluster_size_y > 2;
};

/**
 * @brief Find fixed-size photon clusters using a per-pixel pedestal and noise
 * threshold.
 * @tparam ClusterType Output cluster type; both dimensions must exceed 2.
 * @tparam FRAME_TYPE Input pixel type.
 * @tparam PEDESTAL_TYPE Type used for pedestal and threshold calculations.
 */
template <typename ClusterType = Cluster<int32_t, 3, 3>,
          typename FRAME_TYPE = uint16_t, typename PEDESTAL_TYPE = double,
          typename = std::enable_if_t<no_2x2_cluster<ClusterType>::value>>
class ClusterFinder {
    Shape<2> m_image_size;
    PEDESTAL_TYPE m_nSigma;
    const PEDESTAL_TYPE c2;
    const PEDESTAL_TYPE c3;
    FastPedestal<PEDESTAL_TYPE> m_pedestal;
    ClusterVector<ClusterType> m_clusters;

    static const uint8_t ClusterSizeX = ClusterType::cluster_size_x;
    static const uint8_t ClusterSizeY = ClusterType::cluster_size_y;
    using CT = typename ClusterType::value_type;
    using IDX_1D_TYPE = uint32_t;
    using IDX_2D_TYPE = uint16_t;
    // Flag matrix marking pixels that are either photon themselves or
    // neighbor an photon pixel within a cluster window. It is built by
    // dilating around each photon pixel as it is found in pass two
    std::vector<uint8_t> m_near_photon;

    // a list of coordinates of cluster candidates
    std::vector<IDX_1D_TYPE> m_photon_candidate_xy;

    NDArray<PEDESTAL_TYPE, 2> m_threshold;
    NDArray<PEDESTAL_TYPE, 2> m_pd_corrected_frame;

  public:
    /**
     * @brief Construct a cluster finder with an empty pedestal.
     * @param image_size Image shape as (rows, columns).
     * @param nSigma Per-pixel noise threshold multiplier.
     * @param capacity Initial cluster-vector capacity.
     * @param min_pedestal_samples Minimum number of pedestal frames to
     * accumulate to get reasonable statistics
     */
    ClusterFinder(Shape<2> image_size, PEDESTAL_TYPE nSigma = 5.0,
                  size_t capacity = 1000000, size_t min_pedestal_samples = 1000)
        : m_image_size(image_size), m_nSigma(nSigma),
          c2(sqrt((ClusterSizeY + 1) / 2 * (ClusterSizeX + 1) / 2)),
          c3(sqrt(ClusterSizeX * ClusterSizeY)),
          m_pedestal(image_size[0], image_size[1], min_pedestal_samples),
          m_clusters(capacity), m_threshold({image_size[0], image_size[1]}, 0),
          m_pd_corrected_frame({image_size[0], image_size[1]}, 0) {
        LOG(logDEBUG) << "ClusterFinder: "
                      << "image_size: " << image_size[0] << "x" << image_size[1]
                      << ", nSigma: " << nSigma << ", capacity: " << capacity
                      << ", min_pedestal_samples: " << min_pedestal_samples;
    }

    /**
     * @brief Construct a cluster finder from a state, taking the image
     * shape, nSigma and min_pedestal_samples from it.
     * @param state State of a finder with the same cluster size.
     * @param capacity Initial cluster-vector capacity.
     * @throws std::runtime_error if the state is empty or not valid, see
     * set_state().
     */
    explicit ClusterFinder(const ClusterFinderState &state,
                           size_t capacity = 1000000)
        : ClusterFinder(state.threshold.shape(),
                        static_cast<PEDESTAL_TYPE>(state.n_sigma), capacity,
                        state.pedestal.n_samples) {
        set_state(state);
    }

    /**
     * @brief Return a copy of the complete state.
     *
     * A finder given this state continues exactly as this one would,
     * whether its pedestal is still initializing or ready. Clusters that
     * have not been taken with steal_clusters() are not included.
     */
    ClusterFinderState state() const {
        ClusterFinderState state{Dtype(typeid(CT)),
                                 ClusterSizeX,
                                 ClusterSizeY,
                                 static_cast<double>(m_nSigma),
                                 NDArray<double, 2>(m_image_size),
                                 m_pedestal.state()};
        for (ssize_t i = 0; i < m_threshold.size(); ++i) {
            state.threshold[i] = static_cast<double>(m_threshold[i]);
        }
        return state;
    }

    /**
     * @brief Check that set_state() would accept a state, without changing
     * the finder.
     * @throws std::runtime_error if the state is not valid, see set_state().
     */
    void check_state(const ClusterFinderState &state) const {
        if (state.cluster_size_x != ClusterSizeX ||
            state.cluster_size_y != ClusterSizeY) {
            throw std::runtime_error(fmt::format(
                "ClusterFinder state is for {}x{} clusters, this finder "
                "has {}x{} clusters",
                int{state.cluster_size_x}, int{state.cluster_size_y},
                int{ClusterSizeX}, int{ClusterSizeY}));
        }
        if (state.threshold.shape() != m_image_size) {
            throw std::runtime_error(fmt::format(
                "ClusterFinder state has a threshold of shape ({}, {}), "
                "expected ({}, {})",
                state.threshold.shape(0), state.threshold.shape(1),
                m_image_size[0], m_image_size[1]));
        }
        m_pedestal.check_state(state.pedestal);
    }

    /**
     * @brief Replace the complete state, including nSigma and
     * min_pedestal_samples.
     *
     * The threshold is taken from the state and not recomputed. Clusters
     * that have not been taken with steal_clusters() are dropped; the
     * capacity of the cluster vector is kept. The state can come from a
     * finder with another cluster value type, frame type or pedestal type;
     * its cluster_dtype and the dtype of its pedestal are not used.
     * @param state State of a finder with the same cluster size, whose
     * threshold and pedestal have the image shape of this finder. The
     * values of n_sigma and the threshold are not checked.
     * @throws std::runtime_error if the state is not valid. The finder is
     * then left unchanged.
     */
    void set_state(const ClusterFinderState &state) {
        check_state(state);
        m_pedestal.set_state(state.pedestal);

        m_nSigma = static_cast<PEDESTAL_TYPE>(state.n_sigma);
        for (ssize_t i = 0; i < m_threshold.size(); ++i) {
            m_threshold[i] = static_cast<PEDESTAL_TYPE>(state.threshold[i]);
        }
        m_clusters = ClusterVector<ClusterType>(m_clusters.capacity());
    }

    /**
     * @brief Set the noise multiplier used for threshold calculation.
     *
     * The threshold is recomputed immediately if the pedestal is ready,
     * otherwise when the pedestal becomes ready.
     * @param nSigma New per-pixel noise multiplier.
     */
    void set_nSigma(PEDESTAL_TYPE nSigma) {
        m_nSigma = nSigma;
        if (m_pedestal.ready()) {
            update_threshold();
        }
    }

    /** @brief Return the current noise multiplier used for threshold
     * calculation. */
    PEDESTAL_TYPE get_nSigma() const { return m_nSigma; }

    /**
     * @brief Add a dark frame to the pedestal estimator.
     *
     * The threshold is initialized automatically when the pedestal first
     * becomes ready. Later frames update the ready pedestal.
     * @param frame Dark frame matching the configured image shape.
     * @throws std::runtime_error if the frame shape does not match.
     */
    void push_pedestal_frame(NDView<FRAME_TYPE, 2> frame) {
        if (!m_pedestal.ready()) {
            m_pedestal.add_init_frame(frame);
            // Initialize the threshold when the pedestal becomes ready.
            if (m_pedestal.ready()) {
                update_threshold();
            }
        } else {
            m_pedestal.push_ema(frame);
        }
    }

    /** @brief Return a copy of the per-pixel pedestal mean. */
    NDArray<PEDESTAL_TYPE, 2> pedestal() { return m_pedestal.mean(); }

    /** @brief Return the per-pixel pedestal standard deviation (noise). */
    NDArray<PEDESTAL_TYPE, 2> noise() { return m_pedestal.std(); }

    /**
     * @brief Replace the pedestal with one taken elsewhere, for example
     * from a dark run processed with a FastPedestal.
     *
     * nSigma and the clusters found so far are kept. The threshold follows
     * the rule of the finder: it is recomputed as noise multiplied by
     * nSigma if the new pedestal is ready, otherwise it is left as it is
     * until pedestal frames make the pedestal ready. min_pedestal_samples
     * becomes the n_samples of the state.
     * @param state State of a pedestal with the image shape of this
     * finder, of any PEDESTAL_TYPE.
     * @throws std::runtime_error if the state is not valid, see
     * FastPedestal::set_state(). The finder is then left unchanged.
     */
    void set_pedestal(const FastPedestalState &state) {
        m_pedestal.set_state(state);
        if (m_pedestal.ready()) {
            update_threshold();
        }
    }

    /**
     * @brief Replace the pedestal with a copy of a FastPedestal of any
     * PEDESTAL_TYPE, as set_pedestal() does with its state.
     * @param pedestal Pedestal with the image shape of this finder.
     * @throws std::runtime_error if the shape does not match. The finder is
     * then left unchanged.
     */
    template <typename T> void set_pedestal(const FastPedestal<T> &pedestal) {
        set_pedestal(pedestal.state());
    }

    /**
     * @brief Return a copy of the pedestal as it is now, for example to
     * give it to another finder with set_pedestal().
     */
    FastPedestal<PEDESTAL_TYPE> get_pedestal() const { return m_pedestal; }

    /** @brief Clear the pedestal and mark it as not ready. */
    void clear_pedestal() { m_pedestal.clear(); }

    /**
     * @brief Return whether enough pedestal frames have been pushed to find
     * clusters.
     */
    bool pedestal_ready() const { return m_pedestal.ready(); }

    /**
     * @brief Recompute the threshold as noise multiplied by nSigma.
     * @throws std::runtime_error if the pedestal is not ready.
     */
    void update_threshold() {
        if (!m_pedestal.ready()) {
            throw std::runtime_error(
                "Pedestal is not ready, cannot update threshold");
        }
        m_threshold = m_pedestal.std() * m_nSigma;
    }

    /**
     * @brief Move out all accumulated clusters and reset the internal vector.
     * @param realloc_same_capacity Preserve the previous capacity when true.
     * @return The accumulated clusters and their frame metadata.
     */
    ClusterVector<ClusterType>
    steal_clusters(bool realloc_same_capacity = false) {
        ClusterVector<ClusterType> tmp = std::move(m_clusters);
        if (realloc_same_capacity)
            m_clusters = ClusterVector<ClusterType>(tmp.capacity());
        else
            m_clusters = ClusterVector<ClusterType>{};
        return tmp;
    }

  private:
    /**
     * @brief Process a single pixel: scan its cluster window, decide whether it
     * is a photon or a pedestal value, and store the cluster if needed.
     * @tparam CheckBounds Skip out-of-image neighbours when true; assume the
     * complete window is in bounds when false. Skipped cluster values remain 0.
     */
    template <bool CheckBounds>
    void process_pixel(const NDView<FRAME_TYPE, 2> &frame, const int iy,
                       const int ix) {

        constexpr int dy = ClusterSizeY / 2;
        constexpr int dx = ClusterSizeX / 2;
        constexpr int has_center_pixel_x = ClusterSizeX % 2;
        constexpr int has_center_pixel_y = ClusterSizeY % 2;

        PEDESTAL_TYPE max = std::numeric_limits<PEDESTAL_TYPE>::lowest();
        PEDESTAL_TYPE total = 0;

        const int cols = static_cast<int>(frame.shape(1));
        const int rows = static_cast<int>(frame.shape(0));
        const auto center =
            (static_cast<std::size_t>(iy) * static_cast<std::size_t>(cols)) +
            static_cast<std::size_t>(ix);
        const auto *corrected = m_pd_corrected_frame.data();
        const PEDESTAL_TYPE threshold = m_threshold.data()[center];
        const PEDESTAL_TYPE value = corrected[center];

        if (value < -threshold)
            return; // NEGATIVE_PEDESTAL, nothing to do for this pixel
                    // TODO! No pedestal update???

        for (int ir = -dy; ir < dy + has_center_pixel_y; ir++) {
            const int y = iy + ir;
            if constexpr (CheckBounds) {
                if (y < 0 || y >= rows)
                    continue;
            }

            const auto *row = corrected + static_cast<std::size_t>(y) * cols;
            for (int ic = -dx; ic < dx + has_center_pixel_x; ic++) {
                const int x = ix + ic;
                if constexpr (CheckBounds) {
                    if (x < 0 || x >= cols)
                        continue;
                }

                const PEDESTAL_TYPE val = row[x];
                total += val;
                max = std::max(max, val);
            }
        }

        if ((max > threshold)) {
            if (value < max)
                return; // Not max go to the next pixel, no pedestal update
        } else if (total > c3 * threshold) {
            // pass, store the cluster below
        } else {
            m_pedestal.push_ema_unchecked(center, frame.data()[center]);
            return; // It was a pedestal value nothing to store
        }

        // Store cluster
        if (value == max) {
            ClusterType cluster{};
            cluster.x = ix;
            cluster.y = iy;

            int i = 0;
            for (int ir = -dy; ir < dy + has_center_pixel_y; ir++) {
                const int y = iy + ir;
                for (int ic = -dx; ic < dx + has_center_pixel_x; ic++, i++) {
                    const int x = ix + ic;
                    if constexpr (CheckBounds) {
                        if (x < 0 || x >= cols || y < 0 || y >= rows)
                            continue;
                    }

                    const PEDESTAL_TYPE corrected_value =
                        corrected[(static_cast<std::size_t>(y) * cols) + x];
                    // If the cluster type is an integral type, and the
                    // pedestal is a floating point type then we need to
                    // round the value before storing it
                    if constexpr (std::is_integral_v<CT> &&
                                  std::is_floating_point_v<PEDESTAL_TYPE>) {
                        cluster.data[i] =
                            static_cast<CT>(std::lround(corrected_value));
                    }
                    // On the other hand if both are floating point or both
                    // are integral then we can just static cast directly
                    else {
                        cluster.data[i] = static_cast<CT>(corrected_value);
                    }
                }
            }

            // Add the cluster to the output ClusterVector
            m_clusters.push_back(cluster);
        }
    }

  public:
    /**
     * @brief Find clusters in one frame and update eligible pedestal pixels.
     * @param frame Input frame matching the configured image shape.
     * @param frame_number Metadata assigned to the accumulated clusters.
     * @pre frame has the same shape as image_size passed to the constructor.
     * @throws std::runtime_error if the pedestal is not ready.
     * @note Clusters accumulate until steal_clusters() is called.
     */
    void find_clusters(NDView<FRAME_TYPE, 2> frame, uint64_t frame_number = 0) {

        // // TODO! deal with even size clusters
        // // currently 3,3 -> +/- 1
        // //  4,4 -> +/- 2
        if (!m_pedestal.ready()) {
            throw std::runtime_error(
                "Pedestal is not ready, cannot find clusters");
        }

        constexpr int dy = ClusterSizeY / 2;
        constexpr int dx = ClusterSizeX / 2;
        constexpr int has_center_pixel_x = ClusterSizeX % 2;
        constexpr int has_center_pixel_y = ClusterSizeY % 2;

        // Largest neighbour offset below/right of the current pixel. Pixels
        // further than this from an edge have their whole window in bounds.
        constexpr int down = dy + has_center_pixel_y - 1;
        constexpr int right = dx + has_center_pixel_x - 1;

        m_clusters.set_frame_number(frame_number);

        const int rows = static_cast<int>(frame.shape(0));
        const int cols = static_cast<int>(frame.shape(1));

        // TODO! See if we can get the same performace using the operator-
        // m_pd_corrected_frame = frame - m_pedestal.view();

        // here we should be able to safely assume that the frame and corrected
        // frame have the same size
        auto n_pixels = frame.size();
        auto pd = m_pedestal.view().data();
        auto corrected = m_pd_corrected_frame.data();
        auto frame_data = frame.data();
        for (ssize_t i = 0; i < n_pixels; i++) {
            corrected[i] = static_cast<PEDESTAL_TYPE>(frame_data[i]) - pd[i];
        }

        // Interior pixels can skip the per-neighbour bounds checks; pixels
        // within dx/dy of an edge take the bounds-checked path. Iteration order
        // (row-major, increasing ix) is preserved so results are identical.
        const int ix_begin = dx;
        const int ix_end = cols - right; // exclusive

        for (int iy = 0; iy < rows; iy++) {
            const bool interior_row = iy >= dy && iy < rows - down;

            if (!interior_row || ix_begin >= ix_end) {
                for (int ix = 0; ix < cols; ix++)
                    process_pixel<true>(frame, iy, ix);
                continue;
            }

            for (int ix = 0; ix < ix_begin; ix++)
                process_pixel<true>(frame, iy, ix);
            for (int ix = ix_begin; ix < ix_end; ix++)
                process_pixel<false>(frame, iy, ix);
            for (int ix = ix_end; ix < cols; ix++)
                process_pixel<true>(frame, iy, ix);
        }
    }
    /// @brief Assumes that active pixels in the frame are rare
    ///        and utilizes this assumption to reduce the computation
    ///        cost of cluster finding from
    ///        O(cluster_tile_size*frame_size) to
    ///        O(cluster_tiles_size*candidate_pix_count + frame_size)
    void find_clusters_sparse(NDView<FRAME_TYPE, 2> frame,
                              uint64_t frame_number = 0) {

        // for triggering at 5/3 sigma (3x3), we should expect ~4% false
        // triggers for triggering at 5/5 sigma (5x5), we should expect ~15%
        // false triggers
        // TODO: the following constant should be controllable by the user
        const float expected_max_candidate_fraction = 0.2;
        const uint8_t dy = ClusterSizeY / 2;
        const uint8_t dx = ClusterSizeX / 2;
        const uint8_t has_center_pixel_x = ClusterSizeX % 2;
        const uint8_t has_center_pixel_y = ClusterSizeY % 2;

        const IDX_2D_TYPE ny = frame.shape(0);
        const IDX_2D_TYPE nx = frame.shape(1);

        m_clusters.set_frame_number(frame_number);

        // 1. Ensure capacity exists (only allocates ONCE at start)
        auto total_pixels = static_cast<size_t>(nx) * ny;
        if (m_near_photon.size() != total_pixels) {
            // near candidate array needs to be allocated
            m_near_photon.assign(total_pixels, 0);
            // on this occasion also reserve space for candidates
            m_photon_candidate_xy.reserve(
                static_cast<size_t>(ny * nx * expected_max_candidate_fraction));
        } else {
            // near_photon array was already allocated
            // we can just reset the auxiliary data structures
            std::fill(m_near_photon.begin(), m_near_photon.end(), 0);
            m_photon_candidate_xy.clear();
        }

        // First pass - cheap single pixel test to build the candidate list

        for (IDX_2D_TYPE iy = 0; iy < ny; iy++) {
            for (IDX_2D_TYPE ix = 0; ix < nx; ix++) {
                PEDESTAL_TYPE rms = m_pedestal.std(iy, ix);
                PEDESTAL_TYPE value = frame(iy, ix) - m_pedestal.mean(iy, ix);
                if (value > m_nSigma * rms / c3) {
                    m_photon_candidate_xy.push_back(to_1D_coord(ix, iy));
                }
            }
        }

        // Second pass - only for the (sparse) candidates, do the full 8
        // neighbor search and store clusters, same logic as find_clusters
        // additionally store the neighbor flag for pedestal update
        for (uint32_t k = 0; k < m_photon_candidate_xy.size(); k++) {
            auto [ix, iy] = to_2d_coord(m_photon_candidate_xy[k]);
            PEDESTAL_TYPE max = std::numeric_limits<FRAME_TYPE>::min();
            PEDESTAL_TYPE total = 0;
            PEDESTAL_TYPE rms = m_pedestal.std(iy, ix);
            PEDESTAL_TYPE value = frame(iy, ix) - m_pedestal.mean(iy, ix);

            for (int ir = -dy; ir < dy + has_center_pixel_y; ir++) {
                for (int ic = -dx; ic < dx + has_center_pixel_x; ic++) {
                    if (ix + ic >= 0 && ix + ic < nx && iy + ir >= 0 &&
                        iy + ir < ny) {
                        PEDESTAL_TYPE val = frame(iy + ir, ix + ic) -
                                            m_pedestal.mean(iy + ir, ix + ic);

                        total += val;
                        max = std::max(max, val);
                    }
                }
            }

            if (value != max ||
                (total <= c3 * m_nSigma * rms && value < m_nSigma * rms))
                continue; // not the local maximum, or not enough signal

            IDX_2D_TYPE y0 = std::max(0, iy - dy);
            IDX_2D_TYPE y1 = std::min(ny - 1, iy + dy - 1 + has_center_pixel_y);
            IDX_2D_TYPE x0 = std::max(0, ix - dx);
            IDX_2D_TYPE x1 = std::min(nx - 1, ix + dx - 1 + has_center_pixel_x);

            for (int ir = y0; ir <= y1; ir++) {
                std::fill(&m_near_photon[ir * nx + x0],
                          &m_near_photon[ir * nx + x1] + 1, 1);
            }

            ClusterType cluster{};
            cluster.x = ix;
            cluster.y = iy;

            uint32_t i = 0;
            for (int ir = -dy; ir < dy + has_center_pixel_y; ir++) {
                for (int ic = -dx; ic < dx + has_center_pixel_x; ic++) {
                    if (ix + ic >= 0 && ix + ic < nx && iy + ir >= 0 &&
                        iy + ir < ny) {

                        if constexpr (std::is_integral_v<CT> &&
                                      std::is_floating_point_v<PEDESTAL_TYPE>) {
                            auto tmp =
                                std::lround(frame(iy + ir, ix + ic) -
                                            m_pedestal.mean(iy + ir, ix + ic));
                            cluster.data[i] = static_cast<CT>(tmp);
                        } else {
                            auto tmp = frame(iy + ir, ix + ic) -
                                       m_pedestal.mean(iy + ir, ix + ic);
                            cluster.data[i] = static_cast<CT>(tmp);
                        }
                    }
                    i++;
                }
            }

            m_clusters.push_back(cluster);
        }

        // Third pass - plain flag lookup, no neighbor search. Update the
        // pedestal for every pixel that is not seed and does not
        // overlap with cluster window
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                if (m_near_photon[iy * nx + ix])
                    continue;
                PEDESTAL_TYPE rms = m_pedestal.std(iy, ix);
                PEDESTAL_TYPE value = frame(iy, ix) - m_pedestal.mean(iy, ix);
                if (value < -m_nSigma * rms)
                    continue; // NEGATIVE_PEDESTAL, skip update
                m_pedestal.push_fast(iy, ix, frame(iy, ix));
            }
        }
    }

  private:
    IDX_1D_TYPE to_1D_coord(IDX_2D_TYPE x, IDX_2D_TYPE y) {
        constexpr uint8_t shift_dist = 8 * sizeof(IDX_1D_TYPE) / 2;
        constexpr IDX_1D_TYPE mask =
            (static_cast<IDX_1D_TYPE>(1) << shift_dist) - 1;
        return (static_cast<IDX_1D_TYPE>(x) << shift_dist) |
               (static_cast<IDX_1D_TYPE>(y) & mask);
    }

    std::pair<IDX_2D_TYPE, IDX_2D_TYPE> to_2d_coord(IDX_1D_TYPE xy) {
        constexpr uint8_t shift_dist = 8 * sizeof(IDX_1D_TYPE) / 2;
        constexpr IDX_1D_TYPE mask =
            (static_cast<IDX_1D_TYPE>(1) << shift_dist) - 1;
        return {static_cast<IDX_2D_TYPE>(xy >> shift_dist),
                static_cast<IDX_2D_TYPE>(xy & mask)};
    }
};

} // namespace aare
