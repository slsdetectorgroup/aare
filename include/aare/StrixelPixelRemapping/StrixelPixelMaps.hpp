#include "aare/StrixelPixelRemapping/BaseStrixelPixelMap.hpp"
#include "aare/StrixelPixelRemapping/StrixelPixelRemapConfig.hpp"

namespace aare::remap {

namespace detail {
// ============================================================
// Internal implementation details
// ============================================================
// Current quick-and-dirty inclusion of a helper function to combine group maps.
// This becomes necessary for sensors like Quad_iLGAD that combine two
// independent mapping regions separated by invalid gap rows. (Used to live as
// `combine_maps` in RemapAlgorithm, but arguably should not be part of that
// public API). Eventually, one could instead split RemapGenerate into hpp and
// cpp and make this one live in an unnamed namespace inside the cpp so that it
// cannot be exposed to the user through the public API (if we want to avoid
// that)
/**
 * @brief Combine TWO vertically ordered group remapping maps.
 *
 * Concatenates the maps in the order provided, inserting `gap_rows`
 * rows of invalid entries (-1) between consecutive groups.
 *
 * The input maps must be ordered in the desired output order.
 * Both maps must have the same number of columns.
 *
 * The returned effective ROI is the bounding ROI covering the
 * effective ROIs of both input groups. It describes the physical
 * source-pixel region and does not encode the artificial strixel
 * gap rows in the output map.
 *
 * @param first Group map that comes first in output space.
 * @param second Group map that comes second in output space.
 * @param gap_rows Number of invalid strixel rows inserted between groups.
 *
 * @return Combined strixel-to-pixel map.
 *
 * @throws std::logic_error if group maps have different widths.
 */
defs::StrixelGroupToPixelMap
combine_group_maps(defs::StrixelGroupToPixelMap const &first,
                   defs::StrixelGroupToPixelMap const &second,
                   size_t gap_rows) {

    const ssize_t ncols = first.map.shape(1);

    // Make sure both maps have the same width.
    if (second.map.shape(1) != ncols) {
        throw std::logic_error("Cannot combine maps with different numbers "
                               "of columns");
    }

    // Check effective ROIs line up
    if (first.effective_roi.xmin != second.effective_roi.xmin ||
        first.effective_roi.xmax != second.effective_roi.xmax) {
        throw std::logic_error(
            "Cannot combine group maps with different x extents");
    }

    // Calculate total number of output rows.
    ssize_t total_rows = 0;
    total_rows = first.map.shape(0) + second.map.shape(0) +
                 static_cast<ssize_t>(gap_rows);

    // Allocate and initialize with -1.
    //
    // -1 represents an output strixel position that has
    // no corresponding input pixel.
    NDArray<ssize_t, 2> combined({total_rows, ncols}, -1);

    // Copy maps into the combined output.
    auto copy_map = [&](auto const &source, ssize_t destination_row) {
        const ssize_t nrows = source.map.shape(0);

        for (ssize_t row = 0; row < nrows; ++row) {
            for (ssize_t col = 0; col < ncols; ++col) {
                combined(destination_row + row, col) = source.map(row, col);
            }
        }
    };

    const ssize_t first_row = 0;
    const ssize_t second_row = first.map.shape(0) + gap_rows;

    copy_map(first, first_row);
    copy_map(second, second_row);

    // Bounding pixel ROI covered by the combined groups.
    InclusiveROI effective_roi = first.effective_roi;

    effective_roi.xmin =
        std::min(effective_roi.xmin, second.effective_roi.xmin);
    effective_roi.xmax =
        std::max(effective_roi.xmax, second.effective_roi.xmax);
    effective_roi.ymin =
        std::min(effective_roi.ymin, second.effective_roi.ymin);
    effective_roi.ymax =
        std::max(effective_roi.ymax, second.effective_roi.ymax);

    return {std::move(combined), effective_roi};
}

/**
 * @brief Combine TWO horizontally ordered group remapping maps.
 *
 * Concatenates the maps left to right in the order provided, inserting
 * `gap_cols` columns of invalid entries (-1) between them. This is the
 * horizontal counterpart of `combine_group_maps`.
 *
 * Both maps must have the same number of rows and cover the same y extent.
 *
 * The returned effective ROI is the bounding ROI covering the effective ROIs
 * of both input maps. It describes the physical source-pixel region and does
 * not encode the artificial strixel gap columns in the output map.
 *
 * @param first Group map that comes first (left) in output space.
 * @param second Group map that comes second (right) in output space.
 * @param gap_cols Number of invalid strixel columns inserted between the maps.
 *
 * @return Combined strixel-to-pixel map.
 *
 * @throws std::logic_error if the maps have different heights.
 */
inline defs::StrixelGroupToPixelMap
combine_group_maps_horizontal(defs::StrixelGroupToPixelMap const &first,
                              defs::StrixelGroupToPixelMap const &second,
                              size_t gap_cols) {

    const ssize_t nrows = first.map.shape(0);

    if (second.map.shape(0) != nrows) {
        throw std::logic_error(
            "Cannot combine maps with different numbers of rows");
    }

    if (first.effective_roi.ymin != second.effective_roi.ymin ||
        first.effective_roi.ymax != second.effective_roi.ymax) {
        throw std::logic_error(
            "Cannot combine group maps with different y extents");
    }

    const ssize_t ncols_first = first.map.shape(1);
    const ssize_t ncols_second = second.map.shape(1);
    const ssize_t total_cols =
        ncols_first + ncols_second + static_cast<ssize_t>(gap_cols);

    // -1 represents an output strixel position without a source pixel.
    NDArray<ssize_t, 2> combined({nrows, total_cols}, -1);

    auto copy_map = [&](auto const &source, ssize_t destination_col) {
        for (ssize_t row = 0; row < nrows; ++row) {
            for (ssize_t col = 0; col < source.map.shape(1); ++col) {
                combined(row, destination_col + col) = source.map(row, col);
            }
        }
    };

    copy_map(first, 0);
    copy_map(second, ncols_first + static_cast<ssize_t>(gap_cols));

    // Bounding pixel ROI covered by the combined maps.
    InclusiveROI effective_roi = first.effective_roi;
    effective_roi.xmin =
        std::min(effective_roi.xmin, second.effective_roi.xmin);
    effective_roi.xmax =
        std::max(effective_roi.xmax, second.effective_roi.xmax);
    effective_roi.ymin =
        std::min(effective_roi.ymin, second.effective_roi.ymin);
    effective_roi.ymax =
        std::max(effective_roi.ymax, second.effective_roi.ymax);

    return {std::move(combined), effective_roi};
}

} // namespace detail

/**
 * @brief StrixeltoPixelMap for a JUNGFRAU single-chip multi-pitch iLGAD sensor
 */
class Jungfrau_iLGAD_StrixelPixelMap : public aare::remap::StrixelPixelMap<3> {

  public:
    /**
     * @brief Construct a new Jungfrau_iLGAD_StrixelPixelMap object.
     * @param module_placement Placement and orientation of the sensor on the
     * module.
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     */
    Jungfrau_iLGAD_StrixelPixelMap(
        const defs::SensorModulePlacement &module_placement,
        const defs::BondShift &bond_shift = {0, 0})
        : StrixelPixelMap<3>(config::jungfrau::SingleChipMP_iLGAD,
                             module_placement, bond_shift) {}
};

/**
 * @brief StrixeltoPixelMap for a JUNGFRAU single-chip multi-pitch TEW sensor
 */
class Jungfrau_TEW_StrixelPixelMap : public aare::remap::StrixelPixelMap<3> {

  public:
    /**
     * @brief Construct a new Jungfrau_TEW_StrixelPixelMap object.
     * @param module_placement Placement and orientation of the sensor on the
     * module.
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     */
    Jungfrau_TEW_StrixelPixelMap(
        const defs::SensorModulePlacement &module_placement,
        const defs::BondShift &bond_shift = {0, 0})
        : StrixelPixelMap<3>(config::jungfrau::SingleChipMP_TEW,
                             module_placement, bond_shift) {}
};

/**
 * @brief StrixeltoPixelMap for a JUNGFRAU single-chip quad iLGAD sensor
 * @note the individual strixel groups are combined into a single map with a gap
 * of invalid strixel rows in between.
 */
class Jungfrau_iLGAD_Quad_StrixelPixelMap
    : public aare::remap::StrixelPixelMap<2, 1> {

  public:
    /**
     * @brief Construct a new Jungfrau_iLGAD_Quad_StrixelPixelMap object.
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     */
    Jungfrau_iLGAD_Quad_StrixelPixelMap(const defs::BondShift &bond_shift = {0,
                                                                             0})
        : StrixelPixelMap<2, 1>(config::jungfrau::Quad_iLGAD,
                                aare::remap::config::jungfrau::Quad,
                                bond_shift) {}

    /**
     * @brief Calculate the strixel-to-pixel order maps for all strixel groups
     * based on the user-specified ROI.
     * @param user_roi User-specified ROI in the module's native coordinate
     * system.
     * @note This implementation combines the two strixel groups into a single
     * map with a gap of invalid strixel rows in between.
     */
    void calculate_map(const ROI &user_roi) override {
        m_user_roi = toInclusiveROI(user_roi);

        auto quad_bottom_half =
            strixel_to_pixel_map(m_sensorconfig.group_configs[0]);
        auto quad_top_half =
            strixel_to_pixel_map(m_sensorconfig.group_configs[1]);

        if (quad_bottom_half.map.size() == 0) {
            m_group_maps[0] = quad_top_half;
            return;
        } else if (quad_top_half.map.size() == 0) {
            m_group_maps[0] = quad_bottom_half;
            return;
        } else {
            // TODO: good idea to combine?
            m_group_maps[0] = detail::combine_group_maps(
                quad_bottom_half, quad_top_half,
                config::jungfrau::Quad_iLGAD_strixel_gap_rows);
        }
    }
};

namespace detail {
/**
 * @brief Shared implementation for quads that carry two identical sensors
 * side by side.
 *
 * The quad (Chip1+Chip2+Chip5+Chip6) carries two identical sensors: the left
 * one spans Chip1+Chip5, the right one Chip2+Chip6. Each sensor consists of a
 * bottom and a top strixel group. The sensor configuration has four groups in
 * the order: left bottom, left top, right bottom, right top.
 *
 * The four groups are combined into a single map:
 * - the bottom and the top half of each sensor are joined vertically with
 *   `gap_rows` invalid strixel rows in between,
 * - the left and the right sensor are joined horizontally with `gap_cols`
 *   invalid strixel columns in between.
 *
 * Parts that are not covered by the user ROI are left out together with their
 * gap: a ROI that only covers one sensor gives that sensor alone, and a ROI
 * that only covers one half of a sensor gives that half alone.
 */
class TwoSensorQuadStrixelPixelMap : public StrixelPixelMap<4, 1> {

  public:
    /**
     * @brief Calculate the strixel-to-pixel order maps for all strixel groups
     * based on the user-specified ROI.
     * @param user_roi User-specified ROI in the module's native coordinate
     * system.
     * @note This implementation combines the four strixel groups into a single
     * map, with invalid strixel rows between the halves of each sensor and
     * invalid strixel columns between the two sensors.
     */
    void calculate_map(const ROI &user_roi) override {
        m_user_roi = toInclusiveROI(user_roi);

        const auto &groups = m_sensorconfig.group_configs;

        // Join two maps; if one of them is not covered by the user ROI, the
        // other one is returned without gap.
        auto join = [](const defs::StrixelGroupToPixelMap &first,
                       const defs::StrixelGroupToPixelMap &second,
                       auto combine) -> defs::StrixelGroupToPixelMap {
            if (first.map.size() == 0)
                return second;
            if (second.map.size() == 0)
                return first;
            return combine(first, second);
        };

        auto join_halves = [&](const defs::StrixelGroupToPixelMap &bottom,
                               const defs::StrixelGroupToPixelMap &top) {
            return join(bottom, top, [&](const auto &b, const auto &t) {
                return detail::combine_group_maps(b, t, m_gap_rows);
            });
        };

        const auto left = join_halves(strixel_to_pixel_map(groups[0]),
                                      strixel_to_pixel_map(groups[1]));
        const auto right = join_halves(strixel_to_pixel_map(groups[2]),
                                       strixel_to_pixel_map(groups[3]));

        m_group_maps[0] = join(left, right, [&](const auto &l, const auto &r) {
            return detail::combine_group_maps_horizontal(l, r, m_gap_cols);
        });
    }

  protected:
    /**
     * @param sensor_config Sensor configuration with four strixel groups
     * (left bottom, left top, right bottom, right top).
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     * @param gap_rows Number of invalid strixel rows between the halves.
     * @param gap_cols Number of invalid strixel columns between the sensors.
     */
    TwoSensorQuadStrixelPixelMap(const SensorConfig<4> &sensor_config,
                                 const BondShift &bond_shift, size_t gap_rows,
                                 size_t gap_cols)
        : StrixelPixelMap<4, 1>(sensor_config, config::jungfrau::Quad,
                                bond_shift),
          m_gap_rows(gap_rows), m_gap_cols(gap_cols) {}

  private:
    size_t m_gap_rows;
    size_t m_gap_cols;
};
} // namespace detail

/**
 * @brief StrixeltoPixelMap for the 2026 JUNGFRAU quad with two iLGAD sensors
 * side by side (25 um strixel pitch, multiplicity 3).
 *
 * The quad (Chip1+Chip2+Chip5+Chip6) carries two identical sensors: the left
 * one spans Chip1+Chip5, the right one Chip2+Chip6. Each sensor consists of a
 * bottom and a top strixel group (multiplicity 3, forward ordering).
 *
 * @note The four strixel groups are combined into a single map:
 * - the bottom and the top half of each sensor are joined vertically with
 *   `Quad25_iLGAD_2026_strixel_gap_rows` (12) invalid strixel rows in between,
 * - the left and the right sensor are joined horizontally with
 *   `Quad25_iLGAD_2026_strixel_gap_cols` (6) invalid strixel columns in
 * between.
 *
 * For a user ROI covering the whole quad the resulting map has
 * 750 + 12 + 750 = 1512 rows and 80 + 6 + 80 = 166 columns. Parts that are
 * not covered by the user ROI are left out together with their gap: a ROI
 * that only covers one sensor gives that sensor alone, and a ROI that only
 * covers one half of a sensor gives that half alone.
 */
class Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap
    : public detail::TwoSensorQuadStrixelPixelMap {

  public:
    /**
     * @brief Construct a new Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap object.
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     */
    Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap(
        const defs::BondShift &bond_shift = {0, 0})
        : TwoSensorQuadStrixelPixelMap(
              config::jungfrau::Quad25_iLGAD_2026, bond_shift,
              config::jungfrau::Quad25_iLGAD_2026_strixel_gap_rows,
              config::jungfrau::Quad25_iLGAD_2026_strixel_gap_cols) {}
};

/**
 * @brief StrixeltoPixelMap for the 2026 JUNGFRAU quad with two iLGAD sensors
 * side by side (18.75 um strixel pitch, multiplicity 4).
 *
 * Same layout as Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap, but with
 * strixels of 18.75 um pitch: a strixel is 4 pixels wide and 1/4 pixel high.
 *
 * @note The four strixel groups are combined into a single map:
 * - the bottom and the top half of each sensor are joined vertically with
 *   `Quad18_iLGAD_2026_strixel_gap_rows` (16) invalid strixel rows in between,
 * - the left and the right sensor are joined horizontally with
 *   `Quad18_iLGAD_2026_strixel_gap_cols` (4) invalid strixel columns in
 * between.
 *
 * For a user ROI covering the whole quad the resulting map has
 * 1000 + 16 + 1000 = 2016 rows and 60 + 4 + 60 = 124 columns. Parts that are
 * not covered by the user ROI are left out together with their gap: a ROI
 * that only covers one sensor gives that sensor alone, and a ROI that only
 * covers one half of a sensor gives that half alone.
 */
class Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap
    : public detail::TwoSensorQuadStrixelPixelMap {

  public:
    /**
     * @brief Construct a new Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap object.
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     */
    Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap(
        const defs::BondShift &bond_shift = {0, 0})
        : TwoSensorQuadStrixelPixelMap(
              config::jungfrau::Quad18_iLGAD_2026, bond_shift,
              config::jungfrau::Quad18_iLGAD_2026_strixel_gap_rows,
              config::jungfrau::Quad18_iLGAD_2026_strixel_gap_cols) {}
};

} // namespace aare::remap
