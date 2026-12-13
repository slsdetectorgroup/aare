#include "aare/StrixelPixelRemapping/BaseStrixelPixelMap.hpp"
#include "aare/StrixelPixelRemapping/StrixelPixelRemapConfig.hpp"

#include <array>
#include <functional>
#include <stdexcept>

namespace aare::remap {

namespace detail {

// ============================================================
// Internal implementation details
// ============================================================

/**
 * @brief Represents a grid of strixel group maps that can be combined into a
 * single map. The maps in the grid must have compatible shapes and aligned
 * effective ROIs as one assumes they are to be combined with the same gap_rows
 * and gap_cols. The grid does not own the maps; it only holds references to
 * them. The maps must outlive the grid object.
 *
 * Holds NY rows of NX maps each, indexed as (y, x).
 *
 * @tparam NY Number of maps in y (rows of the grid).
 * @tparam NX Number of maps in x (columns of the grid).
 */
template <size_t NY, size_t NX> class StrixelPixelMapGrid {

    static_assert(NY > 0 && NX > 0, "Grid must contain at least one map");

  public:
    /// Non-owning reference to a map; the referenced map must outlive the grid.
    using MapRef = std::reference_wrapper<const defs::StrixelGroupToPixelMap>;
    using Maps = std::array<std::array<MapRef, NX>, NY>;

    explicit StrixelPixelMapGrid(const Maps &refs) : m_maps(refs) {
        const auto &maps = *this;

        // Make sure all maps can be combined: every map in a grid row must
        // have the same number of rows and the same effective y range, and
        // every map in a grid column the same number of cols and the same
        // effective x range. The first map of each row / column is the
        // reference.
        for (size_t i = 0; i < NY; ++i) {
            const auto &row_ref = maps(i, 0);
            for (size_t j = 0; j < NX; ++j) {
                const auto &col_ref = maps(0, j);
                const auto &current = maps(i, j);

                if (current.map.shape(0) != row_ref.map.shape(0) ||
                    current.map.shape(1) != col_ref.map.shape(1)) {
                    throw std::logic_error(
                        "Cannot combine maps with different numbers "
                        "of rows and cols");
                }

                if (current.effective_roi.ymin != row_ref.effective_roi.ymin ||
                    current.effective_roi.ymax != row_ref.effective_roi.ymax ||
                    current.effective_roi.xmin != col_ref.effective_roi.xmin ||
                    current.effective_roi.xmax != col_ref.effective_roi.xmax) {
                    throw std::logic_error(
                        "Cannot combine maps with misaligned effective "
                        "ROIs");
                }
            }
        }

        // Make sure the grid order matches the spatial order of the
        // effective ROIs (matrix convention): grid row 0 is the top, i.e.
        // the highest y, so y decreases with the grid row index; x increases
        // with the grid column index. ROIs of neighbouring maps must not
        // overlap. Thanks to the alignment check above it is enough to
        // compare neighbours along the first column / first row.
        for (size_t i = 0; i + 1 < NY; ++i) {
            if (maps(i, 0).effective_roi.ymin >=
                maps(i + 1, 0).effective_roi.ymax) {

                throw std::logic_error(
                    "Grid rows are not ordered by decreasing effective "
                    "ROI y");
            }
        }

        for (size_t j = 0; j + 1 < NX; ++j) {

            if (maps(0, j).effective_roi.xmax >=
                maps(0, j + 1).effective_roi.xmin) {
                throw std::logic_error(
                    "Grid columns are not ordered by increasing effective "
                    "ROI x");
            }
        }
    }

  public:
    const defs::StrixelGroupToPixelMap &operator()(const size_t y,
                                                   const size_t x) const {
        return m_maps.at(y).at(x).get();
    }

  private:
    static constexpr size_t maps_in_y = NY;
    static constexpr size_t maps_in_x = NX;

    Maps m_maps;
};

/**
 * @brief Combine a fixed-size 2D grid of strixel group maps into a single map.
 *
 * Concatenates the maps in the grid, inserting `gap_rows` and `gap_cols`
 * of invalid entries (-1) between them.
 *
 *
 * The returned effective ROI is the bounding ROI covering the
 * effective ROIs of the grid. It describes the physical
 * source-pixel region and does not encode the artificial strixel
 * gap rows in the output map.
 *
 * @tparam NY Number of maps in the y direction.
 * @tparam NX Number of maps in the x direction.
 *
 * @param grid The grid of strixel group maps to combine.
 * @param gap_rows Number of invalid strixel rows inserted between groups
 * vertically (default 0)
 * @param gap_cols Number of invalid strixel columns inserted between groups
 * horizontally (default 0)
 *
 * @return Combined strixel-to-pixel map.
 */
template <size_t NY, size_t NX>
defs::StrixelGroupToPixelMap
combine_group_maps(const StrixelPixelMapGrid<NY, NX> &grid,
                   const size_t gap_rows = 0, const size_t gap_cols = 0) {

    // Total output size: map rows down the first column (map cols along the
    // first row), plus the gaps between neighbouring maps.
    ssize_t total_nrows = static_cast<ssize_t>(gap_rows * (NY - 1));
    for (size_t i = 0; i < NY; ++i) {
        total_nrows += grid(i, 0).map.shape(0);
    }

    ssize_t total_ncols = static_cast<ssize_t>(gap_cols * (NX - 1));
    for (size_t j = 0; j < NX; ++j) {
        total_ncols += grid(0, j).map.shape(1);
    }

    // -1 represents an output strixel position that has
    // no corresponding input pixel.
    NDArray<ssize_t, 2> combined_map({total_nrows, total_ncols}, -1);

    ssize_t row_begin = 0;
    ssize_t col_begin = 0;
    for (size_t i = 0; i < NY; ++i) {
        row_begin += (i == 0 ? 0 : grid(i - 1, 0).map.shape(0) + gap_rows);
        col_begin = 0;
        for (size_t j = 0; j < NX; ++j) {
            col_begin += (j == 0 ? 0 : grid(i, j - 1).map.shape(1) + gap_cols);

            // copy the map
            for (ssize_t row = 0; row < grid(i, j).map.shape(0); ++row) {
                for (ssize_t col = 0; col < grid(i, j).map.shape(1); ++col) {
                    combined_map(row_begin + row, col_begin + col) =
                        grid(i, j).map(row, col);
                }
            }
        }
    }

    // merge ROIs:

    // Bounding pixel ROI covered by the combined groups.
    InclusiveROI effective_roi = {
        grid(0, 0).effective_roi.xmin, grid(NY - 1, NX - 1).effective_roi.xmax,
        grid(0, 0).effective_roi.ymin, grid(NY - 1, 0).effective_roi.ymax};

    return {std::move(combined_map), effective_roi};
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

        clear_maps();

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
                detail::StrixelPixelMapGrid<2, 1>(
                    {{{quad_top_half}, {quad_bottom_half}}}),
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

        clear_maps();

        const auto &groups = m_sensorconfig.group_configs;

        const auto bottom_left = strixel_to_pixel_map(groups[0]);
        const auto top_left = strixel_to_pixel_map(groups[1]);
        const auto bottom_right = strixel_to_pixel_map(groups[2]);
        const auto top_right = strixel_to_pixel_map(groups[3]);

        auto is_empty = [](const defs::StrixelGroupToPixelMap &m) {
            return m.map.size() == 0;
        };

        // Which grid rows / columns are covered by the user ROI. The ROI is
        // rectangular, so the non-empty maps always form a rectangle and the
        // grid can be built from the covered rows and columns alone.
        const bool has_top = !is_empty(top_left) || !is_empty(top_right);
        const bool has_bottom =
            !is_empty(bottom_left) || !is_empty(bottom_right);
        const bool has_left = !is_empty(top_left) || !is_empty(bottom_left);
        const bool has_right = !is_empty(top_right) || !is_empty(bottom_right);

        if (!has_top && !has_bottom) {
            return; // nothing covered: keep the empty map
        }
        // Grid in matrix convention: row 0 is the top, column 0 the left.
        if (has_top && has_bottom && has_left && has_right) {
            m_group_maps[0] = combine_group_maps(
                StrixelPixelMapGrid<2, 2>(
                    {{{top_left, top_right}, {bottom_left, bottom_right}}}),
                m_gap_rows, m_gap_cols);
        } else if (has_left && has_right) {
            // one row of maps: the two sensors side by side
            m_group_maps[0] = combine_group_maps(
                has_top
                    ? StrixelPixelMapGrid<1, 2>(StrixelPixelMapGrid<1, 2>::Maps{
                          {{top_left, top_right}}})
                    : StrixelPixelMapGrid<1, 2>(StrixelPixelMapGrid<1, 2>::Maps{
                          {{bottom_left, bottom_right}}}),
                0, m_gap_cols);
        } else if (has_top && has_bottom) {
            // one column of maps: the two halves of one sensor
            m_group_maps[0] = combine_group_maps(
                has_left
                    ? StrixelPixelMapGrid<2, 1>({{{top_left}, {bottom_left}}})
                    : StrixelPixelMapGrid<2, 1>(
                          {{{top_right}, {bottom_right}}}),
                m_gap_rows, 0);
        } else {
            // a single map: nothing to combine
            m_group_maps[0] = has_top ? (has_left ? top_left : top_right)
                                      : (has_left ? bottom_left : bottom_right);
        }
    }

  protected:
    /**
     * @param sensor_config Sensor configuration with four strixel groups
     * (left bottom, left top, right bottom, right top).
     * @param bond_shift Bonding shift applied before the configured sensor
     * rotation.
     * @param gap_rows Number of invalid strixel rows between the halves.
     * @param gap_cols Number of invalid strixel columns between the
     * sensors.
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
