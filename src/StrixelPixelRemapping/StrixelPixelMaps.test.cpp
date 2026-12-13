#include "aare/StrixelPixelRemapping/StrixelPixelMaps.hpp"

#include "aare/StrixelPixelRemapping/StrixelPixelRemapConfig.hpp"

#include <catch2/catch_test_macros.hpp>

#include <set>

using namespace aare;
using namespace aare::remap;

TEST_CASE("combine_group_maps_horizontal: shape, gap and invalid input",
          "[remap][strixel_maps][combine]") {
    defs::StrixelGroupToPixelMap a;
    a.map = NDArray<ssize_t, 2>({2, 2}, 1);
    a.effective_roi = InclusiveROI{0, 5, 0, 1};

    defs::StrixelGroupToPixelMap b;
    b.map = NDArray<ssize_t, 2>({2, 3}, 2);
    b.effective_roi = InclusiveROI{10, 18, 0, 1};

    const auto combined = detail::combine_group_maps(
        detail::StrixelPixelMapGrid<1, 2>(
            detail::StrixelPixelMapGrid<1, 2>::Maps{{{a, b}}}),
        0, 4);
    REQUIRE(combined.map.shape(0) == 2);
    REQUIRE(combined.map.shape(1) == 2 + 4 + 3);
    CHECK(combined.effective_roi == InclusiveROI{0, 18, 0, 1});

    for (ssize_t row = 0; row < 2; ++row) {
        CHECK(combined.map(row, 0) == 1);
        CHECK(combined.map(row, 1) == 1);
        for (ssize_t col = 2; col < 6; ++col)
            CHECK(combined.map(row, col) == -1);
        CHECK(combined.map(row, 6) == 2);
        CHECK(combined.map(row, 8) == 2);
    }

    defs::StrixelGroupToPixelMap different_height;
    different_height.map = NDArray<ssize_t, 2>({3, 3}, 2);
    different_height.effective_roi = InclusiveROI{10, 18, 0, 2};
    CHECK_THROWS_AS(
        detail::combine_group_maps(detail::StrixelPixelMapGrid<1, 2>(
                                       detail::StrixelPixelMapGrid<1, 2>::Maps{
                                           {{a, different_height}}}),
                                   0, 1),
        std::logic_error);
}

TEST_CASE("Quad25_iLGAD_2026 config is consistent",
          "[remap][strixel_maps][quad2026]") {
    using namespace config::jungfrau;

    const auto &groups = Quad25_iLGAD_2026.group_configs;
    CHECK(groups[0].placement_on_sensor ==
          InclusiveROI{8, 247, 257, 506}); // bottom
    CHECK(groups[1].placement_on_sensor == InclusiveROI{8, 247, 5, 254}); // top
    CHECK(groups[2].placement_on_sensor ==
          InclusiveROI{264, 503, 257, 506}); // bottom
    CHECK(groups[3].placement_on_sensor ==
          InclusiveROI{264, 503, 5, 254}); // top

    for (const auto &g : groups) {
        CHECK(g.strixel.multiplicity == 3);
        CHECK(g.routing.mod_order == defs::ModuloOrdering::Forward);
        CHECK(g.placement_on_sensor.width() % 3 == 0);
        CHECK(g.placement_on_sensor.width() == 240);
        CHECK(g.placement_on_sensor.height() == 250);
    }
}

namespace {

// user ROI covering the whole quad (in module coordinates, half open)
const ROI quad_roi{256, 768, 0, 512};
constexpr ssize_t quad_width = 512;

// flattened index in the quad ROI for quad coordinates (x, y)
constexpr ssize_t quad_index(ssize_t x, ssize_t y) {
    return y * quad_width + x;
}

} // namespace

TEST_CASE("Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap: full quad",
          "[remap][strixel_maps][quad2026]") {
    Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap map;
    map.calculate_map(quad_roi);

    const auto &result = map.get_group_map(0);

    // 750 + 12 gap rows + 750, 80 + 6 gap columns + 80
    REQUIRE(result.map.shape(0) == 1512);
    REQUIRE(result.map.shape(1) == 166);
    CHECK(result.effective_roi == InclusiveROI{8, 503, 5, 506});

    SECTION("gap rows and gap columns are invalid") {
        for (ssize_t row = 750; row < 762; ++row)
            for (ssize_t col = 0; col < 166; ++col)
                CHECK(result.map(row, col) == -1);

        for (ssize_t row = 0; row < 1512; ++row)
            for (ssize_t col = 80; col < 86; ++col)
                CHECK(result.map(row, col) == -1);
    }

    SECTION("every active pixel is used exactly once") {
        std::set<ssize_t> used;
        ssize_t n_valid = 0;
        for (ssize_t row = 0; row < result.map.shape(0); ++row) {
            for (ssize_t col = 0; col < result.map.shape(1); ++col) {
                const auto idx = result.map(row, col);
                if (idx >= 0) {
                    ++n_valid;
                    used.insert(idx);
                }
            }
        }
        // 4 groups of 240 x 250 pixels
        CHECK(n_valid == 4 * 240 * 250);
        CHECK(static_cast<ssize_t>(used.size()) == n_valid);
    }

    SECTION("explicit pixels, forward ordering in both halves") {
        // left sensor, bottom half: first pixel row at y = 5
        CHECK(result.map(0, 0) == quad_index(8, 5));
        CHECK(result.map(1, 0) == quad_index(9, 5));
        CHECK(result.map(2, 0) == quad_index(10, 5));
        CHECK(result.map(3, 0) == quad_index(8, 6));
        CHECK(result.map(0, 1) == quad_index(11, 5));
        CHECK(result.map(749, 79) == quad_index(247, 254));

        // left sensor, top half: starts after 12 gap rows, y = 257
        CHECK(result.map(762, 0) == quad_index(8, 257));
        CHECK(result.map(763, 0) == quad_index(9, 257));
        CHECK(result.map(1511, 79) == quad_index(247, 506));

        // right sensor: starts after 6 gap columns
        CHECK(result.map(0, 86) == quad_index(264, 5));
        CHECK(result.map(2, 86) == quad_index(266, 5));
        CHECK(result.map(762, 86) == quad_index(264, 257));
        CHECK(result.map(1511, 165) == quad_index(503, 506));
    }
}

TEST_CASE("Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap: partial ROIs",
          "[remap][strixel_maps][quad2026]") {

    SECTION("only the left sensor") {
        Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap map;
        map.calculate_map(ROI{256, 512, 0, 512});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 1512);
        CHECK(result.map.shape(1) == 80);
        CHECK(result.effective_roi == InclusiveROI{8, 247, 5, 506});
    }

    SECTION("only the right sensor") {
        Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap map;
        map.calculate_map(ROI{512, 768, 0, 512});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 1512);
        CHECK(result.map.shape(1) == 80);
        CHECK(result.effective_roi == InclusiveROI{264, 503, 5, 506});
        // flat index is relative to the user ROI (width 256)
        CHECK(result.map(0, 0) == 5 * 256 + 8);
    }

    SECTION("only the bottom halves of both sensors") {
        Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap map;
        map.calculate_map(ROI{256, 768, 0, 256});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 750);
        CHECK(result.map.shape(1) == 166);
        CHECK(result.effective_roi == InclusiveROI{8, 503, 5, 254});
    }

    SECTION("ROI that does not touch any sensor") {
        Jungfrau_iLGAD_Quad25_2026_StrixelPixelMap map;
        map.calculate_map(ROI{0, 10, 0, 5});
        CHECK(map.get_group_map(0).map.size() == 0);
    }
}

TEST_CASE("Quad18_iLGAD_2026 config is consistent",
          "[remap][strixel_maps][quad2026]") {
    using namespace config::jungfrau;

    // same placement as the 25 um quad, multiplicity 4
    const auto &groups = Quad18_iLGAD_2026.group_configs;
    CHECK(groups[0].placement_on_sensor == InclusiveROI{8, 247, 257, 506});
    CHECK(groups[1].placement_on_sensor == InclusiveROI{8, 247, 5, 254});
    CHECK(groups[2].placement_on_sensor == InclusiveROI{264, 503, 257, 506});
    CHECK(groups[3].placement_on_sensor == InclusiveROI{264, 503, 5, 254});

    for (size_t i = 0; i < groups.size(); ++i) {
        CHECK(groups[i].placement_on_sensor ==
              Quad25_iLGAD_2026.group_configs[i].placement_on_sensor);
        CHECK(groups[i].strixel.multiplicity == 4);
        CHECK(groups[i].strixel.pitch_um == 18.75);
        CHECK(groups[i].routing.mod_order == defs::ModuloOrdering::Forward);
        CHECK(groups[i].placement_on_sensor.width() % 4 == 0);
        CHECK(groups[i].placement_on_sensor.width() / 4 == 60);
        CHECK(groups[i].placement_on_sensor.height() * 4 == 1000);
    }

    // same physical gaps as the 25 um quad: 300 um between the halves of a
    // sensor, 1200 um between the sensors
    CHECK(Quad18_iLGAD_2026_strixel_gap_rows * 75 / 4 ==
          Quad25_iLGAD_2026_strixel_gap_rows * 75 / 3);
    CHECK(Quad18_iLGAD_2026_strixel_gap_cols * 4 * 75 == 16 * 75);
}

TEST_CASE("Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap: full quad",
          "[remap][strixel_maps][quad2026]") {
    Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap map;
    map.calculate_map(quad_roi);

    const auto &result = map.get_group_map(0);

    // 1000 + 16 gap rows + 1000, 60 + 4 gap columns + 60
    REQUIRE(result.map.shape(0) == 2016);
    REQUIRE(result.map.shape(1) == 124);
    CHECK(result.effective_roi == InclusiveROI{8, 503, 5, 506});

    SECTION("gap rows and gap columns are invalid") {
        for (ssize_t row = 1000; row < 1016; ++row)
            for (ssize_t col = 0; col < 124; ++col)
                CHECK(result.map(row, col) == -1);

        for (ssize_t row = 0; row < 2016; ++row)
            for (ssize_t col = 60; col < 64; ++col)
                CHECK(result.map(row, col) == -1);
    }

    SECTION("every active pixel is used exactly once") {
        std::set<ssize_t> used;
        ssize_t n_valid = 0;
        for (ssize_t row = 0; row < result.map.shape(0); ++row) {
            for (ssize_t col = 0; col < result.map.shape(1); ++col) {
                const auto idx = result.map(row, col);
                if (idx >= 0) {
                    ++n_valid;
                    used.insert(idx);
                }
            }
        }
        // 4 groups of 240 x 250 pixels
        CHECK(n_valid == 4 * 240 * 250);
        CHECK(static_cast<ssize_t>(used.size()) == n_valid);
    }

    SECTION("explicit pixels, multiplicity 4, forward ordering") {
        // left sensor, bottom half: first pixel row at y = 5
        CHECK(result.map(0, 0) == quad_index(8, 5));
        CHECK(result.map(1, 0) == quad_index(9, 5));
        CHECK(result.map(2, 0) == quad_index(10, 5));
        CHECK(result.map(3, 0) == quad_index(11, 5));
        CHECK(result.map(4, 0) == quad_index(8, 6));
        CHECK(result.map(0, 1) == quad_index(12, 5));
        CHECK(result.map(999, 59) == quad_index(247, 254));

        // left sensor, top half: starts after 16 gap rows, y = 257
        CHECK(result.map(1016, 0) == quad_index(8, 257));
        CHECK(result.map(1017, 0) == quad_index(9, 257));
        CHECK(result.map(2015, 59) == quad_index(247, 506));

        // right sensor: starts after 4 gap columns
        CHECK(result.map(0, 64) == quad_index(264, 5));
        CHECK(result.map(3, 64) == quad_index(267, 5));
        CHECK(result.map(1016, 64) == quad_index(264, 257));
        CHECK(result.map(2015, 123) == quad_index(503, 506));
    }
}

TEST_CASE("Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap: partial ROIs",
          "[remap][strixel_maps][quad2026]") {

    SECTION("only the left sensor") {
        Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap map;
        map.calculate_map(ROI{256, 512, 0, 512});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 2016);
        CHECK(result.map.shape(1) == 60);
        CHECK(result.effective_roi == InclusiveROI{8, 247, 5, 506});
    }

    SECTION("only the right sensor") {
        Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap map;
        map.calculate_map(ROI{512, 768, 0, 512});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 2016);
        CHECK(result.map.shape(1) == 60);
        CHECK(result.effective_roi == InclusiveROI{264, 503, 5, 506});
        // flat index is relative to the user ROI (width 256)
        CHECK(result.map(0, 0) == 5 * 256 + 8);
    }

    SECTION("only the bottom halves of both sensors") {
        Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap map;
        map.calculate_map(ROI{256, 768, 0, 256});
        const auto &result = map.get_group_map(0);
        CHECK(result.map.shape(0) == 1000);
        CHECK(result.map.shape(1) == 124);
        CHECK(result.effective_roi == InclusiveROI{8, 503, 5, 254});
    }

    SECTION("ROI that does not touch any sensor") {
        Jungfrau_iLGAD_Quad18_2026_StrixelPixelMap map;
        map.calculate_map(ROI{0, 10, 0, 5});
        CHECK(map.get_group_map(0).map.size() == 0);
    }
}
