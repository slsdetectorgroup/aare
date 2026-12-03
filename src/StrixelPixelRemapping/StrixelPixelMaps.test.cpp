#include "aare/StrixelPixelRemapping/StrixelPixelMaps.hpp"

#include <catch2/catch_test_macros.hpp>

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

    const auto combined = detail::combine_group_maps_horizontal(a, b, 4);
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
    CHECK_THROWS_AS(detail::combine_group_maps_horizontal(a, different_height, 1),
                    std::logic_error);
}
