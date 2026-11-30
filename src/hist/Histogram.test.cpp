// SPDX-License-Identifier: MPL-2.0
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "aare/NDArray.hpp"
#include "aare/hist/Histogram.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using aare::Histogram;
using aare::HistogramAxis;
using aare::HistogramState;
using aare::NDArray;
using aare::NDView;
using Catch::Matchers::ContainsSubstring;

namespace {

NDView<const double, 1> view_of(const std::vector<double> &values) {
    return NDView<const double, 1>(
        values.data(), aare::Shape<1>{static_cast<ssize_t>(values.size())});
}

// The bin a value belongs to by the definition edges[i] <= x < edges[i + 1]
ssize_t bin_by_definition(const HistogramAxis &axis, double x) {
    const auto edges = axis.edges();
    for (ssize_t i = 0; i < axis.n_bins(); ++i) {
        if (x >= edges(i) && x < edges(i + 1))
            return i;
    }
    return -1;
}

} // namespace

TEST_CASE("HistogramAxis with evenly spaced bins", "[histogram]") {
    HistogramAxis axis(4, -1.0, 1.0);

    REQUIRE(axis.n_bins() == 4);
    REQUIRE(axis.min() == -1.0);
    REQUIRE(axis.max() == 1.0);
    REQUIRE(axis.is_uniform());

    const auto edges = axis.edges();
    REQUIRE(edges.size() == 5);
    REQUIRE(edges(0) == -1.0);
    REQUIRE(edges(1) == -0.5);
    REQUIRE(edges(2) == 0.0);
    REQUIRE(edges(3) == 0.5);
    REQUIRE(edges(4) == 1.0);

    const auto centers = axis.centers();
    REQUIRE(centers.size() == 4);
    REQUIRE(centers(0) == -0.75);
    REQUIRE(centers(3) == 0.75);
}

TEST_CASE("HistogramAxis puts a value on an edge in the bin above",
          "[histogram]") {
    HistogramAxis axis(4, -1.0, 1.0);

    REQUIRE(axis.index(-1.0) == 0);
    REQUIRE(axis.index(-0.75) == 0);
    REQUIRE(axis.index(-0.5) == 1);
    REQUIRE(axis.index(0.0) == 2);
    REQUIRE(axis.index(0.5) == 3);
    REQUIRE(axis.index(std::nextafter(1.0, 0.0)) == 3);
}

TEST_CASE("HistogramAxis has no bin for values outside its range",
          "[histogram]") {
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> edges{0.0, 1.0, 10.0};
    // Both kinds of axis behave the same
    for (const auto &axis :
         {HistogramAxis(2, 0.0, 10.0), HistogramAxis(edges)}) {
        REQUIRE(axis.index(std::nextafter(0.0, -1.0)) == -1);
        REQUIRE(axis.index(-5.0) == -1);
        REQUIRE(axis.index(10.0) == -1);
        REQUIRE(axis.index(11.0) == -1);
        REQUIRE(axis.index(inf) == -1);
        REQUIRE(axis.index(-inf) == -1);
        REQUIRE(axis.index(std::numeric_limits<double>::quiet_NaN()) == -1);
    }
}

TEST_CASE("HistogramAxis with given edges", "[histogram]") {
    HistogramAxis axis(std::vector<double>{0.0, 1.0, 10.0, 100.0});

    REQUIRE(axis.n_bins() == 3);
    REQUIRE(axis.min() == 0.0);
    REQUIRE(axis.max() == 100.0);
    REQUIRE_FALSE(axis.is_uniform());

    REQUIRE(axis.index(0.0) == 0);
    REQUIRE(axis.index(0.99) == 0);
    REQUIRE(axis.index(1.0) == 1);
    REQUIRE(axis.index(9.99) == 1);
    REQUIRE(axis.index(10.0) == 2);
    REQUIRE(axis.index(99.0) == 2);

    const auto centers = axis.centers();
    REQUIRE(centers(0) == 0.5);
    REQUIRE(centers(1) == 5.5);
    REQUIRE(centers(2) == 55.0);
}

TEST_CASE("HistogramAxis finds evenly spaced edges", "[histogram]") {
    // Edges as numpy.linspace gives them, which can differ in the last bit
    // from the ones the axis computes itself
    std::vector<double> edges(101);
    const double step = (0.7 - 0.1) / 100;
    for (size_t i = 0; i < edges.size(); ++i)
        edges[i] = 0.1 + static_cast<double>(i) * step;

    HistogramAxis axis(edges);
    REQUIRE(axis.is_uniform());
    REQUIRE(axis == HistogramAxis(edges));
}

TEST_CASE("HistogramAxis bins follow the edges exactly", "[histogram]") {
    std::vector<double> linspace(34);
    for (size_t i = 0; i < linspace.size(); ++i)
        linspace[i] = 0.1 + static_cast<double>(i) * ((0.7 - 0.1) / 33);

    const std::vector<HistogramAxis> axes{
        HistogramAxis(33, 0.1, 0.7), HistogramAxis(linspace),
        HistogramAxis(7, -1e-3, 1e12),
        HistogramAxis(std::vector<double>{-3.0, -1.0, 0.0, 0.25, 4.0})};

    for (const auto &axis : axes) {
        const auto edges = axis.edges();
        for (ssize_t i = 0; i < edges.size(); ++i) {
            const double edge = edges(i);
            for (double x : {std::nextafter(edge, edge - 1.0), edge,
                             std::nextafter(edge, edge + 1.0)}) {
                REQUIRE(axis.index(x) == bin_by_definition(axis, x));
            }
        }
        std::mt19937 generator(7);
        std::uniform_real_distribution<double> value(
            axis.min() - 0.1 * (axis.max() - axis.min()),
            axis.max() + 0.1 * (axis.max() - axis.min()));
        for (int i = 0; i < 2000; ++i) {
            const double x = value(generator);
            REQUIRE(axis.index(x) == bin_by_definition(axis, x));
        }
    }
}

TEST_CASE("HistogramAxis rejects invalid bins", "[histogram]") {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    REQUIRE_THROWS_AS(HistogramAxis(0, 0.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(-1, 0.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(4, 1.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(4, 2.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(4, 0.0, inf), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(4, nan, 1.0), std::invalid_argument);

    using Edges = std::vector<double>;
    REQUIRE_THROWS_AS(HistogramAxis(Edges{}), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(Edges{1.0}), std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(Edges{0.0, 1.0, 1.0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(Edges{0.0, 2.0, 1.0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(Edges{0.0, nan, 1.0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(HistogramAxis(Edges{0.0, 1.0, inf}),
                      std::invalid_argument);
}

TEST_CASE("Histogram in one dimension counts entries", "[histogram]") {
    Histogram<1> hist(HistogramAxis(4, 0.0, 4.0));

    REQUIRE(hist.shape() == aare::Shape<1>{4});
    REQUIRE(hist.n_outside() == 0);
    for (ssize_t i = 0; i < 4; ++i)
        REQUIRE(hist.values()(i) == 0.0);

    hist.fill(0.5);
    hist.fill(2.0);
    hist.fill(2.9);
    hist.fill(3); // any arithmetic type
    hist.fill(4.0);
    hist.fill(-0.1);

    REQUIRE(hist.values()(0) == 1.0);
    REQUIRE(hist.values()(1) == 0.0);
    REQUIRE(hist.values()(2) == 2.0);
    REQUIRE(hist.values()(3) == 1.0);
    REQUIRE(hist.n_outside() == 2);
}

TEST_CASE("Histogram orders its dimensions as its axes", "[histogram]") {
    Histogram<3> hist(
        HistogramAxis(2, 0.0, 2.0), HistogramAxis(3, 0.0, 3.0),
        HistogramAxis(std::vector<double>{0.0, 1.0, 10.0, 100.0, 1000.0}));

    REQUIRE(hist.shape() == aare::Shape<3>{2, 3, 4});
    REQUIRE(hist.axis(0).n_bins() == 2);
    REQUIRE(hist.axis(1).n_bins() == 3);
    REQUIRE(hist.axis(2).n_bins() == 4);
    REQUIRE_THROWS_AS(hist.axis(3), std::out_of_range);
    REQUIRE_THROWS_AS(hist.axis(-1), std::out_of_range);

    hist.fill(1.5, 0.5, 500.0);
    hist.fill(1.5, 0.5, 500.0);
    hist.fill(0.5, 2.5, 5.0);

    double sum = 0;
    for (double count : hist.values())
        sum += count;
    REQUIRE(sum == 3.0);
    REQUIRE(hist.values()(1, 0, 3) == 2.0);
    REQUIRE(hist.values()(0, 2, 1) == 1.0);
}

TEST_CASE("Histogram counts an entry outside any axis once", "[histogram]") {
    Histogram<2> hist(HistogramAxis(2, 0.0, 1.0), HistogramAxis(2, 0.0, 1.0));

    hist.fill(0.5, 2.0);
    hist.fill(2.0, 0.5);
    hist.fill(2.0, 2.0);
    hist.fill(std::numeric_limits<double>::quiet_NaN(), 0.5);

    REQUIRE(hist.n_outside() == 4);
    for (double count : hist.values())
        REQUIRE(count == 0.0);
}

TEST_CASE("Histogram filled from arrays equals one filled entry by entry",
          "[histogram]") {
    const std::array<HistogramAxis, 3> axes{
        HistogramAxis(5, 0.0, 1.0), HistogramAxis(4, -1.0, 1.0),
        HistogramAxis(std::vector<double>{0.0, 0.1, 0.5, 2.0})};
    Histogram<3> from_arrays(axes);
    Histogram<3> one_by_one(axes);

    std::mt19937 generator(11);
    std::uniform_real_distribution<double> value(-0.2, 1.2);
    std::vector<double> x(5000), y(5000), z(5000);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = value(generator);
        y[i] = 2 * value(generator) - 1;
        z[i] = 2 * value(generator);
        one_by_one.fill(x[i], y[i], z[i]);
    }
    from_arrays.fill({view_of(x), view_of(y), view_of(z)});

    REQUIRE(one_by_one.n_outside() > 0);
    REQUIRE(from_arrays.n_outside() == one_by_one.n_outside());
    double sum = 0;
    for (ssize_t i = 0; i < from_arrays.values().size(); ++i) {
        REQUIRE(from_arrays.values().data()[i] ==
                one_by_one.values().data()[i]);
        sum += from_arrays.values().data()[i];
    }
    REQUIRE(sum + static_cast<double>(from_arrays.n_outside()) == 5000.0);
}

TEST_CASE("Histogram rejects arrays of different length", "[histogram]") {
    Histogram<2> hist(HistogramAxis(2, 0.0, 1.0), HistogramAxis(2, 0.0, 1.0));
    const std::vector<double> x{0.1, 0.2, 0.3};
    const std::vector<double> y{0.1, 0.2};

    REQUIRE_THROWS_AS(hist.fill({view_of(x), view_of(y)}),
                      std::invalid_argument);
    REQUIRE(hist.n_outside() == 0);
    for (double count : hist.values())
        REQUIRE(count == 0.0);
}

TEST_CASE("Histogram with integer bin counts", "[histogram]") {
    Histogram<1, uint32_t> hist(HistogramAxis(2, 0.0, 2.0));
    hist.fill(0.5);
    hist.fill(0.5);
    hist.fill(1.5);

    REQUIRE(hist.values()(0) == 2u);
    REQUIRE(hist.values()(1) == 1u);
}

TEST_CASE("Histogram clear keeps the axes", "[histogram]") {
    Histogram<2> hist(HistogramAxis(2, 0.0, 1.0), HistogramAxis(3, 0.0, 1.0));
    hist.fill(0.1, 0.1);
    hist.fill(5.0, 0.1);

    hist.clear();

    REQUIRE(hist.shape() == aare::Shape<2>{2, 3});
    REQUIRE(hist.n_outside() == 0);
    for (double count : hist.values())
        REQUIRE(count == 0.0);
}

TEST_CASE("Histograms with the same axes can be added", "[histogram]") {
    Histogram<2> a(HistogramAxis(2, 0.0, 2.0), HistogramAxis(2, 0.0, 2.0));
    Histogram<2> b(HistogramAxis(2, 0.0, 2.0),
                   HistogramAxis(std::vector<double>{0.0, 1.0, 2.0}));
    a.fill(0.5, 0.5);
    a.fill(9.0, 0.5);
    b.fill(0.5, 0.5);
    b.fill(1.5, 1.5);
    b.fill(9.0, 9.0);

    a += b;

    REQUIRE(a.values()(0, 0) == 2.0);
    REQUIRE(a.values()(1, 1) == 1.0);
    REQUIRE(a.values()(0, 1) == 0.0);
    REQUIRE(a.n_outside() == 2);
    // b is unchanged
    REQUIRE(b.values()(0, 0) == 1.0);
    REQUIRE(b.n_outside() == 1);
}

TEST_CASE("Histograms with different axes cannot be added", "[histogram]") {
    Histogram<1> a(HistogramAxis(2, 0.0, 2.0));
    Histogram<1> other_range(HistogramAxis(2, 0.0, 3.0));
    Histogram<1> other_bins(HistogramAxis(4, 0.0, 2.0));
    a.fill(0.5);
    other_range.fill(0.5);
    other_bins.fill(0.5);

    REQUIRE_THROWS_AS(a += other_range, std::invalid_argument);
    REQUIRE_THROWS_AS(a += other_bins, std::invalid_argument);
    REQUIRE(a.values()(0) == 1.0);
}

TEST_CASE("Histogram state restores a histogram that can be filled further",
          "[histogram]") {
    Histogram<2, uint16_t> hist(
        HistogramAxis(2, 0.0, 2.0),
        HistogramAxis(std::vector<double>{0.0, 1.0, 10.0, 100.0}));
    hist.fill(0.5, 0.5);
    hist.fill(1.5, 50.0);
    hist.fill(1.5, 50.0);
    hist.fill(7.0, 0.5);

    const auto state = hist.state();
    REQUIRE(state.dtype == aare::Dtype(typeid(uint16_t)));
    REQUIRE(state.axes.size() == 2);
    REQUIRE(state.axes[1].edges.size() == 4);
    REQUIRE(state.n_outside == 1);
    REQUIRE(state.values.shape() == aare::Shape<2>{2, 3});
    REQUIRE(state.values(1, 2) == 2.0);

    // Into a histogram with another type of bin counts
    Histogram<2> restored(state);
    REQUIRE(restored.axis(0) == hist.axis(0));
    REQUIRE(restored.axis(1) == hist.axis(1));
    REQUIRE(restored.n_outside() == 1);
    REQUIRE(restored.values()(0, 0) == 1.0);
    REQUIRE(restored.values()(1, 2) == 2.0);

    restored.fill(1.5, 50.0);
    REQUIRE(restored.values()(1, 2) == 3.0);
}

TEST_CASE("Histogram set_state replaces the axes", "[histogram]") {
    Histogram<1> source(HistogramAxis(3, 0.0, 3.0));
    source.fill(2.5);
    Histogram<1> hist(HistogramAxis(10, -1.0, 1.0));
    hist.fill(0.0);
    hist.fill(5.0);

    hist.set_state(source.state());

    REQUIRE(hist.axis(0) == source.axis(0));
    REQUIRE(hist.shape() == aare::Shape<1>{3});
    REQUIRE(hist.values()(2) == 1.0);
    REQUIRE(hist.n_outside() == 0);
}

TEST_CASE("Histogram rejects an invalid state and stays unchanged",
          "[histogram]") {
    Histogram<2> hist(HistogramAxis(2, 0.0, 2.0), HistogramAxis(2, 0.0, 2.0));
    hist.fill(0.5, 0.5);
    const auto valid = hist.state();

    auto missing_axis = valid;
    missing_axis.axes.pop_back();
    REQUIRE_THROWS_WITH(hist.set_state(missing_axis),
                        ContainsSubstring("1 axes, expected 2"));

    auto wrong_shape = valid;
    wrong_shape.values = NDArray<double, 2>({2, 3}, 0.0);
    REQUIRE_THROWS_WITH(hist.set_state(wrong_shape),
                        ContainsSubstring("axis 1") &&
                            ContainsSubstring("values has 3 bins"));

    auto bad_edges = valid;
    bad_edges.axes[0].edges(1) = 5.0;
    REQUIRE_THROWS_WITH(hist.set_state(bad_edges),
                        ContainsSubstring("axis 0") &&
                            ContainsSubstring("strictly increasing"));
    REQUIRE_THROWS_AS(Histogram<2>(bad_edges), std::runtime_error);

    REQUIRE(hist.values()(0, 0) == 1.0);
    REQUIRE(hist.shape() == aare::Shape<2>{2, 2});
}
