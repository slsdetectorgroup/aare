// SPDX-License-Identifier: MPL-2.0
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "aare/NDArray.hpp"
#include "aare/hist/Histogram.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using aare::Histogram;
using aare::HistogramState;
using aare::NDArray;
using aare::NDView;
using aare::ssize_t;
using aare::UniformAxis;
using Catch::Matchers::ContainsSubstring;

namespace {

NDView<const double, 1> view_of(const std::vector<double> &values) {
    return NDView<const double, 1>(
        values.data(), aare::Shape<1>{static_cast<ssize_t>(values.size())});
}

} // namespace

TEST_CASE("UniformAxis with evenly spaced bins", "[histogram]") {
    UniformAxis axis(4, -1.0, 1.0);

    REQUIRE(axis.n_bins() == 4);
    REQUIRE(axis.min() == -1.0);
    REQUIRE(axis.max() == 1.0);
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

TEST_CASE("UniformAxis puts a value on an edge in the bin above",
          "[histogram]") {
    UniformAxis axis(4, -1.0, 1.0);

    REQUIRE(axis.index(-1.0) == 0);
    REQUIRE(axis.index(-0.75) == 0);
    REQUIRE(axis.index(-0.5) == 1);
    REQUIRE(axis.index(0.0) == 2);
    REQUIRE(axis.index(0.5) == 3);
    REQUIRE(axis.index(std::nextafter(1.0, 0.0)) == 3);
}

TEST_CASE("UniformAxis has no bin for values outside its range",
          "[histogram]") {
    const double inf = std::numeric_limits<double>::infinity();
    UniformAxis axis(2, 0.0, 10.0);

    REQUIRE(axis.index(std::nextafter(0.0, -1.0)) == -1);
    REQUIRE(axis.index(-5.0) == -1);
    REQUIRE(axis.index(10.0) == -1);
    REQUIRE(axis.index(11.0) == -1);
    REQUIRE(axis.index(inf) == -1);
    REQUIRE(axis.index(-inf) == -1);
    REQUIRE(axis.index(std::numeric_limits<double>::quiet_NaN()) == -1);
}

TEST_CASE("UniformAxis edges end exactly on max", "[histogram]") {
    // 0.1 + 33 * ((0.7 - 0.1) / 33) is not 0.7
    UniformAxis axis(33, 0.1, 0.7);
    const auto edges = axis.edges();

    REQUIRE(edges(0) == 0.1);
    REQUIRE(edges(33) == 0.7);
    for (ssize_t i = 0; i < 33; ++i) {
        REQUIRE(edges(i) < edges(i + 1));
        REQUIRE(edges(i) == axis.edge(i));
    }
}

TEST_CASE("UniformAxis edges stay finite for a very wide range",
          "[histogram]") {
    // 99 * 1e307 is too large for a double
    UniformAxis axis(100, 0.0, 1e307);
    const auto edges = axis.edges();
    const auto centers = axis.centers();

    REQUIRE(edges(100) == 1e307);
    for (ssize_t i = 0; i < 100; ++i) {
        REQUIRE(std::isfinite(edges(i)));
        REQUIRE(edges(i) < edges(i + 1));
        REQUIRE(axis.index(centers(i)) == i);
    }
}

TEST_CASE("UniformAxis bins follow the edges up to rounding", "[histogram]") {
    for (const auto &axis :
         {UniformAxis(33, 0.1, 0.7), UniformAxis(7, -1e-3, 1e12),
          UniformAxis(1000, -3.0, 5.0), UniformAxis(1, 0.0, 1.0)}) {
        const auto edges = axis.edges();
        const auto centers = axis.centers();
        for (ssize_t i = 0; i < axis.n_bins(); ++i) {
            REQUIRE(axis.index(centers(i)) == i);
            // On an edge the bin above or, by rounding, the one below
            const ssize_t on_edge = axis.index(edges(i));
            REQUIRE((on_edge == i || on_edge == i - 1));
        }
        REQUIRE(axis.index(axis.min()) == 0);
        REQUIRE(axis.index(std::nextafter(axis.max(), axis.min())) ==
                axis.n_bins() - 1);

        // The bin never decreases as the value increases
        std::mt19937 generator(7);
        std::uniform_real_distribution<double> value(axis.min(), axis.max());
        std::vector<double> x(2000);
        for (auto &v : x)
            v = value(generator);
        std::sort(x.begin(), x.end());
        ssize_t previous = 0;
        for (double v : x) {
            const ssize_t bin = axis.index(v);
            REQUIRE(bin >= previous);
            REQUIRE(bin < axis.n_bins());
            previous = bin;
        }
    }
}

TEST_CASE("UniformAxis compares bins, min and max", "[histogram]") {
    REQUIRE(UniformAxis(2, 0.0, 1.0) == UniformAxis(2, 0.0, 1.0));
    REQUIRE(UniformAxis(2, 0.0, 1.0) != UniformAxis(3, 0.0, 1.0));
    REQUIRE(UniformAxis(2, 0.0, 1.0) != UniformAxis(2, 0.5, 1.0));
    REQUIRE(UniformAxis(2, 0.0, 1.0) != UniformAxis(2, 0.0, 2.0));
}

TEST_CASE("UniformAxis rejects invalid bins", "[histogram]") {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    REQUIRE_THROWS_AS(UniformAxis(0, 0.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(UniformAxis(-1, 0.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(UniformAxis(4, 1.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(UniformAxis(4, 2.0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(UniformAxis(4, 0.0, inf), std::invalid_argument);
    REQUIRE_THROWS_AS(UniformAxis(4, nan, 1.0), std::invalid_argument);
    // max - min is not finite
    REQUIRE_THROWS_AS(UniformAxis(4, -1e308, 1e308), std::invalid_argument);
}

TEST_CASE("Histogram in one dimension counts entries", "[histogram]") {
    Histogram<1> hist(UniformAxis(4, 0.0, 4.0));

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
    Histogram<3> hist(UniformAxis(2, 0.0, 2.0), UniformAxis(3, 0.0, 3.0),
                      UniformAxis(4, 0.0, 1000.0));

    REQUIRE(hist.shape() == aare::Shape<3>{2, 3, 4});
    REQUIRE(hist.axis(0).n_bins() == 2);
    REQUIRE(hist.axis(1).n_bins() == 3);
    REQUIRE(hist.axis(2).n_bins() == 4);
    REQUIRE_THROWS_AS(hist.axis(3), std::out_of_range);
    REQUIRE_THROWS_AS(hist.axis(-1), std::out_of_range);

    hist.fill(1.5, 0.5, 900.0);
    hist.fill(1.5, 0.5, 900.0);
    hist.fill(0.5, 2.5, 300.0);

    double sum = 0;
    for (double count : hist.values())
        sum += count;
    REQUIRE(sum == 3.0);
    REQUIRE(hist.values()(1, 0, 3) == 2.0);
    REQUIRE(hist.values()(0, 2, 1) == 1.0);
}

TEST_CASE("Histogram counts an entry outside any axis once", "[histogram]") {
    Histogram<2> hist(UniformAxis(2, 0.0, 1.0), UniformAxis(2, 0.0, 1.0));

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
    const std::array<UniformAxis<double>, 3> axes{UniformAxis(5, 0.0, 1.0),
                                                  UniformAxis(4, -1.0, 1.0),
                                                  UniformAxis(3, 0.0, 2.0)};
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
    Histogram<2> hist(UniformAxis(2, 0.0, 1.0), UniformAxis(2, 0.0, 1.0));
    const std::vector<double> x{0.1, 0.2, 0.3};
    const std::vector<double> y{0.1, 0.2};

    REQUIRE_THROWS_AS(hist.fill({view_of(x), view_of(y)}),
                      std::invalid_argument);
    REQUIRE(hist.n_outside() == 0);
    for (double count : hist.values())
        REQUIRE(count == 0.0);
}

TEST_CASE("Histogram with integer bin counts", "[histogram]") {
    Histogram<1, uint32_t> hist(UniformAxis(2, 0.0, 2.0));
    hist.fill(0.5);
    hist.fill(0.5);
    hist.fill(1.5);

    REQUIRE(hist.values()(0) == 2u);
    REQUIRE(hist.values()(1) == 1u);
}

TEST_CASE("Histogram with integer bin counts stops at the largest count",
          "[histogram]") {
    Histogram<1, uint8_t> hist(UniformAxis(2, 0.0, 2.0));
    for (int i = 0; i < 300; ++i)
        hist.fill(0.5);
    hist.fill(1.5);
    REQUIRE(hist.values()(0) == 255u);
    REQUIRE(hist.values()(1) == 1u);

    Histogram<1, uint8_t> other(UniformAxis(2, 0.0, 2.0));
    for (int i = 0; i < 200; ++i)
        other.fill(1.5);
    other.fill(0.5);
    hist += other;
    REQUIRE(hist.values()(0) == 255u);
    REQUIRE(hist.values()(1) == 201u);
    hist += other;
    REQUIRE(hist.values()(1) == 255u);

    // Counts of a state that an integer cannot hold
    auto state = Histogram<1>(UniformAxis(4, 0.0, 4.0)).state();
    state.values(0) = 1000.0;
    state.values(1) = -3.0;
    state.values(2) = std::numeric_limits<double>::quiet_NaN();
    state.values(3) = 7.0;
    const Histogram<1, uint8_t> restored(state);
    REQUIRE(restored.values()(0) == 255u);
    REQUIRE(restored.values()(1) == 0u);
    REQUIRE(restored.values()(2) == 0u);
    REQUIRE(restored.values()(3) == 7u);
}

TEST_CASE("Histogram clear keeps the axes", "[histogram]") {
    Histogram<2> hist(UniformAxis(2, 0.0, 1.0), UniformAxis(3, 0.0, 1.0));
    hist.fill(0.1, 0.1);
    hist.fill(5.0, 0.1);

    hist.clear();

    REQUIRE(hist.shape() == aare::Shape<2>{2, 3});
    REQUIRE(hist.n_outside() == 0);
    for (double count : hist.values())
        REQUIRE(count == 0.0);
}

TEST_CASE("Histograms with the same axes can be added", "[histogram]") {
    Histogram<2> a(UniformAxis(2, 0.0, 2.0), UniformAxis(2, 0.0, 2.0));
    Histogram<2> b(UniformAxis(2, 0.0, 2.0), UniformAxis(2, 0.0, 2.0));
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
    Histogram<1> a(UniformAxis(2, 0.0, 2.0));
    Histogram<1> other_range(UniformAxis(2, 0.0, 3.0));
    Histogram<1> other_bins(UniformAxis(4, 0.0, 2.0));
    a.fill(0.5);
    other_range.fill(0.5);
    other_bins.fill(0.5);

    REQUIRE_THROWS_AS(a += other_range, std::invalid_argument);
    REQUIRE_THROWS_AS(a += other_bins, std::invalid_argument);
    REQUIRE(a.values()(0) == 1.0);
}

TEST_CASE("Histogram state restores a histogram that can be filled further",
          "[histogram]") {
    Histogram<2, uint16_t> hist(UniformAxis(2, 0.0, 2.0),
                                UniformAxis(3, 0.0, 90.0));
    hist.fill(0.5, 0.5);
    hist.fill(1.5, 70.0);
    hist.fill(1.5, 70.0);
    hist.fill(7.0, 0.5);

    const auto state = hist.state();
    REQUIRE(state.dtype == aare::Dtype(typeid(uint16_t)));
    REQUIRE(state.axes.size() == 2);
    REQUIRE(state.axes[1].min == 0.0);
    REQUIRE(state.axes[1].max == 90.0);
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

    restored.fill(1.5, 70.0);
    REQUIRE(restored.values()(1, 2) == 3.0);
}

TEST_CASE("Histogram set_state replaces the axes", "[histogram]") {
    Histogram<1> source(UniformAxis(3, 0.0, 3.0));
    source.fill(2.5);
    Histogram<1> hist(UniformAxis(10, -1.0, 1.0));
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
    Histogram<2> hist(UniformAxis(2, 0.0, 2.0), UniformAxis(2, 0.0, 2.0));
    hist.fill(0.5, 0.5);
    const auto valid = hist.state();

    auto missing_axis = valid;
    missing_axis.axes.pop_back();
    REQUIRE_THROWS_WITH(hist.set_state(missing_axis),
                        ContainsSubstring("1 axes, expected 2"));

    auto no_bins = valid;
    no_bins.values = NDArray<double, 2>({2, 0}, 0.0);
    REQUIRE_THROWS_WITH(hist.set_state(no_bins),
                        ContainsSubstring("axis 1") &&
                            ContainsSubstring("at least one bin"));

    auto bad_range = valid;
    bad_range.axes[0].max = bad_range.axes[0].min;
    REQUIRE_THROWS_WITH(hist.set_state(bad_range),
                        ContainsSubstring("axis 0") &&
                            ContainsSubstring("min < max"));
    REQUIRE_THROWS_AS(Histogram<2>(bad_range), std::runtime_error);

    REQUIRE(hist.values()(0, 0) == 1.0);
    REQUIRE(hist.shape() == aare::Shape<2>{2, 2});
}
