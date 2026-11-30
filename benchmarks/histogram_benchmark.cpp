// SPDX-License-Identifier: MPL-2.0
#include "aare/hist/Histogram.hpp"

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <random>
#include <vector>

using namespace aare;

namespace {

constexpr ssize_t n_entries = 1 << 16;
constexpr ssize_t n_bins = 100;

// Edges over [0, 1) that grow in width, so that the axis is not uniform
std::vector<double> growing_edges() {
    std::vector<double> edges(n_bins + 1);
    for (size_t i = 0; i < edges.size(); ++i) {
        const double t = static_cast<double>(i) / n_bins;
        edges[i] = t * t;
    }
    return edges;
}

HistogramAxis make_axis(bool uniform) {
    return uniform ? HistogramAxis(n_bins, 0.0, 1.0)
                   : HistogramAxis(growing_edges());
}

// Values in [-0.05, 1.05), so that about a tenth are outside an axis
std::vector<double> random_values(unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> value(-0.05, 1.05);
    std::vector<double> values(static_cast<size_t>(n_entries));
    for (auto &v : values)
        v = value(generator);
    return values;
}

NDView<const double, 1> view_of(const std::vector<double> &values) {
    return NDView<const double, 1>(
        values.data(), Shape<1>{static_cast<ssize_t>(values.size())});
}

// range(0): 1 for evenly spaced axes, 0 for edges of varying width
void BM_Histogram1DFillArrays(benchmark::State &state) {
    Histogram<1> hist(make_axis(state.range(0) == 1));
    const auto x = random_values(1);
    for (auto _ : state) {
        hist.fill({view_of(x)});
        benchmark::DoNotOptimize(hist.values().data());
    }
    state.SetItemsProcessed(state.iterations() * n_entries);
}
BENCHMARK(BM_Histogram1DFillArrays)->Arg(1)->Arg(0);

void BM_Histogram3DFillArrays(benchmark::State &state) {
    const auto axis = make_axis(state.range(0) == 1);
    Histogram<3> hist(axis, axis, axis);
    const auto x = random_values(1);
    const auto y = random_values(2);
    const auto z = random_values(3);
    for (auto _ : state) {
        hist.fill({view_of(x), view_of(y), view_of(z)});
        benchmark::DoNotOptimize(hist.values().data());
    }
    state.SetItemsProcessed(state.iterations() * n_entries);
}
BENCHMARK(BM_Histogram3DFillArrays)->Arg(1)->Arg(0);

// One entry at a time, as when filling from clusters
void BM_Histogram3DFillOneByOne(benchmark::State &state) {
    const auto axis = make_axis(state.range(0) == 1);
    Histogram<3> hist(axis, axis, axis);
    const auto x = random_values(1);
    const auto y = random_values(2);
    const auto z = random_values(3);
    for (auto _ : state) {
        for (size_t i = 0; i < x.size(); ++i)
            hist.fill(x[i], y[i], z[i]);
        benchmark::DoNotOptimize(hist.values().data());
    }
    state.SetItemsProcessed(state.iterations() * n_entries);
}
BENCHMARK(BM_Histogram3DFillOneByOne)->Arg(1)->Arg(0);

} // namespace
