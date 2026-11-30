// SPDX-License-Identifier: MPL-2.0
#include "aare/hist/Histogram.hpp"

#include <benchmark/benchmark.h>

#include <array>
#include <random>
#include <vector>

using namespace aare;

namespace {

constexpr ssize_t n_entries = 1 << 16;
constexpr ssize_t n_bins = 100;

UniformAxis<double> make_axis() { return UniformAxis(n_bins, 0.0, 1.0); }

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

void BM_Histogram1DFillArrays(benchmark::State &state) {
    Histogram<1> hist(make_axis());
    const auto x = random_values(1);
    for (auto _ : state) {
        hist.fill({view_of(x)});
        benchmark::DoNotOptimize(hist.values().data());
    }
    state.SetItemsProcessed(state.iterations() * n_entries);
}
BENCHMARK(BM_Histogram1DFillArrays);

void BM_Histogram3DFillArrays(benchmark::State &state) {
    const auto axis = make_axis();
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
BENCHMARK(BM_Histogram3DFillArrays);

// One entry at a time, as when filling from clusters
void BM_Histogram3DFillOneByOne(benchmark::State &state) {
    const auto axis = make_axis();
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
BENCHMARK(BM_Histogram3DFillOneByOne);

} // namespace
