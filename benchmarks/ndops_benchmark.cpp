// SPDX-License-Identifier: MPL-2.0
// Indexing and compound assignment that NDArray and NDView share through
// NDOps. Every case comes in three versions: NDArray, NDView and the same
// loop over raw pointers, which is what the other two should compile to.
//
// A store to an element may alias the pointer, shape and strides of the
// container: for uint8_t and int8_t since a character type aliases everything,
// for long and unsigned long (int64_t, uint64_t and size_t on Linux) since
// shape and strides are ssize_t. arr(i, j) then reloads them after every
// store and the loop is not vectorized, unless the container is a local
// variable that the compiler keeps in registers.
//
// - NDArray: handed to DoNotOptimize and has therefore escaped, like an array
//   a function got by reference. Slow for the types above.
// - NDViewArgument (IndexAdd only): views passed by value to a function. Slow
//   with clang on arm64, where the view is passed in memory.
// - NDView: a view created locally with arr.view(), which is how to write a
//   hot loop that indexes with (i, j).
#include "aare/NDArray.hpp"
#include "aare/NDView.hpp"
#include <benchmark/benchmark.h>

#include <cstdint>
#include <type_traits>

using aare::NDArray;
using aare::NDView;
using aare::ssize_t;

namespace {

// 512 x 512 doubles are 2 MB, so the arrays of a benchmark stay in the cache
// and the time reflects the generated code and not the memory bandwidth.
constexpr ssize_t rows = 512;
constexpr ssize_t cols = 512;
constexpr ssize_t frames = 4;

// Accumulator that does not overflow for the integer types
template <typename T>
using Sum = std::conditional_t<std::is_integral_v<T>, uint64_t, double>;

///////////////////////////////////////////////////////////////////////////////
// arr(i, j) in a nested loop, read and write
///////////////////////////////////////////////////////////////////////////////

template <typename T> void IndexAdd_NDArray(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    for (auto _ : st) {
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                a(i, j) += b(i, j);
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void IndexAdd_NDView(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    NDView<T, 2> av = a.view();
    NDView<T, 2> bv = b.view();
    for (auto _ : st) {
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                av(i, j) += bv(i, j);
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

template <typename T>
[[gnu::noinline]] void index_add(NDView<T, 2> dst, NDView<T, 2> src) {
    for (ssize_t i = 0; i < rows; ++i) {
        for (ssize_t j = 0; j < cols; ++j) {
            dst(i, j) += src(i, j);
        }
    }
}

template <typename T> void IndexAdd_NDViewArgument(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    for (auto _ : st) {
        index_add(a.view(), b.view());
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void IndexAdd_Pointer(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    for (auto _ : st) {
        T *dst = a.data();
        const T *src = b.data();
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                dst[i * cols + j] += src[i * cols + j];
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

///////////////////////////////////////////////////////////////////////////////
// arr(i, j) in a nested loop, read only
///////////////////////////////////////////////////////////////////////////////

template <typename T> void IndexSum_NDArray(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    benchmark::DoNotOptimize(a);
    for (auto _ : st) {
        Sum<T> sum = 0;
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                sum += a(i, j);
            }
        }
        benchmark::DoNotOptimize(sum);
    }
}

template <typename T> void IndexSum_NDView(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    benchmark::DoNotOptimize(a);
    NDView<T, 2> av = a.view();
    for (auto _ : st) {
        Sum<T> sum = 0;
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                sum += av(i, j);
            }
        }
        benchmark::DoNotOptimize(sum);
    }
}

template <typename T> void IndexSum_Pointer(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    benchmark::DoNotOptimize(a);
    for (auto _ : st) {
        const T *src = a.data();
        Sum<T> sum = 0;
        for (ssize_t i = 0; i < rows; ++i) {
            for (ssize_t j = 0; j < cols; ++j) {
                sum += src[i * cols + j];
            }
        }
        benchmark::DoNotOptimize(sum);
    }
}

///////////////////////////////////////////////////////////////////////////////
// arr(i, j, k) in a nested loop, a stack of frames
///////////////////////////////////////////////////////////////////////////////

template <typename T> void Index3DAdd_NDArray(benchmark::State &st) {
    NDArray<T, 3> a({frames, rows, cols}, 1);
    NDArray<T, 3> b({frames, rows, cols}, 2);
    for (auto _ : st) {
        for (ssize_t f = 0; f < frames; ++f) {
            for (ssize_t i = 0; i < rows; ++i) {
                for (ssize_t j = 0; j < cols; ++j) {
                    a(f, i, j) += b(f, i, j);
                }
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void Index3DAdd_NDView(benchmark::State &st) {
    NDArray<T, 3> a({frames, rows, cols}, 1);
    NDArray<T, 3> b({frames, rows, cols}, 2);
    NDView<T, 3> av = a.view();
    NDView<T, 3> bv = b.view();
    for (auto _ : st) {
        for (ssize_t f = 0; f < frames; ++f) {
            for (ssize_t i = 0; i < rows; ++i) {
                for (ssize_t j = 0; j < cols; ++j) {
                    av(f, i, j) += bv(f, i, j);
                }
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void Index3DAdd_Pointer(benchmark::State &st) {
    NDArray<T, 3> a({frames, rows, cols}, 1);
    NDArray<T, 3> b({frames, rows, cols}, 2);
    for (auto _ : st) {
        T *dst = a.data();
        const T *src = b.data();
        for (ssize_t f = 0; f < frames; ++f) {
            for (ssize_t i = 0; i < rows; ++i) {
                for (ssize_t j = 0; j < cols; ++j) {
                    const ssize_t k = (f * rows + i) * cols + j;
                    dst[k] += src[k];
                }
            }
        }
        benchmark::DoNotOptimize(a);
    }
}

///////////////////////////////////////////////////////////////////////////////
// a += b
///////////////////////////////////////////////////////////////////////////////

template <typename T> void InPlaceAdd_NDArray(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    for (auto _ : st) {
        a += b;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void InPlaceAdd_NDView(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    NDView<T, 2> av = a.view();
    NDView<T, 2> bv = b.view();
    for (auto _ : st) {
        av += bv;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void InPlaceAdd_Pointer(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    for (auto _ : st) {
        T *dst = a.data();
        const T *src = b.data();
        for (ssize_t i = 0, n = a.size(); i < n; ++i) {
            dst[i] += src[i];
        }
        benchmark::DoNotOptimize(a);
    }
}

///////////////////////////////////////////////////////////////////////////////
// a *= scalar
///////////////////////////////////////////////////////////////////////////////

template <typename T> void ScalarMultiply_NDArray(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    T factor = 1;
    benchmark::DoNotOptimize(factor); // not a compile time constant
    for (auto _ : st) {
        a *= factor;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void ScalarMultiply_NDView(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDView<T, 2> av = a.view();
    T factor = 1;
    benchmark::DoNotOptimize(factor);
    for (auto _ : st) {
        av *= factor;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void ScalarMultiply_Pointer(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    T factor = 1;
    benchmark::DoNotOptimize(factor);
    for (auto _ : st) {
        T *dst = a.data();
        const T value = factor;
        for (ssize_t i = 0, n = a.size(); i < n; ++i) {
            dst[i] *= value;
        }
        benchmark::DoNotOptimize(a);
    }
}

///////////////////////////////////////////////////////////////////////////////
// a += b * c, an expression on the right hand side (no temporary array)
///////////////////////////////////////////////////////////////////////////////

template <typename T> void InPlaceAddExpr_NDArray(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    NDArray<T, 2> c({rows, cols}, 3);
    for (auto _ : st) {
        a += b * c;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void InPlaceAddExpr_NDView(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    NDArray<T, 2> c({rows, cols}, 3);
    NDView<T, 2> av = a.view();
    NDView<T, 2> bv = b.view();
    NDView<T, 2> cv = c.view();
    for (auto _ : st) {
        av += bv * cv;
        benchmark::DoNotOptimize(a);
    }
}

template <typename T> void InPlaceAddExpr_Pointer(benchmark::State &st) {
    NDArray<T, 2> a({rows, cols}, 1);
    NDArray<T, 2> b({rows, cols}, 2);
    NDArray<T, 2> c({rows, cols}, 3);
    for (auto _ : st) {
        T *dst = a.data();
        const T *lhs = b.data();
        const T *rhs = c.data();
        for (ssize_t i = 0, n = a.size(); i < n; ++i) {
            dst[i] += lhs[i] * rhs[i];
        }
        benchmark::DoNotOptimize(a);
    }
}

#define AARE_NDOPS_BENCHMARK(name, type)                                       \
    BENCHMARK_TEMPLATE(name##_NDArray, type);                                  \
    BENCHMARK_TEMPLATE(name##_NDView, type);                                   \
    BENCHMARK_TEMPLATE(name##_Pointer, type)

AARE_NDOPS_BENCHMARK(IndexAdd, uint8_t);
BENCHMARK_TEMPLATE(IndexAdd_NDViewArgument, uint8_t);
AARE_NDOPS_BENCHMARK(IndexAdd, long);
BENCHMARK_TEMPLATE(IndexAdd_NDViewArgument, long);
AARE_NDOPS_BENCHMARK(IndexAdd, double);
BENCHMARK_TEMPLATE(IndexAdd_NDViewArgument, double);
AARE_NDOPS_BENCHMARK(IndexSum, uint8_t);
AARE_NDOPS_BENCHMARK(IndexSum, double);
AARE_NDOPS_BENCHMARK(Index3DAdd, uint16_t);
AARE_NDOPS_BENCHMARK(InPlaceAdd, uint8_t);
AARE_NDOPS_BENCHMARK(InPlaceAdd, double);
AARE_NDOPS_BENCHMARK(ScalarMultiply, uint8_t);
AARE_NDOPS_BENCHMARK(ScalarMultiply, double);
AARE_NDOPS_BENCHMARK(InPlaceAddExpr, uint8_t);
AARE_NDOPS_BENCHMARK(InPlaceAddExpr, double);

#undef AARE_NDOPS_BENCHMARK

} // namespace
