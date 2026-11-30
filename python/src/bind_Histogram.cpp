// SPDX-License-Identifier: MPL-2.0
#include "aare/hist/Histogram.hpp"
#include "bindings.hpp"
#include "np_helper.hpp"
#include "state_file.hpp"

#include <array>
#include <cstddef>
#include <fmt/format.h>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace ::aare;

namespace {

// Any sequence of numbers, converted to float64 if it is something else
// The axis of a Histogram, UniformAxis in Python
using Axis = UniformAxis<double>;

using HistogramInput =
    py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array histogram_axis_edges(const Axis &axis) {
    return return_image_data(new NDArray<double, 1>(axis.edges()));
}

py::array histogram_axis_centers(const Axis &axis) {
    return return_image_data(new NDArray<double, 1>(axis.centers()));
}

void define_histogram_axis_binding(py::module &m) {
    py::class_<Axis>(m, "UniformAxis",
                     R"(
        One axis of a Histogram: evenly spaced bins over ``[min, max)``.

        A value ``x`` is in bin ``floor((x - min) * n_bins / (max - min))``.
        A value below ``min``, at or above ``max``, or NaN is outside the
        axis. ``edges`` gives where the bins start and end; a value within
        rounding error of an edge can be counted in the bin on the other
        side of it.
        )")
        .def(py::init<ssize_t, double, double>(),
             R"(
             Create an axis.

             Args:
                 n_bins: Number of bins, at least one.
                 min: Lower edge of the first bin.
                 max: Upper edge of the last bin, which is outside the axis.

             Raises:
                 ValueError: If ``n_bins`` is less than one or ``min`` and
                     ``max`` are not finite with ``min < max``.
             )",
             py::arg("n_bins"), py::arg("min"), py::arg("max"))
        .def_property_readonly("n_bins", &Axis::n_bins, "Number of bins.")
        .def_property_readonly("min", &Axis::min,
                               "Lower edge of the first bin.")
        .def_property_readonly("max", &Axis::max, "Upper edge of the last bin.")
        .def_property_readonly("edges", &histogram_axis_edges,
                               "The ``n_bins + 1`` bin edges, as a copy.")
        .def_property_readonly("centers", &histogram_axis_centers,
                               "The ``n_bins`` bin centers.")
        .def("index", &Axis::index,
             R"(
             Bin of a value.

             Returns:
                 The index of the bin that holds ``x``, or -1 if ``x`` is
                 outside the axis or NaN.
             )",
             py::arg("x"))
        .def("__len__", &Axis::n_bins)
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def("__repr__", [](const Axis &self) {
            return fmt::format("UniformAxis(n_bins={}, min={}, max={})",
                               self.n_bins(), self.min(), self.max());
        });
}

// One axis for each index in I, from the arguments of a constructor
template <size_t... I>
std::array<Axis, sizeof...(I)> histogram_axes_from(const py::args &args,
                                                   std::index_sequence<I...>) {
    constexpr size_t ndim = sizeof...(I);
    if (args.size() != ndim) {
        throw py::type_error(fmt::format("Histogram{}D takes {} axes, got {}",
                                         ndim, ndim, args.size()));
    }
    for (const auto &arg : args) {
        if (!py::isinstance<Axis>(arg)) {
            throw py::type_error("Histogram axes must be UniformAxis objects");
        }
    }
    return {args[I].template cast<Axis>()...};
}

template <ssize_t Ndim>
void define_histogram_binding(py::module &m, const char *class_name) {
    using Hist = Histogram<Ndim, double>;

    const std::string doc = fmt::format(
        R"(
        Histogram with {} dimension(s), float64 values and float64 bin counts.

        Every dimension has a UniformAxis. An entry outside any of the axes
        is counted in ``n_outside`` and not stored. Use ``aare.Histogram`` to
        create a histogram with the class that fits the number of axes.
        )",
        Ndim);

    py::class_<Hist> cls(m, class_name, doc.c_str());
    cls.def(py::init([](const py::args &axes) {
                return std::make_unique<Hist>(histogram_axes_from(
                    axes,
                    std::make_index_sequence<static_cast<size_t>(Ndim)>{}));
            }),
            R"(
            Create an empty histogram.

            Args:
                *axes: One UniformAxis for each dimension, in the order of
                    the dimensions of ``values()``.
            )")
        .def(
            "fill",
            [](Hist &self, const py::args &args) {
                if (args.size() != static_cast<size_t>(Ndim)) {
                    throw py::type_error(
                        fmt::format("fill takes {} argument(s), one for each "
                                    "dimension, got {}",
                                    Ndim, args.size()));
                }
                // The arrays are kept alive here while the views are used
                std::vector<HistogramInput> arrays;
                std::array<NDView<const double, 1>, Ndim> columns;
                for (size_t d = 0; d < args.size(); ++d) {
                    auto array = HistogramInput::ensure(args[d]);
                    if (!array) {
                        throw py::type_error(fmt::format(
                            "fill argument {} cannot be converted to a "
                            "float64 array",
                            d));
                    }
                    if (array.ndim() > 1) {
                        throw py::value_error(fmt::format(
                            "fill argument {} has {} dimensions, expected a "
                            "number or a 1D array",
                            d, array.ndim()));
                    }
                    columns[d] = NDView<const double, 1>(
                        array.data(), Shape<1>{array.size()});
                    arrays.push_back(std::move(array));
                }
                py::gil_scoped_release release;
                self.fill(columns);
            },
            R"(
            Add entries.

            Args:
                *values: One number or 1D array for each dimension, all of
                    the same length. Entry ``i`` has the values
                    ``values[0][i], values[1][i], ...``. Anything that is not
                    a float64 array is converted to one.

            Raises:
                ValueError: If the arrays differ in length or have more than
                    one dimension. The histogram is then left unchanged.
            )")
        .def(
            "values",
            [](const Hist &self) {
                return return_image_data(
                    new NDArray<double, Ndim>(self.values()));
            },
            R"(
            Get the bin counts.

            Returns:
                A copy of the counts as a numpy array with one dimension for
                each axis.
            )")
        .def_property_readonly(
            "axes",
            [](const Hist &self) {
                py::tuple axes(Ndim);
                for (ssize_t d = 0; d < Ndim; ++d)
                    axes[static_cast<size_t>(d)] = py::cast(self.axis(d));
                return axes;
            },
            "The UniformAxis of each dimension, as a tuple.")
        .def_property_readonly(
            "shape",
            [](const Hist &self) {
                py::tuple shape(Ndim);
                for (ssize_t d = 0; d < Ndim; ++d)
                    shape[static_cast<size_t>(d)] = self.axis(d).n_bins();
                return shape;
            },
            "Number of bins along each dimension.")
        .def_property_readonly_static(
            "ndim", [](const py::object &) { return Ndim; },
            "Number of dimensions.")
        .def_property_readonly(
            "n_outside", &Hist::n_outside,
            "Number of entries that were outside the axes and are not stored.")
        .def("clear", &Hist::clear,
             "Set all bin counts and ``n_outside`` to zero. The axes stay.")
        .def(
            "__iadd__",
            [](Hist &self, const Hist &other) -> Hist & {
                return self += other;
            },
            R"(
            Add the entries of another histogram.

            Raises:
                ValueError: If the axes differ.
            )",
            py::arg("other"), py::return_value_policy::reference_internal)
        .def("__repr__", [class_name](const Hist &self) {
            std::string shape;
            for (ssize_t d = 0; d < Ndim; ++d) {
                shape += fmt::format("{}{}", d > 0 ? ", " : "",
                                     self.axis(d).n_bins());
            }
            return fmt::format("{}(shape=({}), n_outside={})", class_name,
                               shape, self.n_outside());
        });

    def_state_file<HistogramState<Ndim>>(
        cls,
        "Write the axes, the bin counts and n_outside to a state file, "
        "replacing an existing file.",
        "Replace the axes, the bin counts and n_outside of this histogram "
        "with those in a state file, which must hold a histogram with the "
        "same number of dimensions.");
    cls.def_static(
        "from_state_file",
        [](const std::filesystem::path &filename) {
            return std::make_unique<Hist>(
                load_state<HistogramState<Ndim>>(filename));
        },
        py::arg("filename"),
        "Create a histogram from a state file that holds a histogram with "
        "this number of dimensions.");
}

} // namespace

void define_histogram_bindings(py::module &m) {
    define_histogram_axis_binding(m);
    define_histogram_binding<1>(m, "Histogram1D");
    define_histogram_binding<2>(m, "Histogram2D");
    define_histogram_binding<3>(m, "Histogram3D");
}
