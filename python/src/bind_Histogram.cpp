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
#include <vector>

namespace py = pybind11;
using namespace ::aare;

namespace {

// Any sequence of numbers, converted to float64 if it is something else
using HistogramInput =
    py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array histogram_axis_edges(const HistogramAxis &axis) {
    return return_image_data(new NDArray<double, 1>(axis.edges()));
}

py::array histogram_axis_centers(const HistogramAxis &axis) {
    return return_image_data(new NDArray<double, 1>(axis.centers()));
}

void define_histogram_axis_binding(py::module &m) {
    py::class_<HistogramAxis>(m, "HistogramAxis",
                              R"(
        One axis of a Histogram: bin edges that increase strictly.

        Bin ``i`` holds ``edges[i] <= x < edges[i + 1]``. A value below the
        first edge, at or above the last edge, or NaN is outside the axis.
        )")
        .def(py::init<ssize_t, double, double>(),
             R"(
             Axis with evenly spaced bins.

             Args:
                 n_bins: Number of bins, at least one.
                 min: Lower edge of the first bin.
                 max: Upper edge of the last bin, which is outside the axis.

             Raises:
                 ValueError: If ``n_bins`` is less than one or ``min`` and
                     ``max`` are not finite with ``min < max``.
             )",
             py::arg("n_bins"), py::arg("min"), py::arg("max"))
        .def(py::init([](const HistogramInput &edges) {
                 return HistogramAxis(make_const_view_1d(edges));
             }),
             R"(
             Axis with the given bin edges.

             Args:
                 edges: 1D sequence of at least two finite edges that
                     increase strictly.

             Raises:
                 ValueError: If the edges are not valid.
             )",
             py::arg("edges"))
        .def_property_readonly("n_bins", &HistogramAxis::n_bins,
                               "Number of bins.")
        .def_property_readonly("min", &HistogramAxis::min,
                               "Lower edge of the first bin.")
        .def_property_readonly("max", &HistogramAxis::max,
                               "Upper edge of the last bin.")
        .def_property_readonly("is_uniform", &HistogramAxis::is_uniform,
                               "True if the edges are evenly spaced.")
        .def_property_readonly("edges", &histogram_axis_edges,
                               "The ``n_bins + 1`` bin edges, as a copy.")
        .def_property_readonly("centers", &histogram_axis_centers,
                               "The ``n_bins`` bin centers.")
        .def("index", &HistogramAxis::index,
             R"(
             Bin of a value.

             Returns:
                 The index of the bin that holds ``x``, or -1 if ``x`` is
                 outside the axis or NaN.
             )",
             py::arg("x"))
        .def("__len__", &HistogramAxis::n_bins)
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def("__repr__", [](const HistogramAxis &self) {
            return fmt::format("HistogramAxis(n_bins={}, min={}, max={}, {})",
                               self.n_bins(), self.min(), self.max(),
                               self.is_uniform() ? "evenly spaced"
                                                 : "variable width");
        });
}

template <ssize_t Ndim>
std::array<HistogramAxis, Ndim> histogram_axes_from(const py::args &args) {
    if (args.size() != static_cast<size_t>(Ndim)) {
        throw py::type_error(fmt::format("Histogram{}D takes {} axes, got {}",
                                         Ndim, Ndim, args.size()));
    }
    std::vector<HistogramAxis> axes;
    for (const auto &arg : args) {
        if (!py::isinstance<HistogramAxis>(arg)) {
            throw py::type_error(
                "Histogram axes must be HistogramAxis objects");
        }
        axes.push_back(arg.cast<HistogramAxis>());
    }
    std::array<HistogramAxis, Ndim> result = [&axes]() {
        if constexpr (Ndim == 1)
            return std::array<HistogramAxis, Ndim>{axes[0]};
        else if constexpr (Ndim == 2)
            return std::array<HistogramAxis, Ndim>{axes[0], axes[1]};
        else
            return std::array<HistogramAxis, Ndim>{axes[0], axes[1], axes[2]};
    }();
    return result;
}

template <ssize_t Ndim>
void define_histogram_binding(py::module &m, const char *class_name) {
    static_assert(Ndim >= 1 && Ndim <= 3,
                  "histogram_axes_from builds one to three axes");
    using Hist = Histogram<Ndim, double>;

    const std::string doc = fmt::format(
        R"(
        Histogram with {} dimension(s), float64 values and float64 bin counts.

        Every dimension has a HistogramAxis. An entry outside any of the axes
        is counted in ``n_outside`` and not stored. Use ``aare.Histogram`` to
        create a histogram with the class that fits the number of axes.
        )",
        Ndim);

    py::class_<Hist> cls(m, class_name, doc.c_str());
    cls.def(py::init([](const py::args &axes) {
                return std::make_unique<Hist>(histogram_axes_from<Ndim>(axes));
            }),
            R"(
            Create an empty histogram.

            Args:
                *axes: One HistogramAxis for each dimension, in the order of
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
        .def(
            "axis",
            [](const Hist &self, ssize_t dimension) {
                return self.axis(dimension);
            },
            "The HistogramAxis of one dimension.", py::arg("dimension"))
        .def(
            "edges",
            [](const Hist &self, ssize_t dimension) {
                return histogram_axis_edges(self.axis(dimension));
            },
            "The bin edges of one dimension.", py::arg("dimension"))
        .def(
            "centers",
            [](const Hist &self, ssize_t dimension) {
                return histogram_axis_centers(self.axis(dimension));
            },
            "The bin centers of one dimension.", py::arg("dimension"))
        .def_property_readonly(
            "axes",
            [](const Hist &self) {
                py::tuple axes(Ndim);
                for (ssize_t d = 0; d < Ndim; ++d)
                    axes[static_cast<size_t>(d)] = py::cast(self.axis(d));
                return axes;
            },
            "The axes of all dimensions as a tuple.")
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
