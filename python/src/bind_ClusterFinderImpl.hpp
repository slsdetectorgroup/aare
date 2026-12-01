// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "aare/ClusterFinderImpl.hpp"
#include "aare/ClusterVector.hpp"
#include "aare/FastPedestal.hpp"
#include "aare/NDView.hpp"
#include "aare/Pedestal.hpp"

#include "module_config.hpp"
#include "np_helper.hpp"

#include <cstdint>
#include <filesystem>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;

using namespace aare;

template <typename T, uint8_t ClusterSizeX, uint8_t ClusterSizeY,
          typename CoordType = uint16_t>
void define_ClusterFinderImpl(py::module &m, const std::string &typestr) {
    auto class_name = fmt::format("ClusterFinderImpl_{}", typestr);

    using ClusterType = Cluster<T, ClusterSizeX, ClusterSizeY, CoordType>;

    py::class_<ClusterFinderImpl<ClusterType, uint16_t, pd_type>> cls(
        m, class_name.c_str());

    cls.def(py::init<Shape<2>, pd_type, size_t, size_t>(),
            py::arg("image_size"), py::arg("n_sigma") = 5.0,
            py::arg("capacity") = 1'000'000,
            py::arg("min_pedestal_samples") = 1000)

        .def_property(
            "nSigma",
            &ClusterFinderImpl<ClusterType, uint16_t, pd_type>::get_nSigma,
            &ClusterFinderImpl<ClusterType, uint16_t, pd_type>::set_nSigma,
            R"(number of sigma above the pedestal to consider a photon during cluster finding.)")

        .def(
            "push_pedestal_frame",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
               py::array_t<uint16_t> frame) {
                auto view = make_view_2d(frame);
                self.push_pedestal_frame(view);
            },
            py::arg("frame").noconvert())
        .def("clear_pedestal",
             &ClusterFinderImpl<ClusterType, uint16_t, pd_type>::clear_pedestal)
        .def("update_threshold", &ClusterFinderImpl<ClusterType, uint16_t,
                                                    pd_type>::update_threshold)
        .def_property_readonly(
            "pedestal_ready",
            &ClusterFinderImpl<ClusterType, uint16_t, pd_type>::pedestal_ready,
            R"(True once enough pedestal frames have been pushed to find clusters.)")
        .def_property_readonly(
            "pedestal",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self) {
                auto pd = new NDArray<pd_type, 2>{};
                *pd = self.pedestal();
                return return_image_data(pd);
            })
        .def_property_readonly(
            "noise",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self) {
                auto arr = new NDArray<pd_type, 2>{};
                *arr = self.noise();
                return return_image_data(arr);
            })
        .def(
            "steal_clusters",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
               bool realloc_same_capacity) {
                ClusterVector<ClusterType> clusters =
                    self.steal_clusters(realloc_same_capacity);
                return clusters;
            },
            py::arg("realloc_same_capacity") = false)
        .def(
            "find_clusters",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
               py::array_t<uint16_t> frame, uint64_t frame_number) {
                auto view = make_view_2d(frame);
                self.find_clusters(view, frame_number);
                return;
            },
            py::arg("frame").noconvert(), py::arg("frame_number") = 0);

    def_state_file<aare::ClusterFinderImplState>(
        cls,
        "Write the complete state of the cluster finder to a state "
        "file, "
        "replacing an existing file. Clusters not yet taken with "
        "steal_clusters() are not stored.",
        "Replace the state of this cluster finder with the one in a "
        "state "
        "file. The cluster size and the image shape must match; the "
        "dtype "
        "of this finder is kept and clusters it still holds are "
        "dropped.");

    // The pedestal alone, from a FastPedestal of any bound dtype or from its
    // state file
    const char *set_pedestal_doc =
        "Replace the pedestal with a copy of a FastPedestal of any dtype "
        "with the same image shape. nSigma is kept and the threshold is "
        "recomputed once the pedestal is ready.";
    for_each_fast_pedestal_type([&](auto type) {
        using Pedestal = typename decltype(type)::type;
        cls.def(
            "set_pedestal",
            [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
               const Pedestal &pedestal) { self.set_pedestal(pedestal); },
            py::arg("pedestal"), set_pedestal_doc);
    });
    cls.def("get_pedestal",
            &ClusterFinderImpl<ClusterType, uint16_t, pd_type>::get_pedestal,
            "Return a copy of the pedestal as a FastPedestal.");
    cls.def(
        "save_pedestal",
        [](const ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
           const std::filesystem::path &filename) {
            aare::save_state(self.get_pedestal().state(), filename);
        },
        py::arg("filename"),
        "Write the pedestal to a state file of a FastPedestal.");
    cls.def(
        "load_pedestal",
        [](ClusterFinderImpl<ClusterType, uint16_t, pd_type> &self,
           const std::filesystem::path &filename) {
            self.set_pedestal(
                aare::load_state<aare::FastPedestalState>(filename));
        },
        py::arg("filename"),
        "Replace the pedestal with the one in a state file of a "
        "FastPedestal, see set_pedestal().");
    cls.def_static(
        "from_state_file",
        [](const std::filesystem::path &filename, size_t capacity) {
            return ClusterFinderImpl<ClusterType, uint16_t, pd_type>(
                aare::load_state<aare::ClusterFinderImplState>(filename),
                capacity);
        },
        py::arg("filename"), py::arg("capacity") = 1'000'000,
        "Create a cluster finder impl of this cluster size and dtype from a "
        "state file.");
}
