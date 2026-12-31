/* Copyright 2021-2023 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"
#include "Base/ArrayInterface.H"
#include "dlpack/DLPackHelpers.H"

#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>


namespace pyAMReX
{
    using namespace amrex;

    /** CPU: __array_interface__ v3
     *
     * https://numpy.org/doc/stable/reference/arrays.interface.html
     */
    template<typename T>
    py::dict
    array_interface (Array4<T> const & a4)
    {
        auto d = py::dict();
        // F->C index conversion here
        // p[(i-begin[0])+(j-begin[1])*jstride+(k-begin[2])*kstride+n*nstride];
        // Here [jkn]stride is obtained with get_stride<[123]>(). (0 is the unit stride i-direction.)
        // Zero-size dimensions are kept, so that an empty Array4 shows no elements
        auto shape = py::make_tuple(
            py::ssize_t(a4.end[3] <= a4.begin[3] ? 0 : a4.end[3]-a4.begin[3]),
            py::ssize_t(a4.end[2] <= a4.begin[2] ? 0 : a4.end[2]-a4.begin[2]),
            py::ssize_t(a4.end[1] <= a4.begin[1] ? 0 : a4.end[1]-a4.begin[1]),
            py::ssize_t(a4.end[0] <= a4.begin[0] ? 0 : a4.end[0]-a4.begin[0]) // fastest varying index
        );
        // buffer protocol strides are in bytes, AMReX strides are elements
        auto const strides = py::make_tuple(
            py::ssize_t(sizeof(T) * a4.template get_stride<3>()),
            py::ssize_t(sizeof(T) * a4.template get_stride<2>()),
            py::ssize_t(sizeof(T) * a4.template get_stride<1>()),
            py::ssize_t(sizeof(T))  // fastest varying index
        );
        // NumPy enforces this. Some libraries, e.g., PyTorch, do not support read-only
        // arrays: they warn and cast to read-write.
        bool const read_only = !is_not_const<T>();
        d["data"] = py::make_tuple(std::intptr_t(a4.dataPtr()), read_only);
        // note: if we want to keep the same global indexing with non-zero
        //       box small_end as in AMReX, then we can explore playing with
        //       this offset as well
        //d["offset"] = 0;         // default
        //d["mask"] = py::none();  // default

        d["shape"] = shape;
        // we could also set this after checking the strides are C-style contiguous:
        //if (is_contiguous<T>(shape, strides))
        //    d["strides"] = py::none();  // C-style contiguous
        //else
        d["strides"] = strides;

        // type description
        // for more complicated types, e.g., tuples/structs
        //d["descr"] = ...;
        // we currently only need this
        using T_no_cv = std::remove_cv_t<T>;
        d["typestr"] = pyAMReX::array_typestr<T_no_cv>();

        d["version"] = 3;
        return d;
    }

    /** DLPack tensor description of an Array4
     *
     * https://dmlc.github.io/dlpack/latest/
     */
    template<typename T>
    dlpack::DLPackInfo
    dlpack_info (Array4<T> const & a4)
    {
        using T_no_cv = std::remove_cv_t<T>;

        dlpack::DLPackInfo info;
        info.data = const_cast<void*>(static_cast<void const*>(a4.dataPtr()));
        info.device = dlpack::detect_device_from_pointer(a4.dataPtr(),
                                                         &info.host_accessible);
        info.dtype = dlpack::get_dlpack_dtype<T_no_cv>();
        // F->C index conversion here, as in array_interface above
        info.shape = {
            std::int64_t(a4.end[3] <= a4.begin[3] ? 0 : a4.end[3]-a4.begin[3]),
            std::int64_t(a4.end[2] <= a4.begin[2] ? 0 : a4.end[2]-a4.begin[2]),
            std::int64_t(a4.end[1] <= a4.begin[1] ? 0 : a4.end[1]-a4.begin[1]),
            std::int64_t(a4.end[0] <= a4.begin[0] ? 0 : a4.end[0]-a4.begin[0]) // fastest varying index
        };
        // DLPack strides are in elements, as are AMReX strides
        info.strides = {
            std::int64_t(a4.template get_stride<3>()),
            std::int64_t(a4.template get_stride<2>()),
            std::int64_t(a4.template get_stride<1>()),
            std::int64_t(1)  // fastest varying index
        };
        info.read_only = !is_not_const<T>();
        info.itemsize = sizeof(T_no_cv);
        return info;
    }

    /** Access an element of an Array4 with indices from Python
     *
     * AMReX itself only checks indices with AMReX_BOUND_CHECK, and then aborts.
     * Negative indices are regular ones, e.g., of guard cells, and do not count
     * from the end.
     */
    template<typename T>
    T &
    checked_element (Array4<T> const & a4, int i, int j, int k, int n = 0)
    {
        std::array<int, 4> const index = {i, j, k, n};
        for (int d = 0; d < 4; ++d) {
            if (index[d] < a4.begin[d] || index[d] >= a4.end[d]) {
                std::stringstream s;
                s << "Array4 index (" << i << ", " << j << ", " << k << ", " << n
                  << ") is out of bounds: index " << d << " must be >= " << a4.begin[d]
                  << " and < " << a4.end[d] << ".";
                throw py::index_error(s.str());
            }
        }
        if (a4.dataPtr() == nullptr)
            throw py::value_error("This Array4 has no memory, e.g., because its fab is not allocated.");

        return a4(i, j, k, n);
    }

    /** Create an Array4 that views a range of the components of another one
     *
     * AMReX itself does not check the range.
     *
     * @param a4 view to take the components from
     * @param start_comp first component
     * @param num_comp number of components, by default all from start_comp on
     */
    template<typename T>
    Array4<T>
    component_range (Array4<T> const & a4, int start_comp, std::optional<int> num_comp = std::nullopt)
    {
        int const available = a4.nComp();
        if (start_comp < 0 || start_comp > available)
            throw py::value_error("Cannot view components from " + std::to_string(start_comp) +
                " on, because this Array4 has " + std::to_string(available) + " component(s).");

        int const num = num_comp.value_or(available - start_comp);
        if (num < 0 || num > available - start_comp)
            throw py::value_error("Cannot view " + std::to_string(num) + " component(s) from " +
                std::to_string(start_comp) + " on, because this Array4 has " +
                std::to_string(available) + " component(s).");

        // do not offset a null pointer, so that the result still shows that it has no memory
        return Array4<T>(a4, a4.dataPtr() == nullptr ? 0 : start_comp, num);
    }

    /** Create a function that copies elements from the memory of a pointer to the host
     *
     * Only device and managed memory need a device-to-host copy. The host copies its own
     * memory, e.g., of a NumPy array, and pinned memory directly.
     *
     * The copy can be asynchronous: call Gpu::streamSynchronize() after the last one.
     *
     * @param p a pointer into the source memory
     */
    template<typename T>
    auto
    make_copy_to_host (T const * p)
    {
        auto const device_type = dlpack::detect_device_from_pointer(p).device_type;
        bool const is_host = device_type == kDLCPU ||
                             device_type == kDLCUDAHost ||
                             device_type == kDLROCMHost;

        // the device might still write to pinned memory
        if (is_host) { Gpu::streamSynchronize(); }

        return [is_host] (T const * first, T const * last, T * dst) {
            if (is_host) {
                std::copy(first, last, dst);
            } else {
                Gpu::copyAsync(Gpu::deviceToHost, first, last, dst);
            }
        };
    }

    template< typename T >
    void make_Array4(py::module &m, std::string typestr)
    {
        using namespace amrex;

        using T_no_cv = std::remove_cv_t<T>;

        // dispatch simpler via: py::format_descriptor<T>::format() naming
        // but note the _const suffix that might be needed
        auto const array_name = std::string("Array4_").append(typestr);
        py::class_< Array4<T> > py_array4(m, array_name.c_str());
        py_array4
            .def("__repr__",
                 [typestr](Array4<T> const & a4) {
                     std::stringstream s;
                     s << a4.size();
                     return "<amrex.Array4 of type '" + typestr +
                            "' and size '" + s.str() + "'>";
                 }
            )
    #if defined(AMREX_DEBUG) || defined(AMREX_BOUND_CHECK)
            .def("index_assert", [](Array4<T> const& a4, int i, int j, int k, int n) noexcept {
                return a4.index_assert(IntVectND<4>{i,j,k,n});
            }, py::arg("i"), py::arg("j"), py::arg("k"), py::arg("n"))
    #endif

            .def_property_readonly("size", &Array4<T>::size)
            .def_property_readonly("nComp", &Array4<T>::nComp)
            .def_property_readonly("num_comp", &Array4<T>::nComp)

            .def(py::init< >())
            .def(py::init< Array4<T> const & >(), py::keep_alive<1, 2>())
            .def(py::init([](Array4<T> const & a4, int start_comp) {
                return pyAMReX::component_range(a4, start_comp);
            }), py::keep_alive<1, 2>())
            .def(py::init([](Array4<T> const & a4, int start_comp, int num_comp) {
                return pyAMReX::component_range(a4, start_comp, num_comp);
            }), py::keep_alive<1, 2>())
            //.def(py::init< T*, Dim3 const &, Dim3 const &, int >())

            /* init from a numpy or other buffer protocol array: non-owning view
             *
             * NumPy normalizes a source to an aligned array of type T. If that array
             * owns its data and nothing else references it, then it is a temporary
             * that writes would not reach, e.g., a converted copy, so we reject it.
             * This check is best effort: it relies on CPython reference counts and
             * misses a temporary that an __array__ method wraps in a view or subclass.
             *
             * Either object can be the only owner of the memory: an __array__ method
             * can return a view without a reference to the source, and an
             * __array_interface__ property can create a buffer on each access. So the
             * Array4 keeps both alive, which is what makes the view memory-safe, whatever
             * the reference count says. This needs the new Python object, which
             * py::init does not expose.
             *
             * Keep this overload last: it matches any argument, so later ones never run.
             */
            .def("__init__", [array_name](py::detail::value_and_holder & v_h, pyAMReX::array_like<T> const & src) {
                // on failure, this raises the error from the source
                pyAMReX::aligned_array_t<T> arr(src);
                if (arr.owndata() && arr.ref_count() == 1)
                    throw py::type_error("Array4 is a non-owning view, but this source cannot be "
                        "viewed as '" + pyAMReX::array_typestr<T_no_cv>() + "' without a temporary. "
                        "Copy it first, e.g., with numpy.array(source, dtype=..., order='C').");

                // a const Array4 can view any source
                if constexpr (is_not_const<T>())
                {
                    if (!arr.writeable())
                        throw py::value_error(array_name + " is a writeable view, but this source is "
                            "read-only. Use " + array_name + "_const or copy the source first, e.g., "
                            "with numpy.array(source, order='C').");
                }

                py::buffer_info buf = arr.request();

                if (buf.ndim != 3)
                    throw py::value_error(array_name + " can only view 3D arrays at the moment, but "
                        "this source is " + std::to_string(buf.ndim) + "D.");
                // TODO:
                //   In 2D, Array4 still needs to be accessed with (i,j,k) or (i,j,k,n), with k = 0.
                //   Likewise in 1D.
                //   We could also add support for 4D numpy arrays, treating the slowest
                //   varying index as component "n".

                // AMReX indices are int
                constexpr auto max_extent = static_cast<py::ssize_t>(std::numeric_limits<int>::max());
                if (std::any_of(buf.shape.begin(), buf.shape.end(),
                                [](py::ssize_t extent) { return extent > max_extent; }))
                    throw py::value_error(array_name + " cannot view this source, because an axis has "
                        "more than " + std::to_string(max_extent) + " elements.");

                // the i index has unit stride, and all strides are whole elements;
                // the stride of an axis with a single element or in an empty array is
                // never used
                auto const item_size = static_cast<py::ssize_t>(sizeof(T));
                auto const uses_stride = [&buf](std::size_t axis) {
                    return buf.size > 0 && buf.shape.at(axis) > 1;
                };
                if ((uses_stride(2) && buf.strides.at(2) != item_size) ||
                    (uses_stride(1) && buf.strides.at(1) % item_size != 0) ||
                    (uses_stride(0) && buf.strides.at(0) % item_size != 0))
                    throw py::value_error("Array4 is a non-owning view, but it cannot represent "
                        "the strides of this source: the last axis needs a stride of one element "
                        "and the others whole elements. Copy it first, e.g., with "
                        "numpy.array(source, order='C').");

                // strides in elements; unused strides are set as if the axis was contiguous
                Long const jstride = uses_stride(1) ?
                    static_cast<Long>(buf.strides.at(1) / item_size) :
                    static_cast<Long>(buf.shape.at(2));
                Long const kstride = uses_stride(0) ?
                    static_cast<Long>(buf.strides.at(0) / item_size) :
                    jstride * static_cast<Long>(buf.shape.at(1));

                auto a4 = std::make_unique< Array4<T> >();

                // In GPU builds, unless AMReX_ARRAY4_64BIT_INDEX is ON, AMReX stores the j and
                // k strides as int and also adds up the offset of an element in 32 bit. As for
                // the box of a BaseFab, less than 2^31 elements can be in reach.
                using stride_t = std::remove_cvref_t<decltype(a4.get()->stride.a[0])>;
                if constexpr (std::is_same_v<stride_t, int>)
                {
                    // offset of the last element along an axis; limiting the stride avoids an
                    // overflow here and is still too far
                    constexpr Long int_max = std::numeric_limits<int>::max();
                    auto const last_offset = [&](std::size_t axis, Long stride) {
                        return uses_stride(axis) ?
                            std::clamp(stride, -int_max, int_max) * static_cast<Long>(buf.shape.at(axis) - 1) :
                            Long(0);
                    };
                    Long lowest = 0, highest = 0;
                    for (Long const offset : {last_offset(2, 1), last_offset(1, jstride), last_offset(0, kstride)}) {
                        lowest += std::min(offset, Long(0));
                        highest += std::max(offset, Long(0));
                    }
                    if (lowest <= -int_max || highest >= int_max)
                        throw py::value_error(array_name + " cannot view this source, because its "
                            "elements are too far apart for the 32-bit indices of this GPU build. "
                            "View a smaller part, copy a source with gaps first, e.g., with "
                            "numpy.array(source, order='C'), or build AMReX with "
                            "AMReX_ARRAY4_64BIT_INDEX=ON.");
                }

                a4.get()->p = static_cast<T*>(buf.ptr);
                a4.get()->begin = IntVectND<4>{0, 0, 0, 0};
                // C->F index conversion here
                // p[(i-begin[0])+(j-begin[1])*jstride+(k-begin[2])*kstride+n*nstride];
                a4.get()->end[0] = (int)buf.shape.at(2); // fastest varying index
                a4.get()->end[1] = (int)buf.shape.at(1);
                a4.get()->end[2] = (int)buf.shape.at(0);
                a4.get()->end[3] = 1;
                // buffer protocol strides are in bytes, AMReX strides are
                // elements.  In AMReX, 0 is the unit stride direction,
                // which we do not need to set. For py::buffer_info, 2 is
                // the unit stride direction. If AMReX has a set function,
                // we would do
                //  a4.set_stride<0>(buf.strides.at(2)); // not needed
                //  a4.set_stride<1>(buf.strides.at(1));
                //  a4.set_stride<2>(buf.strides.at(0));
                // Unfortunately, amrex::Array4 does not have a public function for setting
                // strides. The j and k strides are stored at stride.a[0] and stride.a[1].
                a4.get()->stride.a[0] = static_cast<stride_t>(jstride);
                a4.get()->stride.a[1] = static_cast<stride_t>(kstride);
                // 3D == no component: stride here should not matter
                Long const nstride = kstride * static_cast<Long>(buf.shape.at(0));
                // Since AMReX-Codes/amrex#6225, the component stride of an Array4 is stored
                // separately in stride.n (and stride.a has only two elements); before that,
                // it was stored at stride.a[2].
                if constexpr (requires { a4.get()->stride.n; }) {
                    a4.get()->stride.n = nstride;
                } else {
                    a4.get()->stride.a[2] = nstride;
                }

                v_h.value_ptr() = a4.release();
                auto const self = py::handle(reinterpret_cast<PyObject *>(v_h.inst));
                py::detail::keep_alive_impl(self, arr);
                py::detail::keep_alive_impl(self, src);
            }, py::detail::is_new_style_constructor(),
            "Non-owning view of a 3D array of this type, e.g., a NumPy array.\n\n"
            "Raises if the view would need a converted copy or if an Array4 cannot represent the "
            "dimensions, extents or strides of the source. Read-only sources need a const Array4.")

            /* init from __cuda_array_interface__: non-owning view
             * TODO
             */


            // CPU: __array_interface__ v3
            // https://numpy.org/doc/stable/reference/arrays.interface.html
            .def_property_readonly("__array_interface__", [](Array4<T> const & a4) {
                return pyAMReX::numpy_array_interface(pyAMReX::array_interface(a4));
            })

            // CPU: __array_function__ interface (TODO)
            //
            // NEP 18 — A dispatch mechanism for NumPy's high level array functions.
            //   https://numpy.org/neps/nep-0018-array-function-protocol.html
            // This enables code using NumPy to be directly operated on Array4 arrays.
            // __array_function__ feature requires NumPy 1.16 or later.


            // Nvidia GPUs: __cuda_array_interface__ v3
            // https://numba.readthedocs.io/en/latest/cuda/cuda_array_interface.html
            .def_property_readonly("__cuda_array_interface__", [](Array4<T> const & a4) {
                auto d = pyAMReX::array_interface(a4);

                // This cannot mark a const Array4 as read-only: PyTorch rejects such arrays.
                d["data"] = py::make_tuple(std::intptr_t(a4.dataPtr()), false);

                // data:
                // Because the user of the interface may or may not be in the same context, the most common case is to use cuPointerGetAttribute with CU_POINTER_ATTRIBUTE_DEVICE_POINTER in the CUDA driver API (or the equivalent CUDA Runtime API) to retrieve a device pointer that is usable in the currently active context.
                // TODO For zero-size arrays, use 0 here.

                // None or integer
                // An optional stream upon which synchronization must take place at the point of consumption, either by synchronizing on the stream or enqueuing operations on the data on the given stream. Integer values in this entry are as follows:
                //   0: This is disallowed as it would be ambiguous between None and the default stream, and also between the legacy and per-thread default streams. Any use case where 0 might be given should either use None, 1, or 2 instead for clarity.
                //   1: The legacy default stream.
                //   2: The per-thread default stream.
                //   Any other integer: a cudaStream_t represented as a Python integer.
                //   When None, no synchronization is required.
                d["stream"] = py::none();

                d["version"] = 3;
                return d;
            })


            .def("to_host", [](Array4<T> const & a4) {
                // py::tuple to std::vector
                auto const a4i = pyAMReX::array_interface(a4);
                auto const shape = py::cast<std::vector<py::ssize_t>>(a4i["shape"]);

                // allocate host memory copy: always C-contiguous, even if a4 has other strides
                auto h_data = py::array_t<T_no_cv>(shape);
                if (h_data.size() == 0) { return h_data; }
                if (a4.dataPtr() == nullptr)
                    throw py::value_error("This Array4 has no memory to copy, e.g., because its fab is "
                        "not allocated.");

                // AMReX index order (i,j,k,n), strides in elements
                std::array<Long, 4> const strides = {
                    1,
                    a4.template get_stride<1>(),
                    a4.template get_stride<2>(),
                    a4.template get_stride<3>()
                };

                // Copy as many elements at once as are contiguous, which is all of them
                // for AMReX-owned memory and at least a row in i, and loop over the others.
                std::array<Long, 4> loop = {shape[3], shape[2], shape[1], shape[0]};
                Long chunk = 1;
                for (int d = 0; d < 4 && (loop[d] == 1 || strides[d] == chunk); ++d) {
                    chunk *= loop[d];
                    loop[d] = 1;
                }

                auto const copy_to_host = pyAMReX::make_copy_to_host<T_no_cv>(a4.dataPtr());
                T_no_cv * dst = h_data.mutable_data();
                for (Long n = 0; n < loop[3]; ++n) {
                    for (Long k = 0; k < loop[2]; ++k) {
                        for (Long j = 0; j < loop[1]; ++j) {
                            T const * src = a4.dataPtr() + j*strides[1] + k*strides[2] + n*strides[3];
                            copy_to_host(src, src + chunk, dst);
                            dst += chunk;
                        }
                    }
                }
                // host data is unpinned
                Gpu::streamSynchronize();

                return h_data;
            }, py::return_value_policy::move,
            "Copy to a new, C-contiguous NumPy array in host memory, indexed as n,z,y,x.\n\n"
            "Raises if the Array4 has no memory, e.g., because its fab is not allocated.")

            //.def("__contains__", &Array4<T>::contains)  // syntax: "other in b"
            .def("contains", [](Array4<T> const& a4, int i, int j, int k) noexcept {
                return a4.contains(i,j,k);
            }, py::arg("i"), py::arg("j"), py::arg("k"))
            .def("contains", [](Array4<T> const& a4, IntVect const& iv) noexcept {
                return a4.contains(iv);
            }, py::arg("iv"))
            .def("contains", [](Array4<T> const& a4, Dim3 const& cell) noexcept {
                return a4.contains(cell);
            }, py::arg("cell"))

            // getter
            .def("__getitem__", [](Array4<T> & a4, IntVect const & v){
                Dim3 const key = v.dim3();
                return pyAMReX::checked_element(a4, key.x, key.y, key.z);
            })
            .def("__getitem__", [](Array4<T> & a4, std::array<int, 4> const key){
                return pyAMReX::checked_element(a4, key[0], key[1], key[2], key[3]);
            })
            .def("__getitem__", [](Array4<T> & a4, std::array<int, 3> const key){
                return pyAMReX::checked_element(a4, key[0], key[1], key[2]);
            })
        ;

        // DLPack v1.1 protocol (CPU, NVIDIA GPU, AMD GPU, Intel GPU, etc.)
        // https://dmlc.github.io/dlpack/latest/
        // https://docs.cupy.dev/en/stable/user_guide/interoperability.html#dlpack-data-exchange-protocol
        if constexpr (dlpack::has_dlpack_dtype_v<T_no_cv>)
        {
            dlpack::add_dlpack(py_array4, &dlpack_info<T>);
        }

        // setter
        if constexpr (is_not_const<T>())
        {
            py_array4
                .def("__setitem__", [](Array4<T> & a4, IntVect const & v, T const value){
                    Dim3 const key = v.dim3();
                    pyAMReX::checked_element(a4, key.x, key.y, key.z) = value;
                })
                .def("__setitem__", [](Array4<T> & a4, std::array<int, 4> const key, T const value){
                    pyAMReX::checked_element(a4, key[0], key[1], key[2], key[3]) = value;
                })
                .def("__setitem__", [](Array4<T> & a4, std::array<int, 3> const key, T const value){
                    pyAMReX::checked_element(a4, key[0], key[1], key[2]) = value;
                })
            ;
        }

        // free standing C++ functions:
        m.def("lbound", &lbound< T >);
        m.def("ubound", &ubound< T >);
        m.def("length", &length< T >);
        //m.def("makePolymorphic", &makePolymorphic< T >);
    }
}
