/* Copyright 2021-2023 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"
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
    nb::dict
    array_interface (Array4<T> const & a4)
    {
        auto d = nb::dict();
        // F->C index conversion here
        // p[(i-begin[0])+(j-begin[1])*jstride+(k-begin[2])*kstride+n*nstride];
        // Here [jkn]stride is obtained with get_stride<[123]>(). (0 is the unit stride i-direction.)
        // Zero-size dimensions are kept, so that an empty Array4 shows no elements
        auto shape = nb::make_tuple(
            nb::ssize_t(a4.end[3] <= a4.begin[3] ? 0 : a4.end[3]-a4.begin[3]),
            nb::ssize_t(a4.end[2] <= a4.begin[2] ? 0 : a4.end[2]-a4.begin[2]),
            nb::ssize_t(a4.end[1] <= a4.begin[1] ? 0 : a4.end[1]-a4.begin[1]),
            nb::ssize_t(a4.end[0] <= a4.begin[0] ? 0 : a4.end[0]-a4.begin[0]) // fastest varying index
        );
        // buffer protocol strides are in bytes, AMReX strides are elements
        auto const strides = nb::make_tuple(
            nb::ssize_t(sizeof(T) * a4.template get_stride<3>()),
            nb::ssize_t(sizeof(T) * a4.template get_stride<2>()),
            nb::ssize_t(sizeof(T) * a4.template get_stride<1>()),
            nb::ssize_t(sizeof(T))  // fastest varying index
        );
        bool const read_only = false;  // note: we could decide on is_not_const,
                                       // but many libs, e.g. PyTorch, do not
                                       // support read-only and will raise
                                       // warnings, casting to read-write
        d["data"] = nb::make_tuple(std::intptr_t(a4.dataPtr()), read_only);
        // note: if we want to keep the same global indexing with non-zero
        //       box small_end as in AMReX, then we can explore playing with
        //       this offset as well
        //d["offset"] = 0;         // default
        //d["mask"] = nb::none();  // default

        d["shape"] = shape;
        // we could also set this after checking the strides are C-style contiguous:
        //if (is_contiguous<T>(shape, strides))
        //    d["strides"] = nb::none();  // C-style contiguous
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

    template< typename T >
    void make_Array4(nb::module_ &m, std::string typestr)
    {
        using namespace amrex;

        using T_no_cv = std::remove_cv_t<T>;

        // dispatch simpler via: pyAMReX::array_typestr<T>() naming
        // but note the _const suffix that might be needed
        auto const array_name = std::string("Array4_").append(typestr);
        nb::class_< Array4<T> > py_array4(m, array_name.c_str());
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
            }, nb::arg("i"), nb::arg("j"), nb::arg("k"), nb::arg("n"))
    #endif

            .def_prop_ro("size", &Array4<T>::size)
            .def_prop_ro("nComp", &Array4<T>::nComp)
            .def_prop_ro("num_comp", &Array4<T>::nComp)

            .def(nb::init< >())
            .def(nb::init< Array4<T> const & >(), nb::keep_alive<1, 2>())
            .def(nb::init< Array4<T> const &, int >(), nb::keep_alive<1, 2>())
            .def(nb::init< Array4<T> const &, int, int >(), nb::keep_alive<1, 2>())
            //.def(nb::init< T*, Dim3 const &, Dim3 const &, int >())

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
             * the reference count says.
             *
             * Keep this overload last: it matches any argument, so later ones never run.
             */
            .def("__init__", [array_name](nb::pointer_and_handle<Array4<T>> self,
                                          pyAMReX::array_like<T> const & src) {
                // on failure, this raises the error from the source
                pyAMReX::HostArray<T> const arr(src);
                if (arr.is_temporary())
                    throw nb::type_error(("Array4 is a non-owning view, but this source cannot be "
                        "viewed as '" + pyAMReX::array_typestr<T_no_cv>() + "' without a temporary. "
                        "Copy it first, e.g., with numpy.array(source, dtype=..., order='C').").c_str());

                // a const Array4 can view any source
                if constexpr (is_not_const<T>())
                {
                    if (!arr.flag("writeable"))
                        throw nb::value_error((array_name + " is a writeable view, but this source is "
                            "read-only. Use " + array_name + "_const or copy the source first, e.g., "
                            "with numpy.array(source, order='C').").c_str());
                }

                if (arr.shape.size() != 3)
                    throw nb::value_error((array_name + " can only view 3D arrays at the moment, but "
                        "this source is " + std::to_string(arr.shape.size()) + "D.").c_str());
                // TODO:
                //   In 2D, Array4 still needs to be accessed with (i,j,k) or (i,j,k,n), with k = 0.
                //   Likewise in 1D.
                //   We could also add support for 4D numpy arrays, treating the slowest
                //   varying index as component "n".

                // AMReX indices are int
                constexpr auto max_extent = static_cast<nb::ssize_t>(std::numeric_limits<int>::max());
                if (std::any_of(arr.shape.begin(), arr.shape.end(),
                                [](nb::ssize_t extent) { return extent > max_extent; }))
                    throw nb::value_error((array_name + " cannot view this source, because an axis has "
                        "more than " + std::to_string(max_extent) + " elements.").c_str());

                // the i index has unit stride, and all strides are whole elements;
                // the stride of an axis with a single element or in an empty array is
                // never used
                auto const item_size = static_cast<nb::ssize_t>(sizeof(T));
                auto const uses_stride = [&arr](std::size_t axis) {
                    return arr.size > 0 && arr.shape.at(axis) > 1;
                };
                if ((uses_stride(2) && arr.strides.at(2) != item_size) ||
                    (uses_stride(1) && arr.strides.at(1) % item_size != 0) ||
                    (uses_stride(0) && arr.strides.at(0) % item_size != 0))
                    throw nb::value_error("Array4 is a non-owning view, but it cannot represent "
                        "the strides of this source: the last axis needs a stride of one element "
                        "and the others whole elements. Copy it first, e.g., with "
                        "numpy.array(source, order='C').");

                // strides in elements; unused strides are set as if the axis was contiguous
                Long const jstride = uses_stride(1) ?
                    static_cast<Long>(arr.strides.at(1) / item_size) :
                    static_cast<Long>(arr.shape.at(2));
                Long const kstride = uses_stride(0) ?
                    static_cast<Long>(arr.strides.at(0) / item_size) :
                    jstride * static_cast<Long>(arr.shape.at(1));

                Array4<T> a4;

                // In GPU builds, unless AMReX_ARRAY4_64BIT_INDEX is ON, AMReX stores the j and
                // k strides as int and also adds up the offset of an element in 32 bit. As for
                // the box of a BaseFab, less than 2^31 elements can be in reach.
                using stride_t = std::remove_cvref_t<decltype(a4.stride.a[0])>;
                if constexpr (std::is_same_v<stride_t, int>)
                {
                    // offset of the last element along an axis; limiting the stride avoids an
                    // overflow here and is still too far
                    constexpr Long int_max = std::numeric_limits<int>::max();
                    auto const last_offset = [&](std::size_t axis, Long stride) {
                        return uses_stride(axis) ?
                            std::clamp(stride, -int_max, int_max) * static_cast<Long>(arr.shape.at(axis) - 1) :
                            Long(0);
                    };
                    Long lowest = 0, highest = 0;
                    for (Long const offset : {last_offset(2, 1), last_offset(1, jstride), last_offset(0, kstride)}) {
                        lowest += std::min(offset, Long(0));
                        highest += std::max(offset, Long(0));
                    }
                    if (lowest <= -int_max || highest >= int_max)
                        throw nb::value_error((array_name + " cannot view this source, because its "
                            "elements are too far apart for the 32-bit indices of this GPU build. "
                            "View a smaller part, copy a source with gaps first, e.g., with "
                            "numpy.array(source, order='C'), or build AMReX with "
                            "AMReX_ARRAY4_64BIT_INDEX=ON.").c_str());
                }

                a4.p = arr.data();
                a4.begin = IntVectND<4>{0, 0, 0, 0};
                // C->F index conversion here
                // p[(i-begin[0])+(j-begin[1])*jstride+(k-begin[2])*kstride+n*nstride];
                a4.end[0] = (int)arr.shape.at(2); // fastest varying index
                a4.end[1] = (int)arr.shape.at(1);
                a4.end[2] = (int)arr.shape.at(0);
                a4.end[3] = 1;
                // buffer protocol strides are in bytes, AMReX strides are
                // elements.  In AMReX, 0 is the unit stride direction,
                // which we do not need to set. For the buffer protocol, 2 is
                // the unit stride direction. If AMReX has a set function,
                // we would do
                //  a4.set_stride<0>(buf.strides.at(2)); // not needed
                //  a4.set_stride<1>(buf.strides.at(1));
                //  a4.set_stride<2>(buf.strides.at(0));
                // Unfortunately, amrex::Array4 does not have a public function for setting
                // strides. The j and k strides are stored at stride.a[0] and stride.a[1].
                a4.stride.a[0] = static_cast<stride_t>(jstride);
                a4.stride.a[1] = static_cast<stride_t>(kstride);
                // 3D == no component: stride here should not matter
                Long const nstride = kstride * static_cast<Long>(arr.shape.at(0));
                // Since AMReX-Codes/amrex#6225, the component stride of an Array4 is stored
                // separately in stride.n (and stride.a has only two elements); before that,
                // it was stored at stride.a[2].
                if constexpr (requires { a4.stride.n; }) {
                    a4.stride.n = nstride;
                } else {
                    a4.stride.a[2] = nstride;
                }

                new (self.p) Array4<T>(a4);
                nb::keep_alive_obj(self.h, arr.array);
                nb::keep_alive_obj(self.h, src);
            },
            "Non-owning view of a 3D array of this type, e.g., a NumPy array.\n\n"
            "Raises if the view would need a converted copy or if an Array4 cannot represent the "
            "dimensions, extents or strides of the source. Read-only sources need a const Array4.")

            /* init from __cuda_array_interface__: non-owning view
             * TODO
             */


            // CPU: __array_interface__ v3
            // https://numpy.org/doc/stable/reference/arrays.interface.html
            .def_prop_ro("__array_interface__", [](Array4<T> const & a4) {
                return pyAMReX::array_interface(a4);
            })

            // CPU: __array_function__ interface (TODO)
            //
            // NEP 18 — A dispatch mechanism for NumPy's high level array functions.
            //   https://numpy.org/neps/nep-0018-array-function-protocol.html
            // This enables code using NumPy to be directly operated on Array4 arrays.
            // __array_function__ feature requires NumPy 1.16 or later.


            // Nvidia GPUs: __cuda_array_interface__ v3
            // https://numba.readthedocs.io/en/latest/cuda/cuda_array_interface.html
            .def_prop_ro("__cuda_array_interface__", [](Array4<T> const & a4) {
                auto d = pyAMReX::array_interface(a4);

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
                d["stream"] = nb::none();

                d["version"] = 3;
                return d;
            })


            .def("to_host", [](Array4<T> const & a4)
                -> nb::typed<nb::object, nb::ndarray<nb::numpy, T_no_cv>>
            {
                // nb::tuple to std::vector
                auto const a4i = pyAMReX::array_interface(a4);
                auto const shape = nb::cast<std::vector<nb::ssize_t>>(a4i["shape"]);

                // allocate host memory copy: always C-contiguous, even if a4 has other strides
                nb::object const h_data = nb::module_::import_("numpy").attr("empty")(
                    shape, pyAMReX::array_typestr<T_no_cv>());
                if (a4.size() == 0) { return h_data; }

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

                T_no_cv * dst = nb::cast<nb::ndarray<nb::numpy, T_no_cv>>(h_data).data();
                for (Long n = 0; n < loop[3]; ++n) {
                    for (Long k = 0; k < loop[2]; ++k) {
                        for (Long j = 0; j < loop[1]; ++j) {
                            T const * src = a4.dataPtr() + j*strides[1] + k*strides[2] + n*strides[3];
                            Gpu::copyAsync(Gpu::deviceToHost, src, src + chunk, dst);
                            dst += chunk;
                        }
                    }
                }
                // host data is unpinned
                Gpu::streamSynchronize();

                return h_data;
            },
            "Copy to a new, C-contiguous NumPy array in host memory, indexed as n,z,y,x.")

            //.def("__contains__", &Array4<T>::contains)  // syntax: "other in b"
            .def("contains", [](Array4<T> const& a4, int i, int j, int k) noexcept {
                return a4.contains(i,j,k);
            }, nb::arg("i"), nb::arg("j"), nb::arg("k"))
            .def("contains", [](Array4<T> const& a4, IntVect const& iv) noexcept {
                return a4.contains(iv);
            }, nb::arg("iv"))
            .def("contains", [](Array4<T> const& a4, Dim3 const& cell) noexcept {
                return a4.contains(cell);
            }, nb::arg("cell"))

            // getter
            .def("__getitem__", [](Array4<T> & a4, IntVect const & v){ return a4(v); })
            .def("__getitem__", [](Array4<T> & a4, std::array<int, 4> const key){
                return a4(key[0], key[1], key[2], key[3]);
            })
            .def("__getitem__", [](Array4<T> & a4, std::array<int, 3> const key){
                return a4(key[0], key[1], key[2]);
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
                .def("__setitem__", [](Array4<T> & a4, IntVect const & v, T const value){ a4(v) = value; })
                .def("__setitem__", [](Array4<T> & a4, std::array<int, 4> const key, T const value){
                    a4(key[0], key[1], key[2], key[3]) = value;
                })
                .def("__setitem__", [](Array4<T> & a4, std::array<int, 3> const key, T const value){
                    a4(key[0], key[1], key[2]) = value;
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
