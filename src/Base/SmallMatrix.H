/* Copyright 2021-2025 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"
#include "dlpack/DLPackHelpers.H"

#include <AMReX_SmallMatrix.H>

#include <complex>
#include <cstdint>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>


namespace
{
    /** CPU: __array_interface__ v3
     *
     * https://numpy.org/doc/stable/reference/arrays.interface.html
     *
     * This keeps the meaning of the indices: [row, column]. Only the strides
     * depend on the storage order of the matrix.
     */
    template<
        class T,
        int NRows,
        int NCols,
        amrex::Order ORDER = amrex::Order::F,
        int StartIndex = 0
    >
    py::dict
    array_interface (amrex::SmallMatrix<T, NRows, NCols, ORDER, StartIndex> const & m)
    {
        using namespace amrex;

        auto d = py::dict();
        auto const shape = py::make_tuple(py::ssize_t(NRows), py::ssize_t(NCols));
        // buffer protocol strides are in bytes
        auto const strides = ORDER == Order::F ? py::make_tuple(
            py::ssize_t(sizeof(T)),  // fastest varying index
            py::ssize_t(sizeof(T) * NRows)
        ) : py::make_tuple(
            py::ssize_t(sizeof(T) * NCols),
            py::ssize_t(sizeof(T))  // fastest varying index
        );
        bool const read_only = false;  // note: we could decide on is_not_const,
                                       // but many libs, e.g. PyTorch, do not
                                       // support read-only and will raise
                                       // warnings, casting to read-write
        d["data"] = py::make_tuple(std::intptr_t(&m.template get<0>()), read_only);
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

    template<class SM>
    void add_matrix_methods (py::class_<SM> & py_sm)
    {
        using T = typename SM::value_type;
        using T_no_cv = std::remove_cv_t<T>;
        static constexpr int row_size = SM::row_size;
        static constexpr int column_size = SM::column_size;
        static constexpr int starting_index = SM::starting_index;

        py_sm
            .def("dot", &SM::dot)
            .def("prod", &SM::product)  // NumPy name
            .def("set_val", &SM::setVal)
            .def("sum", &SM::sum)
            .def_property_readonly("T", &SM::transpose)   // NumPy name

            // operators
            .def(py::self + py::self)
            .def(py::self - py::self)
            .def(py::self * amrex::Real())
            .def(amrex::Real() * py::self)
            .def(-py::self)

            // getter
            .def("__getitem__", [](SM & sm, std::array<int, 2> const & key){
                if (key[0] < starting_index || key[0] >= row_size + starting_index ||
                    key[1] < starting_index || key[1] >= column_size + starting_index)
                    throw std::runtime_error(
                        "Index out of bounds: [" +
                        std::to_string(key[0]) + ", " +
                        std::to_string(key[1]) + "]");
                return sm(key[0], key[1]);
            })
        ;

        // setter
        if constexpr (pyAMReX::is_not_const<T>())
        {
            py_sm
                .def("__setitem__", [](SM & sm, std::array<int, 2> const & key, T_no_cv const value){
                    if (key[0] < SM::starting_index || key[0] >= SM::row_size + SM::starting_index ||
                        key[1] < SM::starting_index || key[1] >= SM::column_size + SM::starting_index)
                    {
                        throw std::runtime_error(
                            "Index out of bounds: [" +
                            std::to_string(key[0]) + ", " +
                            std::to_string(key[1]) + "]");
                    }
                    sm(key[0], key[1]) = value;
                })
            ;
        }

        // square matrix
        if constexpr (row_size == column_size)
        {
            py_sm
                .def_static("identity", []() { return SM::Identity(); })
                .def("trace", [](SM & sm){ return sm.trace(); })
                .def("transpose_in_place", [](SM & sm){ return sm.transposeInPlace(); })
            ;
        }
    }

    template<class T_SV>
    void add_get_set_Vector (py::class_<T_SV> &py_v)
    {
        using self = T_SV;
        using T = typename T_SV::value_type;
        using T_no_cv = std::remove_cv_t<T>;

        py_v
            .def("__getitem__", [](self & sm, int key){
                if (key < self::starting_index || key >= self::column_size * self::row_size + self::starting_index)
                    throw std::runtime_error("Index out of bounds: " + std::to_string(key));
                return sm(key);
            })
            .def("__setitem__", [](self & sm, int key, T_no_cv const value){
                if (key < self::starting_index || key >= self::column_size * self::row_size + self::starting_index)
                    throw std::runtime_error("Index out of bounds: " + std::to_string(key));
                sm(key) = value;
            })
        ;
    }

    template<class SM>
    py::class_<SM>
    make_SmallMatrix_or_Vector (py::module &m, std::string typestr)
    {
        using namespace amrex;

        // If this type was already registered (e.g., a shared vector type
        // between different matrix sizes), return the existing binding.
        if (auto *tinfo = py::detail::get_type_info(typeid(SM))) {
            return py::reinterpret_borrow<py::class_<SM>>(
                py::handle(reinterpret_cast<PyObject*>(tinfo->type))
            );
        }

        using T = typename SM::value_type;
        using T_no_cv = std::remove_cv_t<T>;
        static constexpr int row_size = SM::row_size;
        static constexpr int column_size = SM::column_size;
        static constexpr Order ordering = SM::ordering;
        static constexpr int starting_index = SM::starting_index;

        // dispatch simpler via: py::format_descriptor<T>::format() naming
        // but note the _const suffix that might be needed
        auto const sm_name = std::string("SmallMatrix_")
            .append(std::to_string(row_size)).append("x").append(std::to_string(column_size))
            .append("_").append(ordering == Order::F ? "F" : "C")
            .append("_SI").append(std::to_string(starting_index))
            .append("_").append(typestr);
        py::class_< SM > py_sm(m, sm_name.c_str());
        py_sm
            .def("__repr__",
                [](SM const & sm) {
                     // similar look & feel like numpy.ndarray.__repr__
                     std::stringstream ss;
                     for (int i = sm.starting_index; i < sm.row_size + sm.starting_index; ++i) {
                         if (i > sm.starting_index) { ss << ",\n             "; }
                         ss << "[";
                         ss << sm(i, sm.starting_index);
                         for (int j = 1 + sm.starting_index; j < sm.column_size + sm.starting_index; ++j) {
                            ss << ", " << sm(i, j);
                         }
                         ss << "]";
                     }
                     using namespace std::string_literals;
                     return "SmallMatrix(["s +
                            ss.str() +
                            "])"s;
                 }
            )

            .def_property_readonly("size", [](SM const &){ return SM::row_size * SM::column_size; })
            .def_property_readonly("row_size", [](SM const &){ return SM::row_size; })
            .def_property_readonly("column_size", [](SM const &){ return SM::column_size; })
            .def_property_readonly("order", [](SM const &){ return SM::ordering == Order::F ? "F" : "C"; })  // NumPy name
            .def_property_readonly("starting_index", [](SM const &){ return SM::starting_index; })

            .def_static("zero", [](){ return SM::Zero(); })

            .def(py::init([](){ return SM{}; }))  // zero-init
            .def(py::init<SM const &>())          // copy-init

            /* init from a numpy or other buffer protocol array: copy
             *
             * This keeps the meaning of the indices, whatever the memory layouts of the
             * source and of this matrix are. Same as in the C++ constructor of SmallMatrix,
             * nested lists are rows.
             */
            .def(py::init([](pyAMReX::aligned_array_t<T> const & arr)
            {
                constexpr bool is_vector = SM::column_size == 1 || SM::row_size == 1;
                constexpr int start = SM::starting_index;

                auto sm = std::make_unique< SM >();

                if constexpr (is_vector) {
                    if (arr.ndim() == 1) {
                        if (arr.size() != SM::column_size * SM::row_size)
                            throw std::runtime_error("Array size mismatch: Expected " + std::to_string(SM::column_size * SM::row_size) +
                                                     " elements, but passed " + std::to_string(arr.size()) + " elements.");
                        auto const src = arr.template unchecked<1>();
                        for (int i = 0; i < SM::column_size * SM::row_size; ++i) {
                            (*sm)(i + start) = src(i);
                        }
                        return sm;
                    }
                }

                if (arr.ndim() != 2)
                    throw std::runtime_error("The SmallMatrix to create is " + std::string(is_vector ? "1D or 2D" : "2D") +
                                             ", but the passed array is " + std::to_string(arr.ndim()) + "D.");
                if (arr.shape(0) != SM::row_size || arr.shape(1) != SM::column_size)
                    throw std::runtime_error("Array shape mismatch: Expected (" +
                                             std::to_string(SM::row_size) + ", " + std::to_string(SM::column_size) +
                                             ") for (rows, columns), but passed (" +
                                             std::to_string(arr.shape(0)) + ", " + std::to_string(arr.shape(1)) + ").");
                auto const src = arr.template unchecked<2>();
                for (int i = 0; i < SM::row_size; ++i) {
                    for (int j = 0; j < SM::column_size; ++j) {
                        (*sm)(i + start, j + start) = src(i, j);
                    }
                }

                return sm;
            }),
            "Copy from an array or nested lists, e.g., a NumPy array.\n\n"
            "The source is indexed as [row, column], like this matrix, whatever the memory layout "
            "of either is. Thus, SmallMatrix(m.to_numpy()) is equal to m. A source with another "
            "shape raises. Vectors also accept a 1D source.")

            /* init from __cuda_array_interface__: device-to-host copy
             * TODO
             */


            // CPU: __array_interface__ v3
            // https://numpy.org/doc/stable/reference/arrays.interface.html
            .def_property_readonly("__array_interface__", [](SM const & sm) {
                return array_interface(sm);
            })

            // CPU: __array_function__ interface (TODO)
            //
            // NEP 18 — A dispatch mechanism for NumPy's high level array functions.
            //   https://numpy.org/neps/nep-0018-array-function-protocol.html
            // This enables code using NumPy to be directly operated on Array4 arrays.
            // __array_function__ feature requires NumPy 1.16 or later.


            // Nvidia GPUs: __cuda_array_interface__ v3
            // https://numba.readthedocs.io/en/latest/cuda/cuda_array_interface.html
            .def_property_readonly("__cuda_array_interface__", [](SM const & sm)
            {
                auto d = array_interface(sm);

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


        ;

        // DLPack protocol (CPU, NVIDIA GPU, AMD GPU, Intel GPU, etc.)
        // https://dmlc.github.io/dlpack/latest/
        // note: element types without a DLPack representation (long double)
        //       do not receive __dlpack__/__dlpack_device__ at all
        if constexpr (pyAMReX::dlpack::has_dlpack_dtype_v<T_no_cv>)
        {
            namespace dlpack = pyAMReX::dlpack;

            dlpack::add_dlpack(py_sm, [](SM const & sm) {
                dlpack::DLPackInfo info;
                info.data = const_cast<void*>(
                    static_cast<void const*>(&sm.template get<0>()));
                // SmallMatrix data lives in the pybind11-owned object itself
                // (host memory); the capsule's producer reference keeps the
                // stack value type alive
                info.device = DLDevice{kDLCPU, 0};
                info.dtype = dlpack::get_dlpack_dtype<T_no_cv>();
                // indexed as [row, column], strides in elements,
                // mirroring array_interface above
                info.shape = {SM::row_size, SM::column_size};
                if (SM::ordering == amrex::Order::F) {
                    info.strides = {1, SM::row_size};
                } else {
                    info.strides = {SM::column_size, 1};
                }
                info.read_only = !pyAMReX::is_not_const<T>();
                info.itemsize = sizeof(T_no_cv);
                return info;
            });
        }

        // vector setter/getter
        if constexpr (column_size == 1 || row_size == 1) {
            add_get_set_Vector(py_sm);
        }

        return py_sm;
    }
}

namespace pyAMReX
{
    template<
        class T,
        int NRows,
        int NCols,
        amrex::Order ORDER = amrex::Order::F,
        int StartIndex = 0
    >
    void make_SmallMatrix (py::module &m, std::string typestr)
    {
        using namespace amrex;

        using SM = SmallMatrix<T, NRows, NCols, ORDER, StartIndex>;
        using SM_T = SmallMatrix<T, NCols, NRows, ORDER, StartIndex>;  // transposed

        // Input vectors for matrix-vector and vector-matrix multiplication:
        //   SM * ColVec = (NRows x NCols) * (NCols x 1)
        //   RowVec * SM = (1 x NRows) * (NRows x NCols)
        using ColVec = SmallMatrix<T, NCols, 1, Order::F, StartIndex>;
        using RowVec = SmallMatrix<T, 1, NRows, Order::F, StartIndex>;

        py::class_<SM> py_sm = make_SmallMatrix_or_Vector<SM>(m, typestr);
        py::class_<ColVec> py_svc = make_SmallMatrix_or_Vector<ColVec>(m, typestr);
        py::class_<RowVec> py_svr = make_SmallMatrix_or_Vector<RowVec>(m, typestr);

        // methods, getter, setter
        if constexpr (NRows != NCols) {
            py::class_<SM_T> py_sm_T = make_SmallMatrix_or_Vector<SM_T>(m, typestr);
            add_matrix_methods(py_sm_T);
        }
        add_matrix_methods(py_sm);

        // operators for matrix-matrix (square matrices only)
        if constexpr (NRows == NCols) {
            py_sm
                .def(py::self * py::self)
            ;
        }
        // For non-square matrices, the output vectors have different
        // dimensions than the input vectors.
        //   (NRows x NCols) * (NCols x 1) = (NRows x 1)
        //   (1 x NRows) * (NRows x NCols) = (1 x NCols)
        else {
            using OutColVec = SmallMatrix<T, NRows, 1, Order::F, StartIndex>;
            using OutRowVec = SmallMatrix<T, 1, NCols, Order::F, StartIndex>;

            py::class_<OutColVec> py_svoc = make_SmallMatrix_or_Vector<OutColVec>(m, typestr);
            py::class_<OutRowVec> py_svor = make_SmallMatrix_or_Vector<OutRowVec>(m, typestr);

            // methods, getter, setter
            add_matrix_methods(py_svoc);
            add_matrix_methods(py_svor);
        }


        // methods, getter, setter
        add_matrix_methods(py_svc);
        add_matrix_methods(py_svr);

        // operators for matrix-vector & vector-matrix
        py_sm
            .def(py::self * ColVec())
            .def(RowVec() * py::self)
        ;
    }
}
