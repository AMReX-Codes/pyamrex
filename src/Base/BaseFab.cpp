/* Copyright 2021-2022 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "pyAMReX.H"

#include "Array4.H"
#include "ArrayInterface.H"
#include "BaseFab.H"

#include <AMReX_FArrayBox.H>

#include <istream>


namespace
{
    using namespace amrex;

    template< typename T >
    void init_bf(py::module &m, std::string typestr) {
        auto const bf_name = std::string("BaseFab_").append(typestr);
        py::class_< BaseFab<T> > py_bf(m, bf_name.c_str());
        py_bf
            .def("__repr__",
                 [bf_name](BaseFab<Real> const & bf) {
                     std::string r = "<amrex.";
                     r.append(bf_name).append(" (n_comp=");
                     r.append(std::to_string(bf.nComp())).append(")>");
                     return r;
                 }
            )

            .def(py::init< >())
            .def(py::init< Arena* >())
            .def(py::init< Box const &, int, Arena* >())
            //.def(py::init< >( Box const &, int, bool, bool, Arena* ))
            //.def(py::init< const BaseFab<T>&, MakeType, int, int >())
            // non-owning
            // note: we do not bind constructors from a T* or T const*. pybind11 converts a
            //       Python number to a pointer to a temporary, which is dangling afterwards.
            // note: as in C++, a fab from a const Array4 is a writeable view
            .def(py::init([](Array4<T> const & a4) {
                return pyAMReX::make_fab<BaseFab<T>>(a4);
            }), py::keep_alive<1, 2>())
            .def(py::init([](Array4<T> const & a4, IndexType t) {
                return pyAMReX::make_fab<BaseFab<T>>(a4, t);
            }), py::keep_alive<1, 2>())
            .def(py::init([](Array4<T const> const & a4) {
                return pyAMReX::make_fab<BaseFab<T>>(a4);
            }), py::keep_alive<1, 2>())
            .def(py::init([](Array4<T const> const & a4, IndexType t) {
                return pyAMReX::make_fab<BaseFab<T>>(a4, t);
            }), py::keep_alive<1, 2>())

            //.def_static("initialize", &BaseFab<T>::Initialize )
            //.def_static("finalize", &BaseFab<T>::Finalize )

            .def("resize", &BaseFab<T>::resize )
            .def("clear", &BaseFab<T>::clear )
            //.def("release", &BaseFab<T>::release )

            .def("n_bytes", py::overload_cast< >(&BaseFab<T>::nBytes, py::const_))
            .def("n_bytes", py::overload_cast< Box const &, int >(&BaseFab<T>::nBytes, py::const_))
            .def("n_bytes_owned", &BaseFab<T>::nBytesOwned )
            .def("n_comp", &BaseFab<T>::nComp )
            .def("num_pts", &BaseFab<T>::numPts )
            .def("size", &BaseFab<T>::size )
            .def("box", &BaseFab<T>::box )
            .def("length", &BaseFab<T>::length )

            .def("small_end", &BaseFab<T>::smallEnd )
            .def("big_end", &BaseFab<T>::bigEnd )
            // note: loVect and hiVect return int const*, which pybind11 casts to a single int
            .def("lo_vect", &BaseFab<T>::smallEnd )
            .def("hi_vect", &BaseFab<T>::bigEnd )

            // contains
            // prefetchToHost
            // prefetchToDevice
            .def("is_allocated", &BaseFab<T>::isAllocated )

            .def("array", [](BaseFab<T> & bf)
                { return bf.array(); },
                // as long as the return value (argument 0) exists, keep the fa (argument 1) alive
                py::keep_alive<0, 1>()
            )
            .def("const_array", [](BaseFab<T> const & bf)
                { return bf.const_array(); },
                // as long as the return value (argument 0) exists, keep the fa (argument 1) alive
                 py::keep_alive<0, 1>()
            )

            .def("to_host", [](BaseFab<T> const & bf) {
                bool const has_elements = bf.size() > 0;
                if (has_elements && !bf.isAllocated())
                    throw py::value_error("This fab has no memory to copy, because it is not allocated.");

                BaseFab<T> hbf(bf.box(), bf.nComp(), /*alloc=*/has_elements, /*shared=*/false,
                               The_Pinned_Arena());
                if (has_elements) {
                    auto const copy_to_host = pyAMReX::make_copy_to_host<T>(bf.dataPtr());
                    copy_to_host(bf.dataPtr(), bf.dataPtr() + bf.size(), hbf.dataPtr());
                    Gpu::streamSynchronize();
                }
                return hbf;
            }, py::return_value_policy::move,
            "Copy to a new fab in host memory.\n\n"
            "Raises if this fab has elements, but is not allocated.")

            // CPU: __array_interface__ v3
            // https://numpy.org/doc/stable/reference/arrays.interface.html
            // non-const: bf.array() on a const BaseFab would produce an
            // Array4<T const> and export a read-only array
            .def_property_readonly("__array_interface__", [](BaseFab<T> & bf) {
                return pyAMReX::numpy_array_interface(pyAMReX::array_interface(bf.array()));
            })

            // CPU: __array_function__ interface (TODO)
            //
            // NEP 18 — A dispatch mechanism for NumPy's high level array functions.
            //   https://numpy.org/neps/nep-0018-array-function-protocol.html
            // This enables code using NumPy to be directly operated on Array4 arrays.
            // __array_function__ feature requires NumPy 1.16 or later.


            // Nvidia GPUs: __cuda_array_interface__ v3
            // https://numba.readthedocs.io/en/latest/cuda/cuda_array_interface.html
            .def_property_readonly("__cuda_array_interface__", [](BaseFab<T> & bf) {
                auto d = pyAMReX::array_interface(bf.array());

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


            // getVal
            // setVal
            // setValIf
            // setValIfNot
            // setComplement
            // copy
            // copyToMem
            // copyFromMem
            // addFromMem

            // shift
            // shiftHalf

            // norminfmask
            // norm
            // abs
            // min
            // max
            // minmax
            // maxabs
            // indexFromValue
            // minIndex
            // maxIndex
            // maskLT
            // maskLE
            // maskEQ
            // maskGT
            // maskGE
            // sum
            // invert
            // negate
            // plus
            // atomicAdd
            // saxpy
            // xpay
            // addproduct
            // minus
            // mult
            // divide
            // protected_divide
            // linInterp
            // linComb
            // dot
            // dotmask

            // SetBoxType
        ;

        // DLPack protocol (CPU, NVIDIA GPU, AMD GPU, Intel GPU, etc.)
        // https://dmlc.github.io/dlpack/latest/
        // https://docs.cupy.dev/en/stable/user_guide/interoperability.html#dlpack-data-exchange-protocol
        if constexpr (pyAMReX::dlpack::has_dlpack_dtype_v<T>)
        {
            // non-const: bf.array() on a const BaseFab would produce an
            // Array4<T const> and export a read-only tensor
            pyAMReX::dlpack::add_dlpack(py_bf, [](BaseFab<T> & bf) {
                return pyAMReX::dlpack_info(bf.array());
            });
        }
    }
}

void init_BaseFab(py::module &m) {
    using namespace amrex;

    init_bf<Real>(m, "Real");
}
