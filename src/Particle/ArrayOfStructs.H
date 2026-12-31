/* Copyright 2022 The AMReX Community
 *
 * Authors: Ryan Sandberg, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"
#include "Base/ArrayInterface.H"

#include "Base/CheckedIndex.H"

#include <AMReX_ArrayOfStructs.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_Particle.H>

#include <cstddef>
#include <sstream>
#include <string>


namespace
{
    using namespace amrex;

    /** CPU: __array_interface__ v3
     *
     * https://numpy.org/doc/stable/reference/arrays.interface.html
     */
    template <typename T_ParticleType,
              template<class> class Allocator=DefaultAllocator>
    py::dict
    array_interface(ArrayOfStructs<T_ParticleType, Allocator> const & aos)
    {
        using ParticleType = T_ParticleType;
        using RealType     = typename ParticleType::RealType;

        auto d = py::dict();
        bool const read_only = false;
        d["data"] = py::make_tuple(std::intptr_t(aos.dataPtr()), read_only);
        d["shape"] = py::make_tuple(aos.size());
        d["strides"] = py::make_tuple(sizeof(ParticleType));
        d["typestr"] = "|V" + std::to_string(sizeof(ParticleType));
        py::list descr;
        descr.append(py::make_tuple("x", pyAMReX::array_typestr<RealType>()));
#if (AMREX_SPACEDIM >= 2)
        descr.append(py::make_tuple("y", pyAMReX::array_typestr<RealType>()));
#endif
#if (AMREX_SPACEDIM >= 3)
        descr.append(py::make_tuple("z", pyAMReX::array_typestr<RealType>()));
#endif

        /* Note AMReX_Particle.H:
         * struct alignas(sizeof(double)) Particle ...
         *   aligns the ParticleBase base class (pads the end if needed).
         * in
         * struct ParticleBase
         * {
         *   T m_pos[AMREX_SPACEDIM];
         *   T m_rdata[NReal];
         *   uint64_t m_idcpu = 0;
         *   int m_idata[NInt];
         * };
         */
        if constexpr (ParticleType::NReal > 0) {
            for(int ii=0; ii < ParticleType::NReal; ii++) {
                descr.append(py::make_tuple("rdata_"+std::to_string(ii),pyAMReX::array_typestr<RealType>()));
            }
        }
        // Empty space due to the alignment of idcpu. The compiler decides if there is any,
        // e.g., in single precision and 3D: 4 bytes on x86-64, but none on 32-bit x86 Linux.
        using BaseType = ParticleBase<RealType, ParticleType::NReal, ParticleType::NInt>;
        constexpr std::size_t end_of_reals = sizeof(RealType) * (AMREX_SPACEDIM + ParticleType::NReal);
        constexpr std::size_t padding = offsetof(BaseType, m_idcpu) - end_of_reals;
        if constexpr (padding > 0) {
            descr.append(py::make_tuple("", "|V" + std::to_string(padding)));
        }
        descr.append(py::make_tuple("idcpu", pyAMReX::array_typestr<uint64_t>()) );
        if constexpr (ParticleType::NInt > 0) {
            for(int ii=0; ii < ParticleType::NInt; ++ii) {
                descr.append(py::make_tuple("idata_"+std::to_string(ii),pyAMReX::array_typestr<int>()));
            }
        }/*
        if constexpr (ParticleType::NInt % 2 != 0) {  // alignas
            descr.append(py::make_tuple("", "|V4"));  // empty space due to alignment
        }*/

        d["descr"] = descr;
        d["version"] = 3;
        return d;
    }
}

template <typename T_ParticleType,
          template<class> class Allocator=DefaultAllocator>
void make_ArrayOfStructs(py::module &m, std::string allocstr)
{
    using namespace amrex;

    using AOSType = ArrayOfStructs<T_ParticleType, Allocator>;
    using ParticleType  = T_ParticleType;

    auto const aos_name = std::string("ArrayOfStructs_")
                          .append(std::to_string(ParticleType::NReal)).append("_")
                          .append(std::to_string(ParticleType::NInt)).append("_")
                          .append(allocstr);
    py::class_<AOSType>(m, aos_name.c_str())
        .def(py::init())
        // TODO:
        //operator()
        // .def("__call__", [](AOSType const & pv){ return pv();})
        .def("size", &AOSType::size)
        .def("numParticles", &AOSType::numParticles)
        .def("numRealParticles", &AOSType::numRealParticles)
        .def("numNeighborParticles", &AOSType::numNeighborParticles)
        .def("numTotalParticles", &AOSType::numTotalParticles)
        .def("setNumNeighbors", &AOSType::setNumNeighbors)
        .def("getNumNeighbors", &AOSType::getNumNeighbors)
        .def("empty", py::overload_cast<>(&AOSType::empty))
        .def("empty", py::overload_cast<>(&AOSType::empty, py::const_))
        .def("push_back", &AOSType::push_back)
        .def("pop_back", &AOSType::pop_back)
        .def("back", py::overload_cast<>(&AOSType::back),"get back member.  Problem!!!!! this is perfo")

        // setter & getter
        .def_property_readonly("__array_interface__", [](AOSType const & aos) {
            return pyAMReX::numpy_array_interface(array_interface(aos));
        })
        .def_property_readonly("__cuda_array_interface__", [](AOSType const & aos) {
            // Nvidia GPUs: __cuda_array_interface__ v3
            // https://numba.readthedocs.io/en/latest/cuda/cuda_array_interface.html
            auto d = array_interface(aos);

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

        // note: no __dlpack__/__dlpack_device__ here on purpose.
        // ArrayOfStructs elements are records (Particle<NReal, NInt>) and
        // DLPack cannot express record/struct dtypes, unlike the
        // __array_interface__ "descr" above. Use the per-component
        // struct-of-arrays (SoA) data for DLPack exchange instead.

        .def("test_sizes", [](){ })
        .def("__setitem__", [](AOSType &aos, int const v,  const ParticleType& p){
            aos[pyAMReX::checked_index(v, aos.size(), "ArrayOfStructs")] = p;
        })
        .def("__getitem__", [](AOSType &aos, int const v) -> ParticleType& {
            return aos[pyAMReX::checked_index(v, aos.size(), "ArrayOfStructs")];
        }, py::return_value_policy::reference_internal)

        .def("to_host", [](AOSType const & aos) {
            ArrayOfStructs<T_ParticleType, amrex::PinnedArenaAllocator> h_data;
            h_data.resize(aos.size());
            //py::array_t<T_ParticleType> h_data(aos.size());
            amrex::Gpu::copy(amrex::Gpu::deviceToHost,
               aos.begin(), aos.end(),
               h_data.begin()
               //h_data.ptr()
            );
            return h_data;
        })
    ;
}

template <int NReal, int NInt, bool only_polymorphic=false>
void make_ArrayOfStructs(py::module &m)
{
    using namespace amrex;

    // AMReX legacy AoS position + id/cpu particle ype
    using ParticleType = Particle<NReal, NInt>;

    if constexpr (!only_polymorphic) {
        // first, because used as copy target in methods in containers with other allocators
        make_ArrayOfStructs<ParticleType, amrex::PinnedArenaAllocator> (m, "pinned");

        // see Src/Base/AMReX_GpuContainers.H
        //   !AMREX_USE_GPU: DefaultAllocator = std::allocator
        //    AMREX_USE_GPU: DefaultAllocator = amrex::ArenaAllocator

        //   work-around for https://github.com/pybind/pybind11/pull/4581
        //make_ArrayOfStructs<ParticleType, std::allocator> (m, "std");
        //make_ArrayOfStructs<ParticleType, amrex::ArenaAllocator> (m, "arena");
#ifdef AMREX_USE_GPU
        make_ArrayOfStructs<ParticleType, std::allocator> (m, "std");
        make_ArrayOfStructs<ParticleType, amrex::DefaultAllocator> (m, "default");  // amrex::ArenaAllocator
#else
        make_ArrayOfStructs<ParticleType, amrex::DefaultAllocator> (m, "default");  // std::allocator
        make_ArrayOfStructs<ParticleType, amrex::ArenaAllocator> (m, "arena");
#endif
        //   end work-around
#ifdef AMREX_USE_GPU
        make_ArrayOfStructs<ParticleType, amrex::DeviceArenaAllocator> (m, "device");
        make_ArrayOfStructs<ParticleType, amrex::ManagedArenaAllocator> (m, "managed");
        make_ArrayOfStructs<ParticleType, amrex::AsyncArenaAllocator> (m, "async");
#endif
    }
    make_ArrayOfStructs<ParticleType, amrex::PolymorphicArenaAllocator> (m, "polymorphic");
}
