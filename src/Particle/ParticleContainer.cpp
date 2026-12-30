/* Copyright 2022 The AMReX Community
 *
 * Authors: Ryan Sandberg, Axel Huebl, Andrew Myers
 * License: BSD-3-Clause-LBNL
 */
#include "ParticleContainer.H"

#include <AMReX_Particle.H>

#include <cstdint>


namespace
{
    using namespace amrex;

    /** Pack one value per particle into idcpus, e.g., its id
     *
     * This writes to the elements of idcpus with respect to its strides, which can
     * be a field in an array of structs. NumPy makes a contiguous copy of the values
     * if needed.
     */
    template <typename T, typename F>
    void pack_values (py::array_t<uint64_t> & idcpus,
                      py::array_t<T, py::array::c_style | py::array::forcecast> const & values,
                      F const & pack)
    {
        if (idcpus.ndim() != 1) {
            throw std::runtime_error("Input should be 1-D NumPy array");
        }
        if (idcpus.size() != values.size()) {
            throw std::runtime_error("sizes do not match!");
        }

        auto idcpus_view = idcpus.mutable_unchecked<1>();  // raises if read-only
        T const * const values_ptr = values.data();
        for (py::ssize_t i = 0; i < idcpus_view.shape(0); ++i) {
            pack(idcpus_view(i), values_ptr[i]);
        }
    }

    void pack_ids (py::array_t<uint64_t> idcpus,
                   py::array_t<amrex::Long, py::array::c_style | py::array::forcecast> ids)
    {
        pack_values(idcpus, ids,
            [](uint64_t & idcpu, amrex::Long id) { particle_impl::pack_id(idcpu, id); });
    }

    void pack_cpus (py::array_t<uint64_t> idcpus,
                    py::array_t<int, py::array::c_style | py::array::forcecast> cpus)
    {
        pack_values(idcpus, cpus,
            [](uint64_t & idcpu, int cpu) { particle_impl::pack_cpu(idcpu, cpu); });
    }

    Long unpack_id (uint64_t idcpu) {
        return particle_impl::unpack_id(idcpu);
    }

    int unpack_cpu (uint64_t idcpu) {
        return particle_impl::unpack_cpu(idcpu);
    }

    uint64_t make_invalid (uint64_t idcpu) {
        particle_impl::make_invalid(idcpu);
        return idcpu;
    }

    uint64_t make_valid (uint64_t idcpu) {
        particle_impl::make_valid(idcpu);
        return idcpu;
    }

    bool is_valid (const uint64_t idcpu) {
        return particle_impl::is_valid(idcpu);
    }
}

// forward declarations
#ifdef PYAMREX_CODES_SoA
void init_ParticleContainer_SoA(py::module& m);
#endif
#ifdef PYAMREX_CODES_tests
void init_ParticleContainer_tests(py::module& m);
#endif
#ifdef PYAMREX_CODES_FHDeX
void init_ParticleContainer_FHDeX(py::module& m);
#endif
#ifdef PYAMREX_CODES_ImpactX
void init_ParticleContainer_ImpactX(py::module& m);
#endif
#ifdef PYAMREX_CODES_WarpX
void init_ParticleContainer_WarpX(py::module& m);
#endif

void init_ParticleContainer(py::module& m) {
    using namespace amrex;

    // TODO: we might need to move all or most of the defines in here into a
    //       test/example submodule, so they do not collide with downstream projects

    // most common case: ND particle + runtime attributes
    //   pure SoA
#ifdef PYAMREX_CODES_SoA
    init_ParticleContainer_SoA(m);
#endif
    //   legacy AoS + SoA
    //make_ParticleContainer_and_Iterators<Particle<0, 0>, 0, 0>(m);

    // used in tests
#ifdef PYAMREX_CODES_tests
    init_ParticleContainer_tests(m);
#endif

    // application codes
#ifdef PYAMREX_CODES_FHDeX
    init_ParticleContainer_FHDeX(m);
#endif
#ifdef PYAMREX_CODES_ImpactX
    init_ParticleContainer_ImpactX(m);
#endif
#ifdef PYAMREX_CODES_WarpX
    init_ParticleContainer_WarpX(m);
#endif

    // for particle idcpu arrays
    m.def("pack_ids", &pack_ids);
    m.def("pack_cpus", &pack_cpus);
    m.def("unpack_ids", py::vectorize(unpack_id));
    m.def("unpack_cpus", py::vectorize(unpack_cpu));
    m.def("make_invalid", make_invalid);
    m.def("make_valid", make_valid);
    m.def("is_valid", is_valid);
}
