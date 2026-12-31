/* Copyright 2022 The AMReX Community
 *
 * Authors: Ryan Sandberg, Axel Huebl, Andrew Myers
 * License: BSD-3-Clause-LBNL
 */
#include "ParticleContainer.H"

#include <AMReX_Particle.H>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>


namespace
{
    using namespace amrex;

    /** Pack one value per particle into idcpus, e.g., its id
     *
     * This writes to the elements of idcpus with respect to its strides, which can
     * be a field in an array of structs, also if that is not aligned. It raises if the
     * writes would not reach the object that the caller passed.
     *
     * @tparam T type of the values
     * @param name of the Python function, for errors
     * @param target memory to write to
     * @param values one per particle
     * @param pack function that writes a value to an idcpu
     */
    template <typename T, typename F>
    void pack_values (std::string const & name,
                      nb::handle target,
                      nb::handle values,
                      F const & pack)
    {
        // an aligned copy would not reach the target
        pyAMReX::HostArray<uint64_t> const idcpus(target, false);
        pyAMReX::HostArray<T> const vals(values);

        if (idcpus.is_temporary()) {
            throw nb::type_error((name + " writes to its first argument, but this object cannot be "
                "accessed as a uint64 array without a copy. Pass, e.g., a NumPy array with "
                "dtype=numpy.uint64.").c_str());
        }
        if (idcpus.shape.size() != 1 || vals.shape.size() != 1) {
            throw std::runtime_error("Input should be 1-D NumPy array");
        }
        if (idcpus.size != vals.size) {
            throw std::runtime_error("sizes do not match!");
        }
        if (!idcpus.flag("writeable")) {
            throw nb::value_error("array is not writeable");
        }

        for (nb::ssize_t i = 0; i < idcpus.size; ++i) {
            uint64_t idcpu;
            std::memcpy(&idcpu, idcpus.address(i), sizeof(idcpu));
            pack(idcpu, *vals.ptr(i));
            std::memcpy(idcpus.address(i), &idcpu, sizeof(idcpu));
        }
    }

    void pack_ids (pyAMReX::array_like<uint64_t> const & idcpus,
                   pyAMReX::array_like<amrex::Long> const & ids)
    {
        pack_values<amrex::Long>("pack_ids", idcpus, ids,
            [](uint64_t & idcpu, amrex::Long id) { particle_impl::pack_id(idcpu, id); });
    }

    void pack_cpus (pyAMReX::array_like<uint64_t> const & idcpus,
                    pyAMReX::array_like<int> const & cpus)
    {
        pack_values<int>("pack_cpus", idcpus, cpus,
            [](uint64_t & idcpu, int cpu) { particle_impl::pack_cpu(idcpu, cpu); });
    }

    Long unpack_id (uint64_t idcpu) {
        return particle_impl::unpack_id(idcpu);
    }

    int unpack_cpu (uint64_t idcpu) {
        return particle_impl::unpack_cpu(idcpu);
    }

    template<typename T, T (*Unpack)(uint64_t)>
    nb::typed<nb::object, nb::ndarray<nb::numpy, T>>
    unpack_array (
        nb::ndarray<nb::numpy, uint64_t const, nb::c_contig, nb::device::cpu> idcpus)
    {
        nb::list shape;
        for (std::size_t i = 0; i < idcpus.ndim(); ++i)
            shape.append(idcpus.shape(i));

        auto numpy = nb::module_::import_("numpy");
        auto result = numpy.attr("empty")(
            shape, pyAMReX::array_typestr<T>()
        );
        auto output = nb::cast<nb::ndarray<nb::numpy, T, nb::c_contig>>(result);
        auto const * input_ptr = idcpus.data();
        auto * output_ptr = output.data();
        for (std::size_t i = 0; i < idcpus.size(); ++i)
            output_ptr[i] = Unpack(input_ptr[i]);
        return result;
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
void init_ParticleContainer_SoA(nb::module_& m);
#endif
#ifdef PYAMREX_CODES_tests
void init_ParticleContainer_tests(nb::module_& m);
#endif
#ifdef PYAMREX_CODES_FHDeX
void init_ParticleContainer_FHDeX(nb::module_& m);
#endif
#ifdef PYAMREX_CODES_ImpactX
void init_ParticleContainer_ImpactX(nb::module_& m);
#endif
#ifdef PYAMREX_CODES_WarpX
void init_ParticleContainer_WarpX(nb::module_& m);
#endif

void init_ParticleContainer(nb::module_& m) {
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
    m.def("unpack_ids", &unpack_id);
    m.def("unpack_ids", &unpack_array<Long, unpack_id>);
    m.def("unpack_cpus", &unpack_cpu);
    m.def("unpack_cpus", &unpack_array<int, unpack_cpu>);
    m.def("make_invalid", make_invalid);
    m.def("make_valid", make_valid);
    m.def("is_valid", is_valid);
}
