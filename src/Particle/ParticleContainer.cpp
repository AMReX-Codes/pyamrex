/* Copyright 2022 The AMReX Community
 *
 * Authors: Ryan Sandberg, Axel Huebl, Andrew Myers
 * License: BSD-3-Clause-LBNL
 */
#include "ParticleContainer.H"

#include <AMReX_Particle.H>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>


namespace
{
    using namespace amrex;

    /** Pack one value per particle into idcpus, e.g., its id
     *
     * This writes to the elements of idcpus with respect to its strides, which can
     * be a field in an array of structs, also if that is not aligned. It raises if the
     * writes would not reach the object that the caller passed, and if a value does not
     * fit, because its extra bits would change other parts of an idcpu. If it raises,
     * then idcpus is unchanged.
     *
     * @param name of the Python function, for errors
     * @param target memory to write to
     * @param values one per particle
     * @param min_value smallest value that fits
     * @param max_value largest value that fits
     * @param pack function that writes a value to an idcpu
     */
    template <typename F>
    void pack_values (std::string const & name,
                      pyAMReX::array_like<uint64_t> const & target,
                      pyAMReX::aligned_array_t<std::int64_t, py::array::c_style> const & values,
                      std::int64_t min_value,
                      std::int64_t max_value,
                      F const & pack)
    {
        // not aligned_array_t: that would copy a misaligned target
        py::array_t<uint64_t> idcpus(target);
        // without elements, e.g., from an empty PODVector, there are no writes to lose
        if (idcpus.size() > 0 && pyAMReX::is_temporary(idcpus)) {
            throw py::type_error(name + " writes to its first argument, but this object cannot be "
                "accessed as a uint64 array without a copy. Pass, e.g., a NumPy array with "
                "dtype=numpy.uint64.");
        }
        if (idcpus.ndim() != 1) {
            throw std::runtime_error("Input should be 1-D NumPy array");
        }
        if (idcpus.size() != values.size()) {
            throw std::runtime_error("sizes do not match!");
        }

        auto * const idcpus_ptr = reinterpret_cast<char *>(idcpus.mutable_data());  // raises if read-only
        std::int64_t const * const values_ptr = values.data();

        for (py::ssize_t i = 0; i < values.size(); ++i) {
            if (values_ptr[i] < min_value || values_ptr[i] > max_value) {
                throw py::value_error(name + ": value " + std::to_string(values_ptr[i]) + " at index " +
                    std::to_string(i) + " is not in the range from " + std::to_string(min_value) +
                    " to " + std::to_string(max_value) + ".");
            }
        }

        for (py::ssize_t i = 0; i < idcpus.size(); ++i) {
            char * const ptr = idcpus_ptr + i * idcpus.strides(0);
            uint64_t idcpu;
            std::memcpy(&idcpu, ptr, sizeof(idcpu));
            pack(idcpu, values_ptr[i]);
            std::memcpy(ptr, &idcpu, sizeof(idcpu));
        }
    }

    void pack_ids (pyAMReX::array_like<uint64_t> const & idcpus,
                   pyAMReX::aligned_array_t<std::int64_t, py::array::c_style> const & ids)
    {
        // an idcpu has 39 bits for the absolute value of the id, and Long can be smaller
        constexpr std::int64_t max_id = std::min(
            (std::int64_t(1) << 39) - 1,
            std::int64_t(std::numeric_limits<Long>::max()));

        pack_values("pack_ids", idcpus, ids, -max_id, max_id,
            [](uint64_t & idcpu, std::int64_t id) { particle_impl::pack_id(idcpu, static_cast<Long>(id)); });
    }

    void pack_cpus (pyAMReX::array_like<uint64_t> const & idcpus,
                    pyAMReX::aligned_array_t<std::int64_t, py::array::c_style> const & cpus)
    {
        // an idcpu has 24 bits for the cpu
        constexpr std::int64_t max_cpu = (std::int64_t(1) << 24) - 1;

        pack_values("pack_cpus", idcpus, cpus, 0, max_cpu,
            [](uint64_t & idcpu, std::int64_t cpu) { particle_impl::pack_cpu(idcpu, static_cast<int>(cpu)); });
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
    m.def("pack_ids", &pack_ids, py::arg("idcpus"), py::arg("ids"),
        "Write particle ids into a 1D array of idcpus, in place, and keep their cpus.\n\n"
        "Raises without writing if idcpus is read-only or cannot be accessed as uint64 without a "
        "copy, or if the absolute value of an id is larger than 2**39 - 1.");
    m.def("pack_cpus", &pack_cpus, py::arg("idcpus"), py::arg("cpus"),
        "Write particle cpus into a 1D array of idcpus, in place, and keep their ids.\n\n"
        "Raises without writing if idcpus is read-only or cannot be accessed as uint64 without a "
        "copy, or if a cpu is not in the range from 0 to 2**24 - 1.");
    m.def("unpack_ids", py::vectorize(unpack_id));
    m.def("unpack_cpus", py::vectorize(unpack_cpu));
    m.def("make_invalid", make_invalid);
    m.def("make_valid", make_valid);
    m.def("is_valid", is_valid);
}
