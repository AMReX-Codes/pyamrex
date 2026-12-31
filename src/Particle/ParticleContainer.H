/* Copyright 2022 The AMReX Community
 *
 * Authors: Ryan Sandberg, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"

#include "Particle.H"
#include "ArrayOfStructs.H"
#include "StructOfArrays.H"
#include "ParticleTile.H"

#include <AMReX_BoxArray.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_IntVect.H>
#include <AMReX_ParGDB.H>
#include <AMReX_ParIter.H>
#include <AMReX_Particle.H>
#include <AMReX_Particles.H>
#include <AMReX_ParticleContainerBase.H>
#include <AMReX_ParticleContainer.H>
#include <AMReX_ParticleTile.H>
#include <AMReX_ArrayOfStructs.H>

#include <string>
#include <sstream>
#include <stdexcept>
#include <vector>


template <typename T_ParticleType, int T_NArrayReal=0, int T_NArrayInt=0>
std::string particle_type_suffix ()
{
    std::string suffix;
    if constexpr (T_ParticleType::is_soa_particle)
        suffix = "pureSoA_" +
                 std::to_string(T_NArrayReal) + "_" +
                 std::to_string(T_NArrayInt);
    else
        suffix = std::to_string(T_ParticleType::NReal) + "_" +
                 std::to_string(T_ParticleType::NInt) + "_" +
                 std::to_string(T_NArrayReal) + "_" +
                 std::to_string(T_NArrayInt);

    return suffix;
}

template <bool is_const, typename T_ParIter, template<class> class Allocator=amrex::DefaultAllocator>
auto  // std::tuple<py_it, py_it_base>
define_Iterators (py::module &m, std::string allocstr)
{
    using namespace amrex;

    using iterator = T_ParIter;
    using container = typename iterator::ContainerType;
    using ParticleType = typename container::ParticleType;
    constexpr int NArrayReal = container::NArrayReal;
    constexpr int NArrayInt = container::NArrayInt;
    using iterator_base = amrex::ParIterBase_impl<is_const, ParticleType, NArrayReal, NArrayInt, Allocator>;

    std::string const suffix = particle_type_suffix<ParticleType, NArrayReal, NArrayInt>();

    std::string particle_it_base_name = std::string("Par");
    if (is_const) particle_it_base_name += "Const";
    particle_it_base_name += "IterBase_" + suffix + "_" + allocstr;
    auto py_it_base = py::class_<iterator_base, MFIter>(m, particle_it_base_name.c_str(), py::dynamic_attr());

    auto particle_it_name = std::string("Par");
    if (is_const) particle_it_name += "Const";
    particle_it_name += std::string("Iter_") + suffix + "_" + allocstr;
    auto py_it = py::class_<iterator, iterator_base>(m, particle_it_name.c_str())
        .def("__repr__",
             [particle_it_name](iterator const & pti) {
                 std::string r = "<amrex." + particle_it_name + " (";
                 if( !pti.isValid() ) { r.append("in"); }
                 r.append("valid)>");
                 return r;
             }
        )
    ;
    return std::tuple(py_it, py_it_base);
}

template <typename T_PyParIter, typename T_PyParIterBase>
void make_Iterators (
    T_PyParIter & py_it,
    T_PyParIterBase & py_it_base
)
{
    using namespace amrex;

    using iterator = typename T_PyParIter::type;
    using container = typename iterator::ContainerType;
    using ParticleType = typename container::ParticleType;
    using iterator_base = typename T_PyParIterBase::type;

    py_it_base
        .def(py::init<container&, int>(),
            // while the created iterator (argument 1: this) exists,
            // keep the ParticleContainer (argument 2) alive
            py::keep_alive<1, 2>(),
            py::arg("particle_container"), py::arg("level"))
        //.def(py::init<container&, int, MFItInfo&>(),
        //     py::keep_alive<1, 2>(),
        //     py::arg("particle_container"), py::arg("level"), py::arg("info"))

        .def("particle_tile", &iterator_base::GetParticleTile,
                               py::return_value_policy::reference_internal)
        .def("soa", &iterator_base::GetStructOfArrays,
                               py::return_value_policy::reference_internal)

        .def_property_readonly_static("is_soa_particle", [](const py::object&){ return ParticleType::is_soa_particle;})
        .def_property_readonly("size", &iterator_base::numParticles,
                               "the number of particles on this tile")
        .def_property_readonly("num_particles", &iterator_base::numParticles)
        .def_property_readonly("num_real_particles", &iterator_base::numRealParticles)
        .def_property_readonly("num_neighbor_particles", &iterator_base::numNeighborParticles)
        .def_property_readonly("level", &iterator_base::GetLevel)
        .def_property_readonly("pair_index", &iterator_base::GetPairIndex)
        .def_property_readonly("is_valid", &iterator_base::isValid)
        .def("geom", &iterator_base::Geom, py::arg("level"))

        // helpers for iteration __next__
        .def("_incr", &iterator_base::operator++)
        .def("finalize", &iterator_base::Finalize)
    ;

    // only legacy particle has an AoS data structure for positions and id+cpu
    if constexpr (!ParticleType::is_soa_particle)
        py_it_base.def("aos",
                       &iterator_base::GetArrayOfStructs,
                       py::return_value_policy::reference_internal);

    py_it
        .def(py::init<container&, int>(),
            // while the created iterator (argument 1: this) exists,
            // keep the ParticleContainer (argument 2) alive
            py::keep_alive<1, 2>(),
            py::arg("particle_container"), py::arg("level"))
        //.def(py::init<container&, int, MFItInfo&>(),
        //     py::arg("particle_container"), py::arg("level"), py::arg("info"))
        .def_property_readonly_static("is_soa_particle", [](const py::object&){ return ParticleType::is_soa_particle;})
    ;
}

template <typename T_ParticleType, int T_NArrayReal=0, int T_NArrayInt=0>
void make_ParticleInitData (py::module &m) {
    using namespace amrex;

    using ParticleType = T_ParticleType;
    using ParticleInitData = ParticleInitType<ParticleType::NReal, ParticleType::NInt, T_NArrayReal, T_NArrayInt>;
    // depends on https://github.com/AMReX-Codes/amrex/pull/3280
    // using ParticleInitData = ParticleInitType<ParticleType, T_NArrayReal, T_NArrayInt>;

    std::string const suffix = particle_type_suffix<T_ParticleType, T_NArrayReal, T_NArrayInt>();
    auto const particle_init_data_type =
        std::string("ParticleInitType_") + suffix;
    auto py_particle_init_data = py::class_<ParticleInitData>(m, particle_init_data_type.c_str())
        .def(py::init<>())
        .def_property_readonly_static("is_soa_particle", [](const py::object&){return ParticleType::is_soa_particle;})
        .def_readwrite("real_array_data", &ParticleInitData::real_array_data)
        .def_readwrite("int_array_data", &ParticleInitData::int_array_data)
    ;

    // only legacy particle has an AoS data structure for positions and id+cpu
    if constexpr (!ParticleType::is_soa_particle)
        py_particle_init_data
            .def_readwrite("real_struct_data", &ParticleInitData::real_struct_data)
            .def_readwrite("int_struct_data", &ParticleInitData::int_struct_data);
}

template <typename T_ParticleType, int T_NArrayReal=0, int T_NArrayInt=0,
          template<class> class Allocator=amrex::DefaultAllocator>
void make_ParticleContainer_and_Iterators (py::module &m, std::string allocstr)
{
    using namespace amrex;

    using ParticleType = T_ParticleType;
    using ParticleContainerType = ParticleContainer_impl<
        ParticleType, T_NArrayReal, T_NArrayInt,
        Allocator
    >;
    using ParticleInitData = typename ParticleContainerType::ParticleInitData;
    using ParticleTileType = typename ParticleContainerType::ParticleTileType;

    using iterator = amrex::ParIter_impl<ParticleType, T_NArrayReal, T_NArrayInt, Allocator>;
    using const_iterator = amrex::ParConstIter_impl<ParticleType, T_NArrayReal, T_NArrayInt, Allocator>;
    auto [py_it, py_it_base] = define_Iterators< false, iterator, Allocator >(m, allocstr);
    auto [py_const_it, py_const_it_base] = define_Iterators< true, const_iterator, Allocator >(m, allocstr);

    std::string const suffix = particle_type_suffix<T_ParticleType, T_NArrayReal, T_NArrayInt>();
    auto const particle_container_type = std::string("ParticleContainer_") + suffix + "_" + allocstr;
#if AMREX_SPACEDIM == 1
    constexpr char const* intvect_zero_default = "IntVect1D(0)";
#elif AMREX_SPACEDIM == 2
    constexpr char const* intvect_zero_default = "IntVect2D(0)";
#else
    constexpr char const* intvect_zero_default = "IntVect3D(0)";
#endif
    auto py_pc = py::class_<ParticleContainerType>(m, particle_container_type.c_str())
        .def(py::init())
        .def(py::init<const Geometry&, const DistributionMapping&, const BoxArray&>())
        // construct from a ParGDBBase broker, e.g. AmrCore::GetParGDB();
        // keep the ParGDB (and its owner) alive while the container lives
        .def(py::init<ParGDBBase*>(), py::arg("gdb"), py::keep_alive<1, 2>(),
             "Construct from a particle metadata broker such as AmrCore.get_par_gdb().")
        .def(py::init<const Vector<Geometry>&,
                      const Vector<DistributionMapping>&,
                      const Vector<BoxArray>&,
                      const Vector<int>&>())
        .def(py::init<const Vector<Geometry>&,
                      const Vector<DistributionMapping>&,
                      const Vector<BoxArray>&,
                      const Vector<IntVect>&>())
    ;
    py_pc
        .def("define",
            py::overload_cast<ParGDBBase*>(&ParticleContainerType::Define),
            py::arg("gdb"), py::keep_alive<1, 2>(),
            "Define this container from a particle metadata broker.")

        .def("make_alike", &ParticleContainerType::template make_alike<Allocator>)

        .def_property("arena",
            &ParticleContainerType::arena,
            &ParticleContainerType::SetArena
        )

        .def_property_readonly_static("is_soa_particle", [](const py::object&){return ParticleType::is_soa_particle;})
        .def_property_readonly_static("num_struct_real", [](const py::object&){return ParticleContainerType::NStructReal; })
        .def_property_readonly_static("num_struct_int", [](const py::object&){return ParticleContainerType::NStructInt; })
        .def_property_readonly_static("num_array_real", [](const py::object&){return ParticleContainerType::NArrayReal; })
        .def_property_readonly_static("num_array_int", [](const py::object&){return ParticleContainerType::NArrayInt; })

        .def_property_readonly("num_real_comps", &ParticleContainerType::NumRealComps,
            "The number of compile-time and runtime Real components in SoA")
        .def_property_readonly("num_int_comps", &ParticleContainerType::NumIntComps,
            "The number of compile-time and runtime int components in SoA")
        .def_property_readonly("num_runtime_real_comps", &ParticleContainerType::NumRuntimeRealComps,
            "The number of runtime Real components in SoA")
        .def_property_readonly("num_runtime_int_comps", &ParticleContainerType::NumRuntimeIntComps,
            "The number of runtime Int components in SoA")

        .def_property_readonly("num_position_components", [](const py::object&){ return AMREX_SPACEDIM; })
        .def_property_readonly("byte_spread", &ParticleContainerType::ByteSpread)

        // compile-time components
        .def("set_soa_compile_time_names", &ParticleContainerType::SetSoACompileTimeNames)

        // runtime components
        .def("add_real_comp", py::overload_cast<int>(&ParticleContainerType::AddRealComp),
             py::arg("communicate")=1,
             "add a new runtime component with type Real"
        )
        .def("add_int_comp", py::overload_cast<int>(&ParticleContainerType::AddIntComp),
             py::arg("communicate")=1,
             "add a new runtime component with type Int"
        )
        .def("add_real_comp", py::overload_cast<std::string const &, int>(&ParticleContainerType::AddRealComp),
             py::arg("name"),
             py::arg("communicate")=1,
             "add a new runtime component with type Real"
        )
        .def("add_int_comp", py::overload_cast<std::string const &, int>(&ParticleContainerType::AddIntComp),
             py::arg("name"),
             py::arg("communicate")=1,
             "add a new runtime component with type Int"
        )

        .def_property_readonly("real_soa_names",
            &ParticleContainerType::GetRealSoANames,
            "Get the names for the Real SoA components"
        )
        .def_property_readonly("int_soa_names",
            &ParticleContainerType::GetIntSoANames,
            "Get the names for the int SoA components"
        )

        .def_property_readonly("communicate_real_comps",
            [](ParticleContainerType const & pc) {
                // skip the flags of legacy AoS components, which come first
                auto const & flags = pc.h_redistribute_real_comp;
                return std::vector<bool>(flags.end() - pc.NumRealComps(), flags.end());
            },
            "Whether redistribute() keeps the values of each Real SoA component, "
            "as given by the communicate argument of add_real_comp()"
        )
        .def_property_readonly("communicate_int_comps",
            [](ParticleContainerType const & pc) {
                // skip the flags of the particle id, cpu and legacy AoS components
                auto const & flags = pc.h_redistribute_int_comp;
                return std::vector<bool>(flags.end() - pc.NumIntComps(), flags.end());
            },
            "Whether redistribute() keeps the values of each int SoA component, "
            "as given by the communicate argument of add_int_comp()"
        )

        .def("has_real_comp",
            &ParticleContainerType::HasRealComp,
            "Check if a container has an ParticleReal component"
        )
        .def("has_int_comp",
            &ParticleContainerType::HasIntComp,
            "Check if a container has an Integer component"
        )

        .def("get_real_comp_index",
            &ParticleContainerType::GetRealCompIndex,
            "Get the ParticleReal SoA index of a component"
        )
        .def("get_int_comp_index",
            &ParticleContainerType::GetIntCompIndex,
            "Get the Integer SoA index of a component"
        )

        .def_property_readonly("finest_level", &ParticleContainerBase::finestLevel)

        // ParticleContainer ( const ParticleContainer &) = delete;
        // ParticleContainer& operator= ( const ParticleContainer & ) = delete;

        // ParticleContainer ( ParticleContainer && ) = default;
        // ParticleContainer& operator= ( ParticleContainer && ) = default;

        .def("Define",
                py::overload_cast<const Geometry&,
                                    const DistributionMapping&,
                                    const BoxArray&>
                (&ParticleContainerType::Define))

        .def("Define",
                py::overload_cast<const Vector<Geometry>&,
                                    const Vector<DistributionMapping>&,
                                    const Vector<BoxArray>&,
                                    const Vector<int>&>
                (&ParticleContainerType::Define))

        .def("Define",
                py::overload_cast<const Vector<Geometry>&,
                                    const Vector<DistributionMapping>&,
                                    const Vector<BoxArray>&,
                                    const Vector<IntVect>&>
                (&ParticleContainerType::Define))

        .def("num_local_tiles_at_level",
            &ParticleContainerType::numLocalTilesAtLevel,
            py::arg("level")
        )

        .def("particle_box_array",
            [](ParticleContainerType const & pc, int const level) {
                if (pc.GetParGDB() == nullptr) {
                    throw std::runtime_error("particle_box_array: the particle container is not defined");
                }
                if (level < 0 || level >= pc.numLevels()) {
                    throw py::index_error("particle_box_array: level " + std::to_string(level) +
                                          " out of range [0, " + std::to_string(pc.numLevels()) + ")");
                }
                // a copy (cheap, reference counted): a regrid may replace the original
                return BoxArray(pc.ParticleBoxArray(level));
            },
            py::arg("level"),
            "A copy of the BoxArray the particles are distributed on at an MR level."
        )
        .def("particle_distribution_map",
            [](ParticleContainerType const & pc, int const level) {
                if (pc.GetParGDB() == nullptr) {
                    throw std::runtime_error("particle_distribution_map: the particle container is not defined");
                }
                if (level < 0 || level >= pc.numLevels()) {
                    throw py::index_error("particle_distribution_map: level " + std::to_string(level) +
                                          " out of range [0, " + std::to_string(pc.numLevels()) + ")");
                }
                // a copy (cheap, reference counted): a regrid may replace the original
                return DistributionMapping(pc.ParticleDistributionMap(level));
            },
            py::arg("level"),
            "A copy of the DistributionMapping of the particle boxes at an MR level."
        )
        .def("geom",
            [](ParticleContainerType const & pc, int const level) {
                if (pc.GetParGDB() == nullptr) {
                    throw std::runtime_error("geom: the particle container is not defined");
                }
                if (level < 0 || level >= pc.numLevels()) {
                    throw py::index_error("geom: level " + std::to_string(level) +
                                          " out of range [0, " + std::to_string(pc.numLevels()) + ")");
                }
                // a copy: a regrid or a moving window may change the original
                return Geometry(pc.Geom(level));
            },
            py::arg("level"),
            "A copy of the Geometry of an MR level."
        )

        .def_static("reserve_particle_ids",
            [](Long n) {
                if (n < 0) {
                    throw py::value_error("reserve_particle_ids: n must be non-negative");
                }
                // NextID() returns the current counter and increments it by one
                Long const first = ParticleType::NextID();
                // ids [first, first + n) must not exceed LastParticleID; written
                // so that it cannot overflow (first >= 1)
                if (n > LongParticleIds::LastParticleID - (first - 1)) {
                    ParticleType::NextID(first);
                    throw py::value_error("reserve_particle_ids: too many particles, "
                                          "the particle id range is exhausted");
                }
                ParticleType::NextID(first + n);
                return first;
            },
            py::arg("n"),
            R"pbdoc(
Reserve ``n`` consecutive particle ids on this MPI rank.

Returns the first id of the reserved range ``[first, first + n)`` and advances
the particle id counter past it. The counter is shared by all containers of
the same particle type that pyAMReX fills on this MPI rank, so ids are unique
per MPI rank and particle type; use the rank number as the ``cpu`` part of
``idcpu`` to make them globally unique.

Application codes can have a second copy of this counter in their own library:
particles that their C++ code creates can then repeat ids that are reserved
here.

The reservation is not atomic with respect to C++ code that creates particles
concurrently on other threads. Once all ids up to the AMReX limit
(``2**39 - 3``) are used, AMReX aborts the program.
)pbdoc"
        )

        .def("reserve_data", &ParticleContainerType::reserveData)
        .def("resize_data", &ParticleContainerType::resizeData)

        // void InitFromAsciiFile (const std::string& file, int extradata,
        //                         const IntVect* Nrep = nullptr);

        // void InitFromBinaryFile (const std::string& file, int extradata);

        // void InitFromBinaryMetaFile
        //     void InitRandom (Long icount, ULong iseed,
        //                  const ParticleInitData& mass,
        //                  bool serialize = false, RealBox bx = RealBox());

        .def("increment", &ParticleContainerType::Increment) // TODO pure SoA
        //.def("IncrementWithTotal", &ParticleContainerType::IncrementWithTotal, py::arg("mf"), py::arg("level"), py::arg("local")=false) // TODO pure SoA
        .def("redistribute",
            static_cast<void (ParticleContainerType::*)(int, int, int, int, bool)>(&ParticleContainerType::Redistribute),
            py::arg("lev_min")=0, py::arg("lev_max")=-1,
            py::arg("nGrow")=0, py::arg("local")=0, py::arg("remove_negative")=true)
        .def("redistribute",
            static_cast<void (ParticleContainerType::*)(int, int, amrex::IntVect, bool, amrex::IntVect, bool)>(&ParticleContainerType::Redistribute),
            py::arg("lev_min")=0, py::arg("lev_max")=-1,
            py::arg_v("nGrow", amrex::IntVect(0), intvect_zero_default), py::arg("local")=false,
            py::arg_v("max_cells_moved", amrex::IntVect(0), intvect_zero_default), py::arg("remove_negative")=true)
        .def("sort_particles_by_cell", &ParticleContainerType::SortParticlesByCell)
        .def("sort_particles_by_bin", &ParticleContainerType::SortParticlesByBin)
        .def("OK", &ParticleContainerType::OK, py::arg("lev_min") = 0, py::arg("lev_max") = -1, py::arg("nGrow")=0)
        .def("print_capacity", &ParticleContainerType::PrintCapacity)
        .def("shrink_t_fit", &ParticleContainerType::ShrinkToFit)
        // Long NumberOfParticlesAtLevel (int level, bool only_valid = true, bool only_local = false) const;
        .def("number_of_particles_at_level", &ParticleContainerType::NumberOfParticlesAtLevel,
            py::arg("level"), py::arg("only_valid")=true, py::arg("only_local")=false)
        // Vector<Long> NumberOfParticlesInGrid  (int level, bool only_valid = true, bool only_local = false) const;
        .def("number_of_particles_in_grid", &ParticleContainerType::NumberOfParticlesInGrid,
            py::arg("level"), py::arg("only_valid")=true, py::arg("only_local")=false)
            // .def("DefineAndReturnParticleTile",
            //     py::overload_cast<int, int, int>
            //     (&ParticleContainerType::DefineAndReturnParticleTile))
                // Long TotalNumberOfParticles (bool only_valid=true, bool only_local=false) const;
        .def("number_of_particles",
            [](ParticleContainerType const & pc, bool only_local){
                return pc.TotalNumberOfParticles(true, only_local);
            },
            py::arg("only_local")=false,
            "Return the number of valid particles on all MPI ranks, unless only_local is specified."
        )
        .def("total_number_of_particles", &ParticleContainerType::TotalNumberOfParticles,
            py::arg("only_valid")=true, py::arg("only_local")=false,
            "Return the number of particles (only valid or including invalid) on all MPI ranks, unless only_local is specified."
        )
        .def_property_readonly("size",
            [](ParticleContainerType const & pc){
                return pc.TotalNumberOfParticles(true, false);
            },
            "Return the number of valid particles on all MPI ranks"
        )
        .def("remove_particles_at_level", &ParticleContainerType::RemoveParticlesAtLevel)
        .def("remove_particles_not_at_finestLevel", &ParticleContainerType::RemoveParticlesNotAtFinestLevel)
        // void CreateVirtualParticles (int level, AoS& virts) const;
        //.def("CreateVirtualParticles", py::overload_cast<int, AoS&>(&ParticleContainerType::CreateVirtualParticles, py::const_),
        //    py::arg("level"), py::arg("virts"))
        //.def("CreateVirtualParticles", py::overload_cast<int, ParticleTileType&>(&ParticleContainerType::CreateVirtualParticles, py::const_),
        //     py::arg("level"), py::arg("virts")) // TODO pure SoA
        //.def("CreateGhostParticles", py::overload_cast<int, int, AoS&>(&ParticleContainerType::CreateGhostParticles, py::const_),
        //     py::arg("level"), py::arg("ngrow"), py::arg("ghosts"))
        //.def("CreateGhostParticles", py::overload_cast<int, int, ParticleTileType&>(&ParticleContainerType::CreateGhostParticles, py::const_),
        //     py::arg("level"), py::arg("ngrow"), py::arg("ghosts")) // TODO pure SoA
        //.def("add_particles_at_level", py::overload_cast<AoS&, int, int>(&ParticleContainerType::AddParticlesAtLevel),
        //    py::arg("particles"), py::arg("level"), py::arg("ngrow")=0)
        .def("add_particles_at_level", py::overload_cast<ParticleTileType&, int, int>(&ParticleContainerType::AddParticlesAtLevel),
            py::arg("particles"), py::arg("level"), py::arg("ngrow")=0)

        .def("clear_particles", &ParticleContainerType::clearParticles)
        // template <class PCType,
        // requires (IsParticleContainer<PCType>::value)
        // void copyParticles (const PCType& other, bool local=false);
        // template <class PCType,
        // requires (IsParticleContainer<PCType>::value)
        // void addParticles (const PCType& other, bool local=false);
        .def("add_particles", py::overload_cast<ParticleContainerType const &, bool>(&ParticleContainerType::template addParticles<ParticleContainerType>),
            py::arg("other"), py::arg("local")=false)
        // template <class F, class PCType,
        // requires ((IsParticleContainer<PCType>::value) && (!std::is_integral_v<F>))
        // void copyParticles (const PCType& other, F&&f, bool local=false);
        // template <class F, class PCType,
        // requires ((IsParticleContainer<PCType>::value) && (!std::is_integral_v<F>))
        // void addParticles (const PCType& other, F&& f, bool local=false);
        // void WriteParticleRealData (void* data, size_t size, std::ostream& os) const;
        // // void ReadParticleRealData (void* data, size_t size, std::istream& is);
        // void Checkpoint (const std::string& dir, const std::string& name,
        //                  const Vector<std::string>& real_comp_names = Vector<std::string>(),
        //                  const Vector<std::string>& int_comp_names = Vector<std::string>()) const
        // void CheckpointPre ();
        // void CheckpointPost ();

        // void Restart (const std::string& dir, const std::string& file);
        .def("restart",
            py::overload_cast<std::string const &, std::string const &>(&ParticleContainerType::Restart),
            py::arg("dir"),
            py::arg("file")
        )

        // void Restart (const std::string& dir, const std::string& file, bool is_checkpoint);
        .def("restart_checkpoint",
            py::overload_cast<std::string const &, std::string const &, bool>(&ParticleContainerType::Restart),
            py::arg("dir"),
            py::arg("file"),
            py::arg("is_checkpoint")
        )

        .def("write_plotfile",
             //py::overload_cast<std::string const &, std::string const &>(&ParticleContainerType::WritePlotFile, py::const_),
             [](ParticleContainerType const & pc, std::string const & dir, std::string const & name){
                return pc.WritePlotFile(dir, name);
             },
             py::arg("dir"), py::arg("name")
        )
        .def("write_plotfile",
             [](ParticleContainerType const & pc, std::string const & dir, std::string const & name,
                Vector<std::string> const & real_comp_names, Vector<std::string> const & int_comp_names){
                return pc.WritePlotFile(dir, name, real_comp_names, int_comp_names);
             },
             py::arg("dir"), py::arg("name"),
             py::arg("real_comp_names"), py::arg("int_comp_names"),
             "Write a particle plotfile, naming the real and integer components.\n"
             "For pure SoA containers, real_comp_names excludes the AMREX_SPACEDIM "
             "position components."
        )
        // void WritePlotFile (const std::string& dir, const std::string& name) const;
        // template <class F>
        // void WritePlotFile (const std::string& dir, const std::string& name, F const& f) const;
        // void WritePlotFile (const std::string& dir, const std::string& name,
        //                 const Vector<std::string>& real_comp_names,
        //                 const Vector<std::string>&  int_comp_names) const;
        // template <class F>
        // void WritePlotFile (const std::string& dir, const std::string& name,
        //                 const Vector<std::string>& real_comp_names,
        //                 const Vector<std::string>&  int_comp_names, F const& f) const;
        // void WritePlotFile (const std::string& dir, const std::string& name,
        //                     const Vector<std::string>& real_comp_names) const;
        // template <class F>
        // void WritePlotFile (const std::string& dir, const std::string& name,
        //                     const Vector<std::string>& real_comp_names, F const& f) const;
        // void WritePlotFile (const std::string& dir,
        //                     const std::string& name,
        //                     const Vector<int>& write_real_comp,
        //                     const Vector<int>& write_int_comp) const;
        // template <class F>
        // void WritePlotFile (const std::string& dir,
        //                     const std::string& name,
        //                     const Vector<int>& write_real_comp,
        //                     const Vector<int>& write_int_comp, F const& f) const;
        // void WritePlotFile (const std::string& dir,
        //                     const std::string& name,
        //                     const Vector<int>& write_real_comp,
        //                     const Vector<int>& write_int_comp,
        //                     const Vector<std::string>& real_comp_names,
        //                     const Vector<std::string>&  int_comp_names) const;
        // template <class F>
        // void WritePlotFile (const std::string& dir,
        //                     const std::string& name,
        //                     const Vector<int>& write_real_comp,
        //                     const Vector<int>& write_int_comp,
        //                     const Vector<std::string>& real_comp_names,
        //                     const Vector<std::string>&  int_comp_names,
        //                     F const& f) const;
        // void WritePlotFilePre ();

        // void WritePlotFilePost ();
        //.def("get_particles", py::overload_cast<>(&ParticleContainerType::GetParticles), py::return_value_policy::reference_internal)
        .def("get_particles", py::overload_cast<int>(&ParticleContainerType::GetParticles), py::return_value_policy::reference_internal, py::arg("level"))
        // define (if needed) and return the particle tile at (level, grid, tile);
        // used to add particles in-place into a known tile, e.g. ImpactX AddNParticles
        .def("define_and_return_particle_tile",
            [](ParticleContainerType& pc, int lev, int grid, int tile)
                -> ParticleTileType& {
                if (pc.GetParGDB() == nullptr) {
                    throw std::runtime_error("define_and_return_particle_tile: "
                                             "the particle container is not defined");
                }
                if (lev < 0 || lev >= pc.numLevels()) {
                    throw py::index_error("define_and_return_particle_tile: level " + std::to_string(lev) +
                                          " out of range [0, " + std::to_string(pc.numLevels()) + ")");
                }
                auto const num_grids = pc.ParticleBoxArray(lev).size();
                if (grid < 0 || grid >= num_grids) {
                    throw py::index_error("define_and_return_particle_tile: grid " + std::to_string(grid) +
                                          " out of range [0, " + std::to_string(num_grids) + ")");
                }
                // a container that was created from an AmrCore before its levels
                // were made (or refined) has no storage for them yet
                if (lev >= static_cast<int>(pc.GetParticles().size())) {
                    pc.resizeData();
                }
                return pc.DefineAndReturnParticleTile(lev, grid, tile);
            },
            py::return_value_policy::reference_internal,
            py::arg("lev"), py::arg("grid"), py::arg("tile"),
            R"pbdoc(
Define, if necessary, and return the particle tile at ``(lev, grid, tile)``.

This is useful when particles are inserted in place into a known AMR tile.
The returned tile is owned by the particle container.
Raises an IndexError if the level or the grid does not exist.
)pbdoc")
        // .def("ParticlesAt", py::overload_cast<int,int,int>(&ParticleContainerType::ParticlesAt),
        //     py::return_value_policy::reference_internal)
        // .def("ParticlesAt", py::overload_cast<int,int,int>(&ParticleContainerType::ParticlesAt,py::const_))
        // .def("ParticlesAt", [](ParticleContainerType& pc, int lev, int grid, int tile) {
        //         return pc.ParticlesAt(lev, grid, tile);
        //     }, py::return_value_policy::reference_internal)
        // const ParticleTileType& ParticlesAt (int lev, int grid, int tile) const
        // { return m_particles[lev].at(std::make_pair(grid, tile)); }"Return the ParticleTile for level "lev", grid "grid" and tile "tile."
        //  *        Const version.
        //  *
        //  *        Here, grid and tile are integers that give the index and LocalTileIndex
        //  *        of the tile you want.
        //  *
        //  *        This is a runtime error if a ParticleTile at "grid" and "tile" has not been
        //  *        created yet.
        //  *
        //  *        The ParticleLevel must already exist, meaning that the "resizeData()"
        //  *        method of this ParticleContainer has been called."
        // ParticleTileType&       ParticlesAt (int lev, int grid, int tile)
        // { return m_particles[lev].at(std::make_pair(grid, tile)); }
        // template <class Iterator>
        // const ParticleTileType& ParticlesAt (int lev, const Iterator& iter) const
        //     { return ParticlesAt(lev, iter.index(), iter.LocalTileIndex()); }
        // template <class Iterator>
        // ParticleTileType&       ParticlesAt (int lev, const Iterator& iter)
        //     { return ParticlesAt(lev, iter.index(), iter.LocalTileIndex()); }
        // .def("DefineAndReturnParticleTile", py::overload_cast<int,int,int>(&ParticleContainerType::DefineAndReturnParticleTile))
        // .def("DefineAndReturnParticleTile", py::overload_cast<int,int,int>(&ParticleContainerType::DefineAndReturnParticleTile, py::const_))
        /*
        .def("DefineAndReturnParticleTile",
            [](ParticleContainerType& pc,
                int lev,
                int grid,
                int tile) {
                return pc.DefineAndReturnParticleTile(lev,grid,tile);
            })
        */
        // ParticleTileType& DefineAndReturnParticleTile (int lev, int grid, int tile)
        // {
        //     m_particles[lev][std::make_pair(grid, tile)].define(NumRuntimeRealComps(), NumRuntimeIntComps());
        //     return ParticlesAt(lev, grid, tile);
        // }
        // template <class Iterator>
        // ParticleTileType& DefineAndReturnParticleTile (int lev, const Iterator& iter)
        // {
        //     auto index = std::make_pair(iter.index(), iter.LocalTileIndex());
        //     m_particles[lev][index].define(NumRuntimeRealComps(), NumRuntimeIntComps());
        //     return ParticlesAt(lev, iter);
        // }
    ;

    py_pc
        .def("init_random", py::overload_cast<Long, ULong, const ParticleInitData&, bool, RealBox>(&ParticleContainerType::InitRandom))
    ;

    // TODO for pure SoA
    // depends on https://github.com/AMReX-Codes/amrex/pull/3280
    if constexpr (!T_ParticleType::is_soa_particle) {
        py_pc
            .def("init_random_per_box", py::overload_cast<Long, ULong, const ParticleInitData&>(&ParticleContainerType::InitRandomPerBox))
            .def("init_one_per_cell", &ParticleContainerType::InitOnePerCell)
        ;
    }

    make_Iterators(py_it, py_it_base);
    make_Iterators(py_const_it, py_const_it_base);

    // simpler particle iterator loops: return types of this particle box
    py_pc
        .def_property_readonly_static("Iterator", [](py::object /* pc */){ return py::type::of<iterator>(); },
            "amrex iterator for particle boxes")
        .def_property_readonly_static("ConstIterator", [](py::object /* pc */){ return py::type::of<const_iterator>(); },
            "amrex constant iterator for particle boxes (read-only)")
    ;
}

/** Create ParticleContainers and Iterators
 */
template <typename T_ParticleType, int T_NArrayReal=0, int T_NArrayInt=0, bool only_polymorphic=false>
void make_ParticleContainer_and_Iterators (py::module &m)
{
    if constexpr (T_ParticleType::is_soa_particle) {
        make_Particle<T_NArrayReal, T_NArrayInt>(m);
        make_StructOfArrays<T_NArrayReal, T_NArrayInt, true, only_polymorphic> (m);
    } else {

        make_Particle<  // particle
            T_ParticleType::NReal,
            T_ParticleType::NInt
        >(m);
        if (T_NArrayReal > 0 || T_NArrayInt > 0) {
            make_Particle<  // superparticle
                T_ParticleType::NReal + T_NArrayReal,
                T_ParticleType::NInt  + T_NArrayInt
            >(m);
        }

        make_ArrayOfStructs<T_ParticleType::NReal, T_ParticleType::NInt, only_polymorphic> (m);
        make_StructOfArrays<T_NArrayReal, T_NArrayInt, false, only_polymorphic> (m);
    }

    make_ParticleTile<T_ParticleType, T_NArrayReal, T_NArrayInt, only_polymorphic> (m);

    make_ParticleInitData<T_ParticleType, T_NArrayReal, T_NArrayInt>(m);

    if constexpr (!only_polymorphic) {
        // first, because used as copy target in methods in containers with other allocators
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                amrex::PinnedArenaAllocator>(m, "pinned");

        // see Src/Base/AMReX_GpuContainers.H
        //   !AMREX_USE_GPU: DefaultAllocator = std::allocator
        //    AMREX_USE_GPU: DefaultAllocator = amrex::ArenaAllocator

        //   work-around for https://github.com/pybind/pybind11/pull/4581
        //make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
        //                                     std::allocator>(m, "std");            // CPU DefaultAllocator
        //make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
        //                                     amrex::ArenaAllocator>(m, "arena");   // GPU DefaultAllocator
#ifdef AMREX_USE_GPU
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                             std::allocator>(m, "std");
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                             amrex::DefaultAllocator>(m, "default");   // amrex::ArenaAllocator
#else
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                amrex::DefaultAllocator>(m, "default");   // std::allocator
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                amrex::ArenaAllocator>(m, "arena");
#endif
        //   end work-around
#ifdef AMREX_USE_GPU
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                             amrex::DeviceArenaAllocator>(m, "device");
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                             amrex::ManagedArenaAllocator>(m, "managed");
        make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                             amrex::AsyncArenaAllocator>(m, "async");
#endif
    }  // if (!only_polymorphic)

    make_ParticleContainer_and_Iterators<T_ParticleType, T_NArrayReal, T_NArrayInt,
                                         amrex::PolymorphicArenaAllocator>(m, "polymorphic");
}
