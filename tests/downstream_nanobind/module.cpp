#include <nanobind/nanobind.h>

#include <AMReX_IntVect.H>

namespace nb = nanobind;

amrex::IntVect const& identity (amrex::IntVect const& value)
{
    return value;
}

NB_MODULE(pyamrex_downstream, m)
{
    // make sure AMReX types are known: nanobind shares them only between modules that were
    // built with the same Python ABI, a compatible nanobind version and C++ standard library
    nb::module_::import_("amrex.space3d");
    if (!nb::type<amrex::IntVect>().is_valid()) {
        throw nb::import_error("The installed pyAMReX was built with an incompatible Python ABI, "
                               "version of nanobind or C++ standard library.");
    }

    m.def("identity", &identity, nb::rv_policy::reference,
          "Return a borrowed pyAMReX IntVect reference.");
}
