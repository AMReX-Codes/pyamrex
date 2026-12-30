/* Copyright 2026 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"

#include <AMReX_Array4.H>
#include <AMReX_BaseFab.H>

#include <memory>


namespace pyAMReX
{
    /** Create a BaseFab, or a class that derives from it, as a non-owning view of an Array4
     *
     * A BaseFab has no strides, it only takes the pointer and the extents of the
     * Array4 and assumes contiguous memory. This raises if that does not reach the
     * same elements, e.g., for the Array4 of a sliced NumPy array.
     *
     * @tparam T_Fab type to create, e.g., amrex::FArrayBox
     * @param a4 view to take the memory from
     * @param args further constructor arguments, e.g., an amrex::IndexType
     */
    template <typename T_Fab, typename T, typename... Args>
    std::unique_ptr<T_Fab>
    make_fab (amrex::Array4<T> const & a4, Args const &... args)
    {
        auto fab = std::make_unique<T_Fab>(a4, args...);

        // compare to the strides that the new fab uses; the stride of an axis
        // with a single element is never used
        auto const f4 = fab->const_array();
        auto const uses_stride = [&f4](int d) { return f4.end[d] - f4.begin[d] > 1; };
        if (f4.size() > 0 && (
            (uses_stride(1) && a4.template get_stride<1>() != f4.template get_stride<1>()) ||
            (uses_stride(2) && a4.template get_stride<2>() != f4.template get_stride<2>()) ||
            (uses_stride(3) && a4.template get_stride<3>() != f4.template get_stride<3>())))
            throw py::value_error("The memory of this Array4 is not contiguous, but a BaseFab or "
                "FArrayBox cannot represent strides. Copy the source of the Array4 first, e.g., "
                "with numpy.array(source, order='C').");

        return fab;
    }
}
