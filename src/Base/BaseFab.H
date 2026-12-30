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
#include <string>


namespace pyAMReX
{
    /** Create a BaseFab, or a class that derives from it, as a non-owning view of an Array4
     *
     * A BaseFab has no strides, it only takes the pointer and the extents of the
     * Array4 and assumes contiguous memory. In 1D and 2D, it also has no k (and j)
     * axis. This raises if it does not reach the same elements, e.g., for the
     * Array4 of a sliced NumPy array.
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
        auto const f4 = fab->const_array();

        // An axis that the box of the fab does not have has one element there.
        // Do not use size(): it is zero without memory, whatever the extents are.
        bool same_extents = true, a4_empty = false, f4_empty = false;
        for (int d = 0; d < 4; ++d) {
            auto const a4_extent = a4.end[d] - a4.begin[d];
            auto const f4_extent = f4.end[d] - f4.begin[d];
            same_extents = same_extents && a4_extent == f4_extent;
            a4_empty = a4_empty || a4_extent <= 0;
            f4_empty = f4_empty || f4_extent <= 0;
        }
        if (a4_empty && f4_empty) { return fab; }
        if (!same_extents)
            throw py::value_error("A BaseFab or FArrayBox cannot represent the extents of this Array4 "
                "in " + std::to_string(AMREX_SPACEDIM) + "D: every further axis needs exactly one "
                "element.");

        // compare to the strides that the new fab uses; the stride of an axis
        // with a single element is never used
        auto const uses_stride = [&f4](int d) { return f4.end[d] - f4.begin[d] > 1; };
        if ((uses_stride(1) && a4.template get_stride<1>() != f4.template get_stride<1>()) ||
            (uses_stride(2) && a4.template get_stride<2>() != f4.template get_stride<2>()) ||
            (uses_stride(3) && a4.template get_stride<3>() != f4.template get_stride<3>()))
            throw py::value_error("The memory of this Array4 is not contiguous, but a BaseFab or "
                "FArrayBox cannot represent strides. Copy the source of the Array4 first, e.g., "
                "with numpy.array(source, order='C').");

        return fab;
    }
}
