/* Copyright 2026 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"

#include <AMReX_Array4.H>
#include <AMReX_BaseFab.H>
#include <AMReX_IndexType.H>

#include <algorithm>
#include <array>
#include <new>
#include <string>


namespace pyAMReX
{
    /** Raise if a BaseFab, or a class that derives from it, cannot be a view of an Array4
     *
     * A BaseFab has no strides, it only takes the pointer and the extents of the
     * Array4 and assumes contiguous memory. In 1D and 2D, it also has no k (and j)
     * axis. This raises if it does not have the same extents or does not reach the
     * same elements, e.g., for the Array4 of a sliced NumPy array.
     *
     * @param a4 view to take the memory from
     */
    template <typename T>
    void
    check_fab_view (amrex::Array4<T> const & a4)
    {
        using amrex::Long;

        // Do not use size(): it is zero without memory, whatever the extents are.
        std::array<Long, 4> extents{};
        for (int d = 0; d < 4; ++d) {
            extents[d] = static_cast<Long>(a4.end[d]) - a4.begin[d];
        }

        // a default-constructed Array4 ends before it begins, along all axes
        if (std::all_of(extents.begin(), extents.end(), [](Long extent) { return extent < 0; }))
            return;

        // The fab takes over the extents of the axes that its box has. The others
        // have one element there, also if the Array4 is empty.
        for (int d = AMREX_SPACEDIM; d < 3; ++d) {
            if (extents[d] != 1)
                throw nb::value_error(("A BaseFab or FArrayBox cannot represent the extents of this "
                    "Array4 in " + std::to_string(AMREX_SPACEDIM) + "D: every further axis needs "
                    "exactly one element.").c_str());
        }

        if (std::any_of(extents.begin(), extents.end(), [](Long extent) { return extent == 0; }))
            return;

        // Compare to the strides that the fab uses. The stride of an axis with a single
        // element is never used. Do not get them from const_array() of the fab: in GPU builds,
        // it can assert that they fit into 32 bit, which is only sure if the strides match.
        Long const jstride = extents[0];
        Long const kstride = jstride * extents[1];
        Long const nstride = kstride * extents[2];
        if ((extents[1] > 1 && a4.template get_stride<1>() != jstride) ||
            (extents[2] > 1 && a4.template get_stride<2>() != kstride) ||
            (extents[3] > 1 && a4.template get_stride<3>() != nstride))
            throw nb::value_error("The memory of this Array4 is not contiguous, but a BaseFab or "
                "FArrayBox cannot represent strides. Copy the source of the Array4 first, e.g., "
                "with numpy.array(source, order='C').");
    }

    /** Construct a BaseFab, or a class that derives from it, as a non-owning view of an Array4
     *
     * Raises if it cannot represent the Array4, see check_fab_view.
     *
     * @tparam T_Fab type to construct, e.g., amrex::FArrayBox
     * @param self memory for the new fab
     * @param a4 view to take the memory from
     * @param t index type of the box of the fab
     */
    template <typename T_Fab, typename T>
    void
    construct_fab (T_Fab * self, amrex::Array4<T> const & a4, amrex::IndexType t = amrex::IndexType::TheCellType())
    {
        check_fab_view(a4);
        new (self) T_Fab(a4, t);
    }
}
