/* Copyright 2026 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"

#include <cstddef>
#include <cstdint>


namespace pyAMReX
{
    /** Prepare the description of an array for NumPy's __array_interface__
     *
     * NumPy before 2.4 does not support null pointers here, not even for arrays
     * without elements, and raises unrelated errors. Thus, empty arrays show another
     * valid address, which is never accessed.
     *
     * Do not use this for the __cuda_array_interface__, where empty arrays use 0.
     *
     * @param d description of the array with "data" and "shape"
     * @return the description, raises a ValueError for elements without memory
     */
    inline py::dict
    numpy_array_interface (py::dict d)
    {
        auto const data = py::cast<py::tuple>(d["data"]);
        if (py::cast<std::intptr_t>(data[0]) != 0) { return d; }

        bool is_empty = false;
        for (auto const & extent : py::cast<py::tuple>(d["shape"])) {
            if (py::cast<py::ssize_t>(extent) == 0) { is_empty = true; }
        }
        if (!is_empty) {
            throw py::value_error("This object has no memory to access, e.g., because its fab is "
                "not allocated.");
        }

        alignas(std::max_align_t) static std::byte const placeholder {};
        d["data"] = py::make_tuple(reinterpret_cast<std::intptr_t>(&placeholder), data[1]);
        return d;
    }
}
