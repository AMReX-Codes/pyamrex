/* Copyright 2026 The AMReX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include "pyAMReX.H"

#include <cstddef>
#include <string>


namespace pyAMReX
{
    /** Index of an element in a container for an index from Python
     *
     * As in Python, negative indices count from the end. This raises an IndexError if
     * there is no such element, which is also how Python finds the end of a container
     * that it iterates over with __getitem__.
     *
     * @param index index from Python
     * @param size number of elements in the container
     * @param name of the container, for errors
     */
    inline std::size_t
    checked_index (std::ptrdiff_t index, std::size_t size, char const * name)
    {
        auto const signed_size = static_cast<std::ptrdiff_t>(size);
        if (index < 0) {
            index += signed_size;
        }
        if (index < 0 || index >= signed_size) {
            throw py::index_error(std::string(name) + " index out of range");
        }
        return static_cast<std::size_t>(index);
    }
}
