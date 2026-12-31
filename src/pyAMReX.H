/* Copyright 2021-2023 The AMReX Community
 *
 * This header is used to centrally define classes that shall not violate the
 * C++ one-definition-rule (ODR) for various Python translation units.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#pragma once

#include <cstdio>  // nanobind 3.1.0 misses this include

#include <nanobind/nanobind.h>
#include <nanobind/make_iterator.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/bind_vector.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/list.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <AMReX_Config.H>
//include <AMReX.H>

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace pyAMReX
{
    /** Array interface type string of T: byte order, kind and size, e.g., "<u8"
     *
     * NumPy resolves such a string to its canonical scalar type on any C data
     * model (LP32, ILP32, LLP64, LP64). In contrast, PEP 3118 characters are no
     * type strings: they fail for complex numbers and can select an alias of
     * equal size that others do not handle, e.g., numpy.ulonglong instead of
     * numpy.uint64 on LP64 or numpy.uintc instead of numpy.uint32 on ILP32 and
     * LLP64.
     *
     * https://numpy.org/doc/stable/reference/arrays.interface.html
     */
    template <typename T>
    std::string array_typestr ()
    {
        using U = std::remove_cv_t<T>;
        constexpr bool is_complex = nb::detail::is_complex_v<U>;
        static_assert(is_complex || std::is_arithmetic_v<U>, "Unsupported array element type");

        constexpr char order = sizeof(U) == 1 ? '|' :
            (std::endian::native == std::endian::little ? '<' : '>');
        constexpr char kind = is_complex ? 'c' :
            std::is_same_v<U, bool> ? 'b' :
            std::is_floating_point_v<U> ? 'f' :
            std::is_signed_v<U> ? 'i' : 'u';
        return std::string{order, kind} + std::to_string(sizeof(U));
    }

    /** Any Python object, but documented as an array-like of type T
     *
     * For functions that need the object that the caller passed and not only the
     * array that NumPy makes of it. Signatures and type stubs show the element
     * type, instead of a plain object.
     */
    template <typename T>
    class array_like : public nb::object
    {
    public:
        // conversion to an array decides what is valid
        static bool check_ (nb::handle h) { return h.is_valid(); }

        static constexpr auto Name =
            nb::detail::const_name("typing.Annotated[numpy.typing.ArrayLike, numpy.") +
            nb::detail::const_name<std::is_same_v<std::remove_cv_t<T>, long double>>(
                nb::detail::const_name("longdouble"),
                nb::detail::dtype_traits<std::remove_cv_t<T>>::name) +
            nb::detail::const_name("]");

        array_like (nb::handle h, nb::detail::borrow_t) : nb::object(h, nb::detail::borrow_t{}) {}
        array_like (nb::handle h, nb::detail::steal_t) : nb::object(h, nb::detail::steal_t{}) {}
    };

    /** The array of type T in host memory that NumPy makes of a Python object
     *
     * NumPy returns the object itself, a view of its memory or a converted copy.
     * If it cannot do either, e.g., for an array in GPU memory, then the error of
     * the object is raised.
     *
     * In contrast to nb::ndarray, this accepts strides that are not whole
     * elements and can tell if NumPy had to make a copy.
     */
    template <typename T>
    class HostArray
    {
    public:
        nb::object array;                  //!< the numpy.ndarray
        std::vector<nb::ssize_t> shape;    //!< number of elements per axis
        std::vector<nb::ssize_t> strides;  //!< in bytes
        nb::ssize_t size = 1;              //!< number of elements

        /** Create the array
         *
         * @param src object to access or convert
         * @param aligned make a copy if the memory is not aligned for T: accessing
         *                it through a T* is undefined behavior
         */
        explicit HostArray (nb::handle src, bool aligned = true)
        {
            array = nb::module_::import_("numpy").attr("asarray")(src, array_typestr<T>());
            if (aligned && !flag("aligned"))
                array = array.attr("copy")();

            shape = nb::cast<std::vector<nb::ssize_t>>(array.attr("shape"));
            strides = nb::cast<std::vector<nb::ssize_t>>(array.attr("strides"));
            for (auto const extent : shape) { size *= extent; }
            m_data = nb::cast<std::uintptr_t>(array.attr("__array_interface__")["data"][0]);
        }

        /** A flag of numpy.ndarray.flags */
        bool flag (char const * name) const
        {
            return nb::cast<bool>(array.attr("flags").attr(name));
        }

        /** Whether nothing but this variable refers to the memory of the array
         *
         * True for the array that NumPy creates if it needs to convert a source, e.g.,
         * a list or an array of another type. Writes to it do not reach the source.
         *
         * This is best effort: it relies on CPython reference counts and misses a
         * temporary that an __array__ method wraps in a view or subclass.
         */
        bool is_temporary () const
        {
            if (!flag("owndata")) { return false; }

            // Py_REFCNT is not part of the stable ABI of Python 3.12. The count that
            // sys.getrefcount returns can include references of the call itself, so
            // compare to a new object that only has one reference.
            auto const getrefcount = nb::module_::import_("sys").attr("getrefcount");
            nb::object const one_reference = nb::list();
            return nb::cast<nb::ssize_t>(getrefcount(array)) ==
                   nb::cast<nb::ssize_t>(getrefcount(one_reference));
        }

        T * data () const { return reinterpret_cast<T *>(m_data); }

        /** Address of an element, with respect to the strides, also if it is not aligned */
        template <typename... Index>
        void * address (Index... index) const
        {
            std::size_t axis = 0;
            nb::ssize_t offset = 0;
            ((offset += static_cast<nb::ssize_t>(index) * strides[axis++]), ...);
            return reinterpret_cast<void *>(m_data + offset);
        }

        /** Pointer to an element of an aligned array, with respect to the strides */
        template <typename... Index>
        T * ptr (Index... index) const { return static_cast<T *>(address(index...)); }

    private:
        std::uintptr_t m_data = 0;
    };
}
