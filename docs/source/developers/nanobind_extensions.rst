.. _developers-nanobind-extensions:

Downstream Nanobind Extensions
==============================

pyAMReX 27.01 changes its native binding ABI from pybind11 to nanobind 3.1.
The public Python package names and the historical private extension basenames
are unchanged, but downstream native extensions must rebuild and migrate their
bindings in the same release cycle.

Type sharing
------------

pyAMReX uses nanobind's default/global type domain. A separately built
nanobind extension can therefore accept registered AMReX types and return
borrowed references to them. Do not set ``NB_DOMAIN`` in an extension that
needs to exchange pyAMReX objects: a private domain deliberately creates an
independent type registry.

The minimum supported nanobind version is recorded in ``dependencies.json``.
Downstream projects should use a compatible nanobind release and link their
extension against the matching dimensional ``AMReX::amrex_*d`` target found
through the installed pyAMReX package. The executable contract is the project
in ``tests/downstream_nanobind``.

Python ABI
----------

By default, pyAMReX uses the stable Python ABI: one build works with Python 3.12
and all newer versions (``pyAMReX_PYTHON_ABI=STABLE``). It is not available for
free-threaded Python and WebAssembly, where pyAMReX is built for exactly one Python
version (``pyAMReX_PYTHON_ABI=VERSION``).

nanobind does not share types between modules of these two kinds. Extensions need to
use the same one as pyAMReX: ``find_package(pyAMReX)`` sets the CMake variable
``pyAMReX_PYTHON_ABI``. If it is ``STABLE``, find the Python component
``Development.SABIModule`` and pass ``STABLE_ABI`` to ``nanobind_add_module``.

Import pyAMReX first in your ``NB_MODULE`` and check that nanobind knows its types, as in
``tests/downstream_nanobind/module.cpp``. Otherwise, nanobind can abort Python for
incompatible builds, instead of raising an ``ImportError``.

pybind11 interoperability
-------------------------

pybind11 and nanobind do not share registered C++ type metadata. A pybind11
extension cannot directly accept a pyAMReX object after this ABI transition,
even when both bindings name the same C++ type. Such extensions must migrate
to nanobind, use the default domain, and rebuild. Process-independent exchange
formats such as NumPy arrays remain an alternative boundary when coordinated
migration is not possible.

The first nanobind-based pyAMReX release is consequently a native ABI
transition, despite preserving its Python API.

Argument conversion
-------------------

nanobind converts Python arguments more strictly than pybind11: ``bool``
parameters accept only ``True`` and ``False``. Convert other values, such as
``1`` or ``numpy.bool_``, with ``bool(...)`` first.

``nb::ndarray<nb::numpy, ...>`` parameters also accept arrays in GPU memory, such
as CuPy arrays. Add ``nb::device::cpu`` for functions that access the data on the
host, so that other arrays raise a ``TypeError``.

References in C++ bindings
--------------------------

For a function that returns ``T&``, nanobind returns a copy by default, also if
a Python object for this instance already exists. Pass
``nb::rv_policy::none`` for functions that return ``*this``, e.g., to chain
calls, and ``nb::rv_policy::reference_internal`` for functions that return a
member. Arguments of Python callbacks are copied, too: use a pointer, such as
``std::function<void(T*)>``, if the callback modifies its argument.
