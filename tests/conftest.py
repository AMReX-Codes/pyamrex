# -*- coding: utf-8 -*-

import itertools
import os
import platform
import sys

import numpy as np
import pytest

try:
    import amrex.space3d as amr
except ImportError:
    try:
        import amrex.space2d as amr
    except ImportError:
        try:
            import amrex.space1d as amr
        except ImportError:
            raise ImportError("AMReX: No 1D, 2D or 3D module found!")

# Import calls MPI_Initialize, if not called already
if amr.Config.have_mpi:
    from mpi4py import MPI  # noqa

# base path for input files
basepath = os.getcwd()


@pytest.fixture(scope="function")
def make_real_array4():
    """Create an Array4 of ones matching the compiled amrex::Real precision."""

    def make(shape):
        if amr.Config.precision == "SINGLE":
            return amr.Array4_float(np.ones(shape, dtype=np.float32))
        else:
            return amr.Array4_double(np.ones(shape, dtype=np.float64))

    return make


@pytest.fixture(scope="function")
def assert_keeps_python_alive():
    """Assert that a pybind11 object keeps its Python owner alive."""
    if platform.python_implementation() != "CPython":
        pytest.skip("sys.getrefcount-based lifetime checks are CPython-specific")

    def check(owner, make_view):
        before = sys.getrefcount(owner)
        view = make_view()
        assert sys.getrefcount(owner) > before
        return view

    return check


@pytest.fixture(scope="session")
def dlpack_writeable():
    """Whether np.from_dlpack returns writeable views, as of NumPy 2.2.5

    Older versions mark all views as read-only.
    """
    return np.lib.NumpyVersion(np.__version__) >= "2.2.5"


@pytest.fixture(scope="session")
def from_dlpack():
    """np.from_dlpack with the device and copy arguments of NumPy 2.1

    For older versions, this passes these requests to x.__dlpack__ itself.
    """
    if np.lib.NumpyVersion(np.__version__) >= "2.1.0":
        return np.from_dlpack

    class Request:
        def __init__(self, x, request):
            self._x = x
            self._request = request

        def __dlpack__(self, **kwargs):
            return self._x.__dlpack__(**kwargs, **self._request)

        def __dlpack_device__(self):
            return self._request.get("dl_device", self._x.__dlpack_device__())

    def from_dlpack(x, *, device=None, copy=None):
        request = {"copy": copy}
        if device is not None:
            assert device == "cpu"
            request["dl_device"] = (int(amr.DLDeviceType.kDLCPU), 0)
        return np.from_dlpack(Request(x, request))

    return from_dlpack


@pytest.fixture(autouse=True, scope="function")
def amrex_init(tmpdir):
    with tmpdir.as_cwd():
        amr.initialize(
            [
                # print AMReX status messages
                # consider also 0 (silent) and 2 (FabArray and TileArray/FB/Copy/FillPatch/CrsFineCache usage)
                "amrex.verbose=1",
                # disable verbose profiler plots at the end of each test
                "tiny_profiler.enabled=0",
                # throw exceptions and create core dumps instead of
                # AMReX backtrace files: allows to attach to
                # debuggers
                "amrex.throw_exception=1",
                "amrex.signal_handling=0",
                # abort GPU runs if out-of-memory instead of swapping to host RAM
                # "abort_on_out_of_gpu_memory=1",
                # avoid managed memory unless explicitly used
                "amrex.the_arena_is_managed=0",
                # allocate GPU memory on-demand instead of pre-allocating 3/4th
                # to enable parallel test runs on the same GPU
                # https://amrex-codes.github.io/amrex/docs_html/RuntimeParameters.html?highlight=arena#memory
                "amrex.the_arena_init_size=0",
            ]
        )
        yield
        amr.finalize()


@pytest.fixture(scope="function")
def std_real_box():
    """Standard RealBox for common problem domains"""
    rb = amr.RealBox(0, 0, 0, 1.0, 1.0, 1.0)
    return rb


@pytest.fixture(scope="function")
def std_box():
    """Standard Box for tests"""
    bx = amr.Box(amr.IntVect(0, 0, 0), amr.IntVect(63, 63, 63))
    return bx


@pytest.fixture(scope="function")
def std_geometry(std_box, std_real_box):
    """Standard Geometry"""
    coord = 1  # RZ
    periodicity = [0, 0, 1]
    gm = amr.Geometry(std_box, std_real_box, coord, periodicity)
    return gm


@pytest.fixture(scope="function")
def boxarr(std_box):
    """BoxArray for MultiFab creation"""
    ba = amr.BoxArray(std_box)
    ba.max_size(32)
    return ba


@pytest.fixture(scope="function")
def distmap(boxarr):
    """DistributionMapping for MultiFab creation"""
    dm = amr.DistributionMapping(boxarr)
    return dm


@pytest.fixture(scope="function", params=list(itertools.product([1, 3], [0, 1])))
def mfab(boxarr, distmap, request):
    """MultiFab that is either managed or device:
    The MultiFab object itself is not a fixture because we want to avoid caching
    it between amr.initialize/finalize calls of various tests.
    https://github.com/pytest-dev/pytest/discussions/10387
    https://github.com/pytest-dev/pytest/issues/5642#issuecomment-1279612764
    """

    class MfabContextManager:
        def __enter__(self):
            num_components = request.param[0]
            num_ghost = request.param[1]
            self.mfab = amr.MultiFab(boxarr, distmap, num_components, num_ghost)
            self.mfab.set_val(0.0, 0, num_components)
            return self.mfab

        def __exit__(self, exc_type, exc_value, traceback):
            self.mfab.clear()
            del self.mfab

    with MfabContextManager() as mfab:
        yield mfab


@pytest.fixture(scope="function", params=list(itertools.product([1, 3], [0, 1])))
def mfab_device(boxarr, distmap, request):
    """MultiFab that resides purely on the device:
    The MultiFab object itself is not a fixture because we want to avoid caching
    it between amr.initialize/finalize calls of various tests.
    https://github.com/pytest-dev/pytest/discussions/10387
    https://github.com/pytest-dev/pytest/issues/5642#issuecomment-1279612764
    """

    class MfabDeviceContextManager:
        def __enter__(self):
            num_components = request.param[0]
            num_ghost = request.param[1]
            self.mfab = amr.MultiFab(
                boxarr,
                distmap,
                num_components,
                num_ghost,
                amr.MFInfo().set_arena(amr.The_Device_Arena()),
            )
            self.mfab.set_val(0.0, 0, num_components)
            return self.mfab

        def __exit__(self, exc_type, exc_value, traceback):
            self.mfab.clear()
            del self.mfab

    with MfabDeviceContextManager() as mfab:
        yield mfab


@pytest.fixture(scope="function", params=list(itertools.product([1, 3], [0, 1])))
def imfab(boxarr, distmap, request):
    class iMfabContextManager:
        def __enter__(self):
            num_components = request.param[0]
            num_ghost = request.param[1]
            self.imfab = amr.iMultiFab(boxarr, distmap, num_components, num_ghost)
            self.imfab.set_val(0, 0, num_components)
            return self.imfab

        def __exit__(self, exc_type, exc_value, traceback):
            self.imfab.clear()
            del self.imfab

    with iMfabContextManager() as imfab:
        yield imfab


@pytest.fixture(scope="function", params=list(itertools.product([1, 3], [0, 1])))
def imfab_device(boxarr, distmap, request):
    class iMfabDeviceContextManager:
        def __enter__(self):
            num_components = request.param[0]
            num_ghost = request.param[1]
            self.imfab = amr.iMultiFab(
                boxarr,
                distmap,
                num_components,
                num_ghost,
                amr.MFInfo().set_arena(amr.The_Device_Arena()),
            )
            self.imfab.set_val(0, 0, num_components)
            return self.imfab

        def __exit__(self, exc_type, exc_value, traceback):
            self.imfab.clear()
            del self.imfab

    with iMfabDeviceContextManager() as imfab:
        yield imfab
