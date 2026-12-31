# -*- coding: utf-8 -*-

import subprocess
import sys
import textwrap
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import numpy as np
import pytest

import amrex.space3d as amr


def test_basefab():
    bf = amr.BaseFab_Real()  # noqa


def test_basefab_bounds():
    """All directions, as for a Box"""
    box = amr.Box((-1, 2, 3), (4, 5, 6))
    for fab in (
        amr.BaseFab_Real(box, 1, amr.The_Arena()),
        amr.FArrayBox(box, 1, amr.The_Arena()),
    ):
        assert fab.lo_vect() == fab.small_end() == box.lo_vect == amr.IntVect(-1, 2, 3)
        assert fab.hi_vect() == fab.big_end() == box.hi_vect == amr.IntVect(4, 5, 6)


def test_basefab_to_host():
    box = amr.Box((0, 0, 0), (127, 127, 127))
    bf = amr.BaseFab_Real(box, 2, amr.The_Arena())

    host_bf = bf.to_host()
    x1 = np.array(host_bf, copy=False)
    x2 = np.array(host_bf.array(), copy=False)

    np.testing.assert_allclose(x1, x2)


def test_basefab_to_host_values():
    """Copies all components, also from host memory that AMReX does not own"""
    single = amr.Config.precision == "SINGLE"
    Array4 = amr.Array4_float if single else amr.Array4_double
    x = np.arange(24, dtype=np.float32 if single else np.float64).reshape(2, 3, 4)
    pinned = amr.BaseFab_Real(amr.Box((-1, 0, 0), (2, 2, 1)), 3, amr.The_Pinned_Arena())
    view = np.array(pinned, copy=False)
    view[...] = np.arange(view.size).reshape(view.shape)

    for fab, expected in (
        (amr.BaseFab_Real(Array4(x)), x[np.newaxis]),
        (amr.FArrayBox(Array4(x)), x[np.newaxis]),
        (pinned, view),
    ):
        copy = fab.to_host()
        assert copy.box().small_end == fab.box().small_end
        assert copy.box().big_end == fab.box().big_end
        actual = np.array(copy, copy=False)
        np.testing.assert_array_equal(actual, expected)
        assert not np.shares_memory(actual, expected)


def test_fab_to_host_no_memory():
    """Raises if there are elements, but no memory for them"""
    box = amr.Box((0, 0, 0), (3, 2, 1))
    unallocated = amr.FArrayBox(box, 2, False, False, None)
    cleared = amr.BaseFab_Real(box, 2, amr.The_Arena())
    cleared.clear()
    for fab in (unallocated, cleared):
        assert not fab.is_allocated()
        with pytest.raises(ValueError, match="no memory"):
            fab.to_host()
        with pytest.raises(BufferError, match="no memory"):
            np.from_dlpack(fab)
        with pytest.raises(ValueError, match="no memory"):
            np.array(fab, copy=False)

    # no elements
    for fab in (amr.BaseFab_Real(), amr.FArrayBox()):
        assert not fab.to_host().is_allocated()
        assert np.array(fab, copy=False).size == 0


@pytest.mark.parametrize("fab_type", [amr.BaseFab_Real, amr.FArrayBox])
def test_fab_rejects_number_as_pointer(fab_type):
    """A number is not the address of memory"""
    box = amr.Box((0, 0, 0), (3, 2, 1))
    for number in (3.0, 3, np.float64(3.0), np.float32(3.0)):
        with pytest.raises(TypeError):
            fab_type(box, 1, number)


def test_basefab_array4_constructor_keeps_array4_alive(
    assert_keeps_python_alive, make_real_array4
):
    arr = make_real_array4((2, 3, 4))

    assert_keeps_python_alive(arr, lambda: amr.BaseFab_Real(arr))
    assert_keeps_python_alive(
        arr, lambda: amr.BaseFab_Real(arr, amr.IndexType.cell_type())
    )


@pytest.mark.parametrize("fab_type", [amr.BaseFab_Real, amr.FArrayBox])
def test_fab_array4_strides(fab_type):
    """A BaseFab has no strides, so it cannot view a strided Array4"""
    single = amr.Config.precision == "SINGLE"
    Array4 = amr.Array4_float if single else amr.Array4_double
    Array4_const = amr.Array4_float_const if single else amr.Array4_double_const
    index_type = amr.IndexType.cell_type()
    x = np.arange(24, dtype=np.float32 if single else np.float64).reshape(2, 3, 4)

    # gaps between rows or planes, or reversed
    for src in (x[:, ::2, :], x[:, :, :3], x[:, :2, :], x[:, ::-1, :], x[::-1]):
        for arr in (Array4(src), Array4_const(src)):
            with pytest.raises(ValueError, match="contiguous"):
                fab_type(arr)
            with pytest.raises(ValueError, match="contiguous"):
                fab_type(arr, index_type)

    # contiguous, besides strides that are never used
    for src in (x, x[1:], x[:1, 1:, :], x[:1, :1, 1:3], x[1:, 2:, :]):
        for arr in (Array4(src), Array4_const(src)):
            for fab in (fab_type(arr), fab_type(arr, index_type)):
                view = np.array(fab, copy=False)
                assert np.shares_memory(view, x)
                np.testing.assert_array_equal(view[0], src)

    # a range of components
    mem = amr.BaseFab_Real(amr.Box((0, 0, 0), (3, 2, 1)), 3, amr.The_Pinned_Arena())
    view = np.array(mem, copy=False)
    view[...] = np.arange(view.size).reshape(view.shape)
    fab = fab_type(Array4(mem.array(), 1, 2))
    np.testing.assert_array_equal(np.array(fab, copy=False), view[1:])

    # no elements
    for arr in (Array4(), Array4(x[:0]), Array4(x[:, :0]), Array4(x[:, :, :0])):
        assert np.array(fab_type(arr), copy=False).size == 0


@pytest.mark.skipif(sys.maxsize < 2**32, reason="Requires 64-bit addressing")
@pytest.mark.parametrize("fab_type", [amr.BaseFab_Real, amr.FArrayBox])
@pytest.mark.parametrize("nz", [1, 2])
def test_fab_array4_repeated_elements(fab_type, nz):
    """Raises for a small source that looks like more than 2**31 elements

    AMReX uses 32-bit indices in GPU builds, unless AMReX_ARRAY4_64BIT_INDEX is ON.
    """
    single = amr.Config.precision == "SINGLE"
    Array4_const = amr.Array4_float_const if single else amr.Array4_double_const
    row = np.ones(50000, dtype=np.float32 if single else np.float64)

    arr = Array4_const(np.broadcast_to(row, (nz, 50000, 50000)))
    with pytest.raises(ValueError, match="contiguous"):
        fab_type(arr)
    with pytest.raises(ValueError, match="contiguous"):
        fab_type(arr, amr.IndexType.cell_type())


@pytest.mark.parametrize("dim", [1, 2])
def test_fab_array4_extents(dim):
    """A 1D or 2D fab cannot view an Array4 with more elements along k (and j)

    Run in a subprocess, because this one already uses the 3D module.
    """
    space = Path(amr.__file__).parent.parent / f"space{dim}d"
    if not any(
        (space / f"amrex_{dim}d_pybind{s}").exists() for s in EXTENSION_SUFFIXES
    ):
        pytest.skip(f"pyAMReX was built without {dim}D")

    code = f"""
        import numpy as np
        import amrex.space{dim}d as amr

        single = amr.Config.precision == "SINGLE"
        Array4 = amr.Array4_float if single else amr.Array4_double
        dtype = np.float32 if single else np.float64

        for fab_type in (amr.BaseFab_Real, amr.FArrayBox):
            # dropped elements, elements that do not exist, or no elements but other extents
            shapes = [(2, 3, 4), (2, 1, 4), (0, 3, 4), (0, 1, 4), (2, 0, 4), (2, 3, 0)]
            if {dim} == 1:
                shapes += [(1, 3, 4), (1, 0, 4), (1, 3, 0)]
            for shape in shapes:
                arr = Array4(np.ones(shape, dtype))
                for args in ((arr,), (arr, amr.IndexType.cell_type())):
                    try:
                        fab_type(*args)
                    except ValueError as e:
                        assert "extents" in str(e), e
                    else:
                        raise AssertionError(f"no error for {{fab_type}} {{shape}}")

            shapes = [(1, 1, 4), (1, 1, 0)]
            if {dim} == 2:
                shapes += [(1, 3, 4), (1, 0, 4)]
            for shape in shapes:
                x = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
                view = np.array(fab_type(Array4(x)), copy=False)
                assert view.shape == (1, *shape)
                np.testing.assert_array_equal(view[0], x)
                assert x.size == 0 or np.shares_memory(view, x)

            assert np.array(fab_type(Array4()), copy=False).size == 0
        print("checked")
    """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "checked"


def test_basefab_dlpack(assert_keeps_python_alive, dlpack_writeable):
    box = amr.Box((0, 0, 0), (7, 7, 7))
    # pinned memory is host-accessible in CPU and GPU builds alike
    bf = amr.BaseFab_Real(box, 2, amr.The_Pinned_Arena())

    view = np.from_dlpack(bf)
    assert view.shape == (2, 8, 8, 8)
    np.array(bf, copy=False)[...] = 3.0
    assert np.all(view == 3.0)
    assert view.flags.writeable == dlpack_writeable

    # the consuming array keeps the BaseFab alive
    assert_keeps_python_alive(bf, lambda: np.from_dlpack(bf))


def test_basefab_dlpack_readonly(dlpack_writeable):
    box = amr.Box((0, 0, 0), (3, 3, 3))
    bf = amr.BaseFab_Real(box, 1, amr.The_Pinned_Arena())

    # a const Array4 exports as a read-only tensor (DLPack >= 1.0 consumers)
    cview = np.from_dlpack(bf.const_array())
    assert not cview.flags.writeable

    # the non-const path stays writable
    view = np.from_dlpack(bf.array())
    assert view.flags.writeable == dlpack_writeable
