# -*- coding: utf-8 -*-

import ctypes
import gc
import platform
import sys
import weakref

import numpy as np
import pytest

import amrex.space3d as amr


def pycapsule_is_valid(capsule, name):
    """Check a PyCapsule's name, without consuming it."""
    PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
    PyCapsule_IsValid.restype = ctypes.c_int
    PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return bool(PyCapsule_IsValid(capsule, name))


def test_array4_empty():
    empty = amr.Array4_double()

    # Check properties
    assert empty.size == 0
    assert empty.nComp == 0

    # assign empty
    emptyc = amr.Array4_double(empty)
    # Check properties
    assert emptyc.size == 0
    assert emptyc.nComp == 0


def test_array4(dlpack_writeable, from_dlpack):
    # from numpy (also a non-owning view)
    x = np.ones(
        (
            2,
            3,
            4,
        )
    )
    print(f"\nx: {x.__array_interface__} {x.dtype}")
    arr = amr.Array4_double(x)
    print(f"arr: DLPack device info: {arr.__dlpack_device__()}")
    # print(f"arr: DLPack: {arr.__dlpack__()}")
    print(f"x.shape: {x.shape}")
    print(arr)
    assert arr.nComp == 1

    # change original array
    x[1, 1, 1] = 42
    # check values in Array4 view changed
    assert arr[1, 1, 1] == 42
    assert arr[1, 1, 1, 0] == 42  # with component
    # check existing values stayed
    assert arr[0, 0, 0] == 1
    assert arr[3, 2, 1] == 1

    # copy to numpy using DLPack
    c_arr2np = from_dlpack(arr, copy=True)
    assert c_arr2np.ndim == 4
    assert c_arr2np.dtype == np.dtype("double")
    print(f"c_arr2np: {c_arr2np.__array_interface__}")
    np.testing.assert_array_equal(x, c_arr2np[0, :, :, :])
    assert c_arr2np[0, 1, 1, 1] == 42

    # view to numpy using DLPack
    v_arr2np = np.from_dlpack(arr)
    assert v_arr2np.ndim == 4
    assert v_arr2np.dtype == np.dtype("double")
    np.testing.assert_array_equal(x, v_arr2np[0, :, :, :])
    assert v_arr2np[0, 1, 1, 1] == 42

    # change original buffer once more
    x[1, 1, 1] = 43
    # the view reflects the change, the copy does not
    assert v_arr2np[0, 1, 1, 1] == 43
    assert c_arr2np[0, 1, 1, 1] == 42

    assert v_arr2np.flags.writeable == dlpack_writeable

    # copy array4 (view)
    c_arr = amr.Array4_double(arr)
    v_carr2np = np.from_dlpack(c_arr)
    x[1, 1, 1] = 44
    assert v_carr2np[0, 1, 1, 1] == 44


@pytest.mark.parametrize(
    "name, char",
    [
        ("short", "h"),
        ("int", "i"),
        ("long", "l"),
        ("longlong", "q"),
        ("ushort", "H"),
        ("uint", "I"),
        ("ulong", "L"),
        ("ulonglong", "Q"),
        ("float", "f"),
        ("double", "d"),
        ("longdouble", "g"),
        ("cfloat", "F"),
        ("cdouble", "D"),
    ],
)
def test_array4_numpy_types(name, char):
    """Non-owning views from and to NumPy, on any C data model"""
    dtype = np.dtype(char)
    # integers: the C type and NumPy's alias of equal kind and size, e.g., np.int64
    for src_dtype in (dtype, np.dtype(dtype.str)) if dtype.kind in "iu" else (dtype,):
        src = np.ones((2, 3, 4), dtype=src_dtype)
        dst = np.array(getattr(amr, f"Array4_{name}")(src), copy=False)
        assert np.shares_memory(src, dst)
        assert dst.dtype.str == src.dtype.str
        assert dst.dtype.type is np.dtype(dst.dtype.str).type


def test_array4_view_sources():
    """Non-owning views of memory that the source describes itself"""

    class Interface:
        def __init__(self, x):
            self.x = x
            self.__array_interface__ = x.__array_interface__

    class StoredArray:
        def __init__(self, x):
            self.x = x

        def __array__(self, dtype=None, copy=None):
            return self.x

    class ViewOfStoredArray(StoredArray):
        def __array__(self, dtype=None, copy=None):
            return self.x[:]

    class Subclass(np.ndarray):
        pass

    x = np.arange(24.0).reshape(2, 3, 4).copy()
    assert x.flags.owndata
    for src in (
        x,
        x[:, ::2, :],
        x[:, ::-1, :],
        x[:, :, ::4],  # one element: its stride does not matter
        x.view(Subclass),
        memoryview(x),
        Interface(x),
        StoredArray(x),
        ViewOfStoredArray(x),
    ):
        a4 = amr.Array4_double(src)
        dst = np.array(a4, copy=False)
        assert np.shares_memory(x, dst)
        np.testing.assert_array_equal(dst[0], np.asarray(src))
        assert a4[0, 0, 0] == np.asarray(src)[0, 0, 0]


@pytest.mark.skipif(
    platform.python_implementation() != "CPython",
    reason="Checks when memory is freed",
)
def test_array4_keeps_source_memory_alive():
    """The source might not hold the memory that it exposes"""

    class Source:
        def memory(self):
            m = np.full((2, 3, 4), 3.0)
            self.ref = weakref.ref(m)
            return m

    class Interface(Source):
        @property
        def __array_interface__(self):
            return {
                "data": memoryview(self.memory()),
                "shape": (2, 3, 4),
                "typestr": np.dtype("d").str,
                "version": 3,
            }

    class ArrayMethod(Source):
        def __array__(self, dtype=None, copy=None):
            return self.memory()[:]

    class Buffer(Source):  # Python 3.12+
        def __buffer__(self, flags):
            return memoryview(self.memory())

    class BrokenBuffer(ArrayMethod):  # Python 3.12+
        def __buffer__(self, flags):
            raise BufferError

    sources = [Interface(), ArrayMethod()]
    if sys.version_info >= (3, 12):
        sources += [Buffer(), BrokenBuffer()]
    for src in sources:
        a4 = amr.Array4_double(src)
        gc.collect()
        assert src.ref() is not None
        assert a4[0, 0, 0] == 3.0
        del a4
        gc.collect()
        assert src.ref() is None


@pytest.mark.skipif(
    platform.python_implementation() != "CPython",
    reason="Checks when memory is freed",
)
def test_array4_keeps_source_alive():
    """The source might own memory that its array does not reference"""

    class Source:
        def __init__(self):
            self.memory = (ctypes.c_double * 24)(*[3.0] * 24)

        def __array__(self, dtype=None, copy=None):
            address = ctypes.addressof(self.memory)
            view = (ctypes.c_double * 24).from_address(address)
            return np.frombuffer(view, "d").reshape(2, 3, 4)

    src = Source()
    ref = weakref.ref(src)
    a4 = amr.Array4_double(src)
    del src
    gc.collect()
    assert ref() is not None
    assert a4[0, 0, 0] == 3.0
    del a4
    gc.collect()
    assert ref() is None


def test_array4_raises_source_errors():
    """An error from the source is not replaced by our own"""

    class Raises:
        def __array__(self, dtype=None, copy=None):
            raise RuntimeError("no implicit conversion")

    with pytest.raises(RuntimeError, match="no implicit conversion"):
        amr.Array4_double(Raises())


@pytest.mark.skipif(
    platform.python_implementation() != "CPython",
    reason="Relies on reference counts",
)
def test_array4_rejects_temporaries():
    """Writes to a view of a converted copy would not reach the source"""

    class Copy:
        def __array__(self, dtype=None, copy=None):
            return np.ones((2, 3, 4), dtype=dtype)

    swapped = np.dtype("d").newbyteorder("S")
    for src in (
        np.ones((2, 3, 4), dtype=np.float32),
        np.ones((2, 3, 4), dtype=np.int64),
        np.ones((2, 3, 4), dtype=swapped),
        np.frombuffer(bytearray(193), "d", offset=1).reshape(2, 3, 4),  # misaligned
        memoryview(np.ones((2, 3, 4), dtype=np.float32)),
        [[[1.0]]],
        Copy(),
    ):
        with pytest.raises(TypeError, match="non-owning view"):
            amr.Array4_double(src)


def test_array4_ignores_unused_strides():
    """The stride of an axis with a single element does not matter"""
    # planes or rows are padded by a number of bytes that is not a whole element
    for strides, view in (
        ((100, 32, 8), np.s_[:1, :, :3]),
        ((400, 100, 8), np.s_[:, :1, :3]),
        ((400, 100, 8), np.s_[1:, 2:3, :3]),
    ):
        padded = np.ndarray((3, 4, 4), "f8", bytearray(1600), strides=strides)
        src = padded[view]
        assert any(s % 8 != 0 for s in src.strides)
        src[...] = np.arange(src.size).reshape(src.shape)

        a4 = amr.Array4_double(src)
        dst = np.array(a4, copy=False)
        assert np.shares_memory(src, dst)
        np.testing.assert_array_equal(dst[0], src)
        for k, j, i in np.ndindex(src.shape):
            assert a4[i, j, k] == src[k, j, i]


def test_array4_rejects_readonly():
    """Writes must not reach memory that must not change"""

    class Interface:
        def __init__(self, x):
            self.x = x
            self.__array_interface__ = x.__array_interface__

    x = np.arange(24.0).reshape(2, 3, 4)
    readonly = x.view()
    readonly.flags.writeable = False
    for src in (
        readonly,
        memoryview(readonly),
        Interface(readonly),
        np.frombuffer(bytes(192), "d").reshape(2, 3, 4),
        np.broadcast_to(np.arange(4.0), (2, 3, 4)),
    ):
        with pytest.raises(ValueError, match="Array4_double_const.*order='C'"):
            amr.Array4_double(src)

        # the suggested copy works for any memory layout of the source
        assert amr.Array4_double(np.array(src, order="C")).size == 24

        # read-only views
        a4 = amr.Array4_double_const(src)
        for k, j, i in np.ndindex(2, 3, 4):
            assert a4[i, j, k] == np.asarray(src)[k, j, i]

    # writeable sources work for both
    assert amr.Array4_double_const(x)[1, 2, 1] == amr.Array4_double(x)[1, 2, 1] == 21


def test_array4_const_exports_readonly():
    """NumPy views of a const Array4 cannot write, also if its source is writeable"""
    x = np.arange(24.0).reshape(2, 3, 4)
    a4 = amr.Array4_double_const(x)
    for view in (
        np.array(a4, copy=False),
        np.asarray(a4),
        a4.to_numpy(),
        a4.to_numpy(order="C"),
        np.from_dlpack(a4),
    ):
        assert np.shares_memory(view, x)
        assert not view.flags.writeable

    # copies and views of a non-const Array4 are writeable
    assert a4.to_numpy(copy=True).flags.writeable
    assert amr.Array4_double(x).to_numpy().flags.writeable

    # PyTorch does not support the read-only flag for device arrays
    assert a4.__cuda_array_interface__["data"] == (x.ctypes.data, False)


def test_array4_index_bounds():
    """Raises instead of accessing memory next to the elements"""
    x = np.arange(24.0).reshape(2, 3, 4)
    a4 = amr.Array4_double(x)
    const = amr.Array4_double_const(x)
    assert a4[3, 2, 1] == const[3, 2, 1, 0] == a4[amr.IntVect(3, 2, 1)] == 23

    before = x.copy()
    for index in (
        (4, 0, 0),
        (0, 3, 0),
        (0, 0, 2),
        # not from the end
        (-1, 0, 0),
        (0, -1, 0),
        (0, 0, -1),
        (0, 0, 0, 1),
        (0, 0, 0, -1),
        (2**31 - 1, 0, 0),
        (-(2**31), 0, 0),
    ):
        keys = [index]
        if len(index) == 3:
            keys.append(amr.IntVect(*index))
        for key in keys:
            with pytest.raises(IndexError, match="out of bounds"):
                a4[key]
            with pytest.raises(IndexError, match="out of bounds"):
                const[key]
            with pytest.raises(IndexError, match="out of bounds"):
                a4[key] = 42.0
    np.testing.assert_array_equal(x, before)

    # no elements
    for empty in (amr.Array4_double(), amr.Array4_double(x[:0])):
        with pytest.raises(IndexError):
            empty[0, 0, 0]


def test_array4_index_bounds_guard_cells():
    """Indices are those of the box, which can be negative"""
    box = amr.Box((-2, 0, 1), (3, 4, 5))
    fab = amr.BaseFab_Real(box, 2, amr.The_Pinned_Arena())
    np.array(fab, copy=False)[...] = 0.0
    a4 = fab.array()

    a4[-2, 0, 1] = 1.0
    a4[3, 4, 5, 1] = 2.0
    view = np.array(fab, copy=False)
    assert view[0, 0, 0, 0] == a4[-2, 0, 1] == 1.0
    assert view[1, -1, -1, -1] == a4[3, 4, 5, 1] == 2.0

    for index in ((-3, 0, 1), (4, 0, 1), (0, 5, 1), (0, 0, 0), (0, 0, 6), (0, 0, 1, 2)):
        with pytest.raises(IndexError, match="out of bounds"):
            a4[index]


def test_array4_component_range():
    """Raises for components that do not exist"""
    mem = amr.BaseFab_Real(amr.Box((0, 0, 0), (3, 2, 1)), 3, amr.The_Pinned_Arena())
    view = np.array(mem, copy=False)
    view[...] = np.arange(view.size).reshape(view.shape)
    a4 = mem.array()
    Array4 = type(a4)

    for args, expected in (
        ((0,), view),
        ((2,), view[2:]),
        ((3,), view[3:]),
        ((0, 3), view),
        ((1, 2), view[1:]),
        ((1, 1), view[1:2]),
        ((1, 0), view[1:1]),
        ((3, 0), view[3:]),
    ):
        part = Array4(a4, *args)
        assert part.nComp == len(expected)
        np.testing.assert_array_equal(np.array(part, copy=False), expected)

    int_max = np.iinfo(np.intc).max
    for args in (
        (-1,),
        (4,),
        (-int_max - 1,),
        (-1, 1),
        (0, 4),
        (2, 2),
        (3, 1),
        (0, -1),
        (1, int_max),
        (int_max, int_max),
    ):
        with pytest.raises(ValueError, match="component"):
            Array4(a4, *args)

    # a part of a part
    with pytest.raises(ValueError, match="component"):
        Array4(Array4(a4, 1, 1), 1, 1)


def test_array4_no_memory():
    """Raises for elements that do not exist, e.g., of an unallocated fab"""
    fab = amr.FArrayBox(amr.Box((0, 0, 0), (3, 2, 1)), 2, False, False, None)
    a4 = fab.array()
    # with an offset to the null pointer
    for arr in (a4, fab.const_array(), type(a4)(a4, 1), type(a4)(a4, 1, 1)):
        with pytest.raises(ValueError, match="no memory"):
            arr[0, 0, 0]
        with pytest.raises(ValueError, match="no memory"):
            arr.to_host()
        with pytest.raises(ValueError, match="no memory"):
            arr.to_numpy(copy=True)
        with pytest.raises(BufferError, match="no memory"):
            np.from_dlpack(arr)
        with pytest.raises(ValueError, match="no memory"):
            np.array(arr, copy=False)
        with pytest.raises(ValueError, match="no memory"):
            arr.to_numpy()
    with pytest.raises(ValueError, match="no memory"):
        a4[0, 0, 0] = 1.0


def test_array4_rejects_ndim():
    """Raises for anything but 3D, independent of amrex.throw_exception"""
    for shape in ((), (4,), (3, 4), (1, 2, 3, 4), (3, 0)):
        with pytest.raises(ValueError, match=f"{len(shape)}D"):
            amr.Array4_double(np.ones(shape))

    # an Array4 is 4D
    a4 = amr.Array4_double(np.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="4D"):
        amr.Array4_double_const(a4)


def test_array4_zero_size():
    """An empty Array4 does not show elements that do not exist"""
    for shape in ((0, 3, 4), (2, 0, 4), (2, 3, 0), (0, 0, 0)):
        for order in ("C", "F"):
            a4 = amr.Array4_double(np.ones(shape, order=order))
            assert a4.size == 0
            assert np.array(a4, copy=False).shape == (1, *shape)
            assert np.from_dlpack(a4).shape == (1, *shape)
            assert a4.to_numpy(copy=True, order="C").shape == (1, *shape)

    # slices
    x = np.ones((2, 3, 8))
    for src in (x[:0], x[:, :0, ::2], x[::-1, :, 8:]):
        a4 = amr.Array4_double(src)
        assert np.array(a4, copy=False).shape == (1, *src.shape)

    # no memory
    a4 = amr.Array4_double()
    assert a4.size == 0
    assert np.array(a4, copy=False).shape == (0, 0, 0, 0)
    # NumPy before 2.4 does not support null pointers
    assert a4.__array_interface__["data"][0] != 0
    assert a4.to_numpy(copy=True).size == 0


@pytest.mark.skipif(sys.maxsize < 2**32, reason="Requires 64-bit addressing")
def test_array4_rejects_large_extents():
    """AMReX indices are int. Not accessed: this memory does not exist"""
    int_max = np.iinfo(np.intc).max
    x = np.ones((1, 1, 1))
    for axis in range(3):
        shape = [1, 1, 1]
        for extent in (int_max + 1, 2 * (int_max + 1) + 4):
            shape[axis] = extent
            src = np.lib.stride_tricks.as_strided(x, shape=shape, strides=(8, 8, 8))
            with pytest.raises(ValueError, match=str(int_max)):
                amr.Array4_double(src)

        shape[axis] = int_max
        src = np.lib.stride_tricks.as_strided(x, shape=shape, strides=(8, 8, 8))
        assert amr.Array4_double(src).size == int_max


def test_array4_to_host_strides():
    """Copies the elements that the Array4 shows, however they are stored"""
    x = np.arange(6.0 * 6.0 * 8.0).reshape(6, 6, 8)
    for src in (
        x,
        x[:, ::2, :],
        x[:, ::-1, :],
        x[::-1],
        x[::2, 1:4, 2:5],
        x[:, :, 3:4],
        x[2:3, :, :5],
        x[:, 1:2, :],
    ):
        a4 = amr.Array4_double(src)
        # C-contiguous, z,y,x
        for dst in (a4.to_host(), a4.to_numpy(copy=True, order="C")):
            np.testing.assert_array_equal(dst[0], src)
            assert dst.flags.c_contiguous and dst.flags.owndata
            assert not np.shares_memory(dst, x)
        # F-contiguous, x,y,z
        dst = a4.to_numpy(copy=True)
        np.testing.assert_array_equal(dst[..., 0], src.T)
        assert dst.flags.f_contiguous

    # a range of components
    mem = amr.BaseFab_Real(amr.Box((0, 0, 0), (3, 2, 1)), 3, amr.The_Pinned_Arena())
    view = np.array(mem, copy=False)
    view[...] = np.arange(view.size).reshape(view.shape)
    a4 = mem.array()
    np.testing.assert_array_equal(a4.to_host(), view)
    np.testing.assert_array_equal(type(a4)(a4, 1, 2).to_host(), view[1:])


def test_array4_type_hint():
    """Signatures and stubs name the element type of a source"""
    assert "ArrayLike, numpy.float64]" in amr.Array4_double.__init__.__doc__
    assert "ArrayLike, numpy.float32]" in amr.Array4_float_const.__init__.__doc__


def test_array4_rejects_strides():
    """The fastest varying index of an Array4 has unit stride"""
    for src in (
        np.ones((2, 3, 4), order="F"),
        np.ones((2, 3, 8))[:, :, ::2],
        np.zeros((2, 3, 4), dtype=[("a", "d"), ("b", "d")])["a"],
    ):
        with pytest.raises(ValueError, match="non-owning view"):
            amr.Array4_double(src)

    # misaligned or a wrong stride, depending on the alignment of double
    packed = np.zeros((2, 3, 4), dtype=[("a", "f8"), ("b", "f4")])["a"]
    with pytest.raises((TypeError, ValueError), match="non-owning view"):
        amr.Array4_double(packed)


@pytest.mark.skipif(sys.maxsize < 2**32, reason="Requires 64-bit addressing")
def test_array4_large_strides():
    """Strides and offsets beyond 32 bit, not accessed: this memory does not exist"""

    def is_viewed(shape, strides, Array4=amr.Array4_double, dtype="d"):
        x = np.lib.stride_tricks.as_strided(
            np.ones((1, 1, 1), dtype), shape=shape, strides=strides
        )
        try:
            a4 = Array4(x)
        except ValueError as e:
            assert "AMReX_ARRAY4_64BIT_INDEX" in str(e)
            return False
        # an Array4 must not silently use other strides
        for extent, expected, actual in zip(
            shape, strides, a4.__array_interface__["strides"][1:]
        ):
            assert extent == 1 or actual == expected
        return True

    # less than 2**31 elements in reach
    limit = np.iinfo(np.intc).max * 8
    assert is_viewed((2, 3, 4), (2**32, 32, 8))
    assert is_viewed((2, 1, 1), (limit - 8, 8, 8))
    assert is_viewed((2, 1, 1), (8 - limit, 8, 8))
    assert is_viewed((2, 2, 1), (limit - 8, 8 - limit, 8))

    # AMReX uses 32-bit indices in GPU builds, unless AMReX_ARRAY4_64BIT_INDEX is ON
    results = [
        # one stride
        is_viewed((2, 1, 1), (limit, 8, 8)),
        is_viewed((2, 1, 1), (-limit, 8, 8)),
        is_viewed((1, 2, 1), (8, limit, 8)),
        is_viewed((2, 3, 4), (2**32, 8, 2), amr.Array4_short, "h"),
        is_viewed((2, 3, 4), (24, 2**33, 2), amr.Array4_short, "h"),
        is_viewed((2, 3, 4), (2**62, 32, 8)),
        # contiguous
        is_viewed((2, 50000, 50000), (50000 * 50000 * 8, 50000 * 8, 8)),
        is_viewed((1, 50000, 50000), (50000 * 50000 * 8, 50000 * 8, 8)),
        # only the offset of the last element
        is_viewed((3, 3, 4), (2**33, 32, 8)),
        is_viewed((2, 2, 4), (2**33, 2**33, 8)),
        is_viewed((2, 1, 2), (limit - 8, 8, 8)),
    ]
    assert all(results) or (amr.Config.have_gpu and not any(results))


def test_array4_dlpack_capsules():
    x = np.ones((2, 3, 4))
    arr = amr.Array4_double(x)

    # legacy consumers (max_version=None) get an unversioned "dltensor"
    cap = arr.__dlpack__()
    assert pycapsule_is_valid(cap, b"dltensor")
    assert not pycapsule_is_valid(cap, b"dltensor_versioned")

    # a max_version below (1, 0) also selects the legacy capsule
    cap = arr.__dlpack__(max_version=(0, 8))
    assert pycapsule_is_valid(cap, b"dltensor")

    # DLPack 1.x consumers get a versioned capsule
    cap = arr.__dlpack__(max_version=(1, 1))
    assert pycapsule_is_valid(cap, b"dltensor_versioned")
    cap = arr.__dlpack__(max_version=(1, 0))
    assert pycapsule_is_valid(cap, b"dltensor_versioned")
    del cap

    # device info: host memory
    assert arr.__dlpack_device__() == (int(amr.DLDeviceType.kDLCPU), 0)

    # same-device request is fine, in tuple and enum form
    np.from_dlpack(arr)
    v = arr.__dlpack__(dl_device=(int(amr.DLDeviceType.kDLCPU), 0))
    assert pycapsule_is_valid(v, b"dltensor")
    v = arr.__dlpack__(dl_device=(amr.DLDeviceType.kDLCPU, 0))
    assert pycapsule_is_valid(v, b"dltensor")


def test_array4_dlpack_errors():
    x = np.ones((2, 3, 4))
    arr = amr.Array4_double(x)

    # stream is undefined for CPU tensors, on both the view and copy paths
    with pytest.raises(ValueError):
        arr.__dlpack__(stream=1)
    with pytest.raises(ValueError):
        arr.__dlpack__(stream=1, copy=True)
    with pytest.raises(ValueError):
        arr.__dlpack__(stream=2, copy=True)

    # transfers to non-CPU devices are unsupported
    with pytest.raises(BufferError):
        arr.__dlpack__(dl_device=(int(amr.DLDeviceType.kDLCUDA), 0))

    # CPU is always device 0: a non-zero CPU device id is unsupported
    with pytest.raises(BufferError):
        arr.__dlpack__(dl_device=(int(amr.DLDeviceType.kDLCPU), 7))

    # malformed keyword arguments
    with pytest.raises(TypeError):
        arr.__dlpack__(max_version=1)
    with pytest.raises(TypeError):
        arr.__dlpack__(dl_device=(1,))
    with pytest.raises(TypeError):
        arr.__dlpack__(copy=1)


def test_array4_dlpack_keeps_alive(
    assert_keeps_python_alive, dlpack_writeable, from_dlpack
):
    x = np.ones((2, 3, 4))
    arr = amr.Array4_double(x)

    # the consuming array holds a reference on the producing Array4 ...
    view = assert_keeps_python_alive(arr, lambda: np.from_dlpack(arr))
    # ... and shares its memory
    arr[0, 0, 0] = 3
    assert view[0, 0, 0, 0] == 3
    assert view.flags.writeable == dlpack_writeable

    # a copy does not need to keep the producer alive, but stays valid
    copied = from_dlpack(arr, copy=True)
    arr = None
    view = None
    assert copied[0, 0, 0, 0] == 3


def test_dlpack_export_blocks_finalize():
    arr = amr.Array4_double(np.ones((2, 3, 4)))
    capsule = arr.__dlpack__()

    with pytest.raises(RuntimeError, match="DLPack export.*still alive"):
        amr.finalize()

    # The failed call leaves AMReX initialized. Releasing the managed tensor
    # lets the fixture finalize the runtime normally.
    del capsule


def test_array4_dlpack_empty():
    empty = amr.Array4_double()
    assert empty.__dlpack_device__() == (int(amr.DLDeviceType.kDLCPU), 0)
    v = np.from_dlpack(empty)
    assert v.size == 0


def test_array4_views_keep_sources_alive(assert_keeps_python_alive):
    x = np.ones((2, 3, 4))

    arr = assert_keeps_python_alive(x, lambda: amr.Array4_double(x))
    assert_keeps_python_alive(arr, lambda: amr.Array4_double(arr))
    assert_keeps_python_alive(arr, lambda: amr.Array4_double(arr, 0))
    assert_keeps_python_alive(arr, lambda: amr.Array4_double(arr, 0, 1))


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_dlpack_cupy(mfab_device):
    import cupy as cp

    # AMReX -> cupy: zero-copy view on the device
    for mfi in mfab_device:
        arr = mfab_device.array(mfi)
        device_type, device_id = arr.__dlpack_device__()
        assert device_type == int(amr.DLDeviceType.kDLCUDA)
        assert device_id >= 0

        marr = cp.from_dlpack(arr)
        assert marr.dtype == cp.float64
        marr[...] = 5.0

    # mutations through the view are visible in the MultiFab
    for mfi in mfab_device:
        marr = cp.from_dlpack(mfab_device.array(mfi))
        assert cp.all(marr == 5.0)

    # device-side copy: isolated from the source
    for mfi in mfab_device:
        arr = mfab_device.array(mfi)
        c_marr = arr.to_cupy(copy=True, order="C")
        c_marr[...] = 6.0
        assert cp.all(cp.from_dlpack(arr) == 5.0)
        break


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_dlpack_device_to_host(mfab_device, from_dlpack):
    # np.from_dlpack(..., device="cpu") requests dl_device=(kDLCPU, 0),
    # which triggers a producer-side device-to-host copy
    mfab_device.set_val(7.0)
    for mfi in mfab_device:
        arr = mfab_device.array(mfi)
        host = from_dlpack(arr, device="cpu")
        assert np.all(host == 7.0)

        # copy=False must refuse the device-to-host transfer
        with pytest.raises(BufferError):
            arr.__dlpack__(dl_device=(int(amr.DLDeviceType.kDLCPU), 0), copy=False)

        # a device-to-host copy hands over CPU memory, so a stream is invalid
        # (validated against the destination device, not the GPU source)
        with pytest.raises(ValueError):
            arr.__dlpack__(dl_device=(int(amr.DLDeviceType.kDLCPU), 0), stream=1)

        # DLPack only permits stream >= -1
        with pytest.raises(ValueError):
            arr.__dlpack__(stream=-2)
        # stream=-1 (no synchronization) is accepted on a device tensor view
        arr.__dlpack__(stream=-1)
        # a producer-made copy cannot run on a consumer stream: it requires
        # stream=None and rejects every other stream value
        arr.__dlpack__(copy=True)  # stream=None (default): OK
        for bad in (-1, 1, 2, 12345):
            with pytest.raises(BufferError):
                arr.__dlpack__(stream=bad, copy=True)
        break


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_dlpack_managed_device_id(boxarr, distmap):
    # DLPack requires device_id == 0 for managed memory (see dlpack.h)
    mf = amr.MultiFab(
        boxarr, distmap, 1, 0, amr.MFInfo().set_arena(amr.The_Managed_Arena())
    )
    mf.set_val(1.0)
    for mfi in mf:
        assert mf.array(mfi).__dlpack_device__() == (
            int(amr.DLDeviceType.kDLCUDAManaged),
            0,
        )
        break


@pytest.mark.skipif(not amr.Config.have_gpu, reason="requires AMReX GPU support")
def test_array4_dlpack_managed_host_view(boxarr, distmap, from_dlpack):
    # managed/shared (unified) memory is host-accessible even though its DLPack
    # device type may be a device type (kDLOneAPI on SYCL, kDLROCM on HIP;
    # kDLCUDAManaged on CUDA). A CPU request must be zero-copy: copy=False must
    # succeed. This exercises the pointer-query host_accessible branch
    # (Array4.H dlpack_info), distinct from the allocator-derived PODVector one.
    import numpy as np

    mf = amr.MultiFab(
        boxarr, distmap, 1, 0, amr.MFInfo().set_arena(amr.The_Managed_Arena())
    )
    mf.set_val(3.0)
    for mfi in mf:
        arr = mf.array(mfi)
        host = from_dlpack(arr, device="cpu", copy=False)
        assert np.all(host == 3.0)
        # zero-copy: the host view shows changes of the managed data
        arr[0, 0, 0] = 9.0
        assert host[0, 0, 0, 0] == 9.0
        break


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_dlpack_pytorch(mfab_device):
    import torch

    mfab_device.set_val(1.0)
    for mfi in mfab_device:
        arr = mfab_device.array(mfi)
        # zero-copy: torch passes its current stream for synchronization
        t = torch.from_dlpack(arr)
        assert t.is_cuda
        t += 1.0

    for mfi in mfab_device:
        t = torch.from_dlpack(mfab_device.array(mfi))
        assert torch.all(t == 2.0)


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_numba():
    # https://numba.pydata.org/numba-doc/dev/cuda/cuda_array_interface.html
    from numba import cuda

    # numba -> AMReX Array4
    x = np.ones(
        (
            2,
            3,
            4,
        )
    )  # type: numpy.ndarray

    # host-to-device copy
    x_numba = cuda.to_device(x)  # noqa
    #   type is numba.cuda.cudadrv.devicearray.DeviceNDArray
    # x_cupy = cupy.asarray(x_numba)
    #   type is cupy.ndarray

    # TODO: Implement __cuda_array_interface__ or DLPack in Array4 constructor
    # x_arr = amr.Array4_double(x_numba)  # type: amr.Array4_double

    # assert (
    #     x_arr.__cuda_array_interface__["data"][0]
    #     == x_numba.__cuda_array_interface__["data"][0]
    # )


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_cupy():
    # https://docs.cupy.dev/en/stable/user_guide/interoperability.html
    import cupy as cp

    # cupy -> AMReX Array4
    x = np.ones(
        (
            2,
            3,
            4,
        )
    )  # TODO: merge into next line and create on device?
    x_cupy = cp.asarray(x)  # type: cupy.ndarray
    print(f"x_cupy={x_cupy}")
    print(x_cupy.__cuda_array_interface__)

    # TODO: Implement __cuda_array_interface__ or DLPack in Array4 constructor
    # cupy -> AMReX array4
    # x_arr = amr.Array4_double(x_cupy)  # type: amr.Array4_double
    # print(f"x_arr={x_arr}")
    # print(x_arr.__cuda_array_interface__)

    # assert (
    #     x_arr.__cuda_array_interface__["data"][0]
    #     == x_cupy.__cuda_array_interface__["data"][0]
    # )


@pytest.mark.skipif(
    amr.Config.gpu_backend != "CUDA", reason="Requires AMReX_GPU_BACKEND=CUDA"
)
def test_array4_pytorch():
    # https://docs.cupy.dev/en/stable/user_guide/interoperability.html#pytorch
    # arr_torch = torch.as_tensor(arr, device='cuda')
    # assert(arr_torch.__cuda_array_interface__['data'][0] == arr.__cuda_array_interface__['data'][0])
    # TODO

    pass
