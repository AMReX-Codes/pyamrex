# -*- coding: utf-8 -*-

import numpy as np
import pytest

import amrex.space3d as amr


def test_aos_init():
    aos = amr.ArrayOfStructs_2_1_default()

    assert aos.numParticles() == 0
    assert aos.numTotalParticles() == aos.numRealParticles() == 0
    assert aos.empty()


def test_aos_push_pop():
    aos = (
        amr.ArrayOfStructs_2_1_managed()
        if amr.Config.have_gpu
        else amr.ArrayOfStructs_2_1_default()
    )
    p1 = amr.Particle_2_1()
    p1.set_rdata([1.5, 2.2])
    p1.set_idata([3])
    aos.push_back(p1)
    p2 = amr.Particle_2_1()
    p2.set_rdata([2.1, 25.2])
    p2.set_idata([5])
    aos.push_back(p2)

    ## test aos.back()
    pback = aos.back()
    assert np.allclose(pback.get_rdata(), p2.get_rdata())
    assert np.allclose(pback.get_idata(), p2.get_idata())
    assert pback.x == p2.x and pback.y == p2.y and pback.z == p2.z

    assert aos.numParticles() == aos.numTotalParticles() == aos.numRealParticles() == 2
    assert aos.getNumNeighbors() == 0
    aos.setNumNeighbors(5)
    assert aos.getNumNeighbors() == 5
    assert not aos.empty()
    assert aos.size() == 7
    assert aos[0].get_rdata() == p1.get_rdata()
    p3 = amr.Particle_2_1()
    p3.set_rdata([3.14, -3.14])
    p3.set_idata([10])
    aos[0] = p3
    assert aos[0].get_idata() == p3.get_idata()

    aos.pop_back()
    assert aos.numParticles() == aos.numRealParticles() == 1
    assert aos.numTotalParticles() == 6


def test_aos_index():
    """Same index rules as for a list"""
    aos = amr.ArrayOfStructs_2_1_pinned()
    with pytest.raises(IndexError):
        aos[0]

    for value in (1, 2, 3):
        p = amr.Particle_2_1()
        p.set_idata([value])
        aos.push_back(p)

    assert [aos[i].get_idata()[0] for i in (0, 1, 2, -1, -3)] == [1, 2, 3, 3, 1]
    aos[-1] = aos[0]
    for i in (3, 1000, -4):
        with pytest.raises(IndexError, match="out of range"):
            aos[i]
        with pytest.raises(IndexError, match="out of range"):
            aos[i] = aos[0]

    # Python iterates until it gets an IndexError
    assert [p.get_idata()[0] for p in aos] == [1, 2, 1]


def test_aos_numpy_layout():
    """The fields of the NumPy array are at the offsets that the compiler uses"""
    aos = amr.ArrayOfStructs_2_1_pinned()
    for i in range(3):
        p = amr.Particle_2_1()
        p.set_rdata([1.5 + i, 2.5 + i])
        p.set_idata([3 + i])
        aos.push_back(p)

    view = np.array(aos, copy=False)
    amr.pack_ids(view["idcpu"], np.array([7, 8, 9]))
    amr.pack_cpus(view["idcpu"], np.array([4, 5, 6]))
    for i in range(3):
        assert (aos[i].id(), aos[i].cpu()) == (7 + i, 4 + i)
        # no other member changed
        assert aos[i].get_rdata() == [1.5 + i, 2.5 + i]
        assert aos[i].get_idata() == [3 + i]
        assert (view["rdata_0"][i], view["rdata_1"][i]) == (1.5 + i, 2.5 + i)
        assert view["idata_0"][i] == 3 + i


def test_particle_id_large():
    """Ids have 39 bits"""
    aos = amr.ArrayOfStructs_2_1_pinned()
    aos.push_back(amr.Particle_2_1())
    idcpu = np.array(aos, copy=False)["idcpu"]
    max_id = min(2**39 - 1, np.iinfo(amr.unpack_ids(np.uint64([0])).dtype).max)
    for value in (1, -1, 2**31 - 1, max_id, -max_id):
        amr.pack_ids(idcpu, np.array([value]))
        assert aos[0].id() == amr.unpack_ids(idcpu)[0] == value


def test_aos_getitem_keeps_aos_alive(assert_keeps_python_alive):
    aos = (
        amr.ArrayOfStructs_2_1_managed()
        if amr.Config.have_gpu
        else amr.ArrayOfStructs_2_1_default()
    )
    aos.push_back(amr.Particle_2_1())

    assert_keeps_python_alive(aos, lambda: aos[0])


def test_array_interface():
    aos = (
        amr.ArrayOfStructs_2_1_managed()
        if amr.Config.have_gpu
        else amr.ArrayOfStructs_2_1_default()
    )
    p1 = amr.Particle_2_1()
    p1.setPos([1, 2, 3])
    p1.set_rdata([4.5, 5.2])
    p1.set_idata([6])
    aos.push_back(p1)
    p2 = amr.Particle_2_1()
    p2.setPos([8, 9, 10])
    p2.set_rdata([11.1, 12.2])
    p2.set_idata([13])
    aos.push_back(p2)

    print(aos[0])
    print(dir(aos[0]))

    # print('particle 1 from aos:\n',aos[0])
    # print('particle 2 from aos:\n',aos[1])
    # print('array interface\n', aos.__array_interface__)
    arr = aos.to_numpy()
    # NumPy's one scalar type per kind and size, on any C data model
    for field in arr.dtype.names:
        assert arr.dtype[field].type is np.dtype(arr.dtype[field].str).type
    int_arg = 7 if arr[0][0].dtype == "float32" else 6  # padding
    assert (
        np.isclose(arr[0][0], 1.0)
        and np.isclose(arr[0][4], 5.2)
        and np.isclose(arr[0][int_arg], 6)  # fixme in SP: reads int32(0)
    )
    assert (
        np.isclose(arr[1][2], 10)
        and np.isclose(arr[1][3], 11.1)
        and np.isclose(arr[1][int_arg], 13)
    )

    p3 = amr.Particle_2_1(x=-3)
    p4 = amr.Particle_2_1(y=-5)
    print(arr)
    print(aos[0], aos[1])
    print("-------")
    aos[0] = p4
    assert aos[0].x == 0
    assert aos[0].y == -5
    aos[0] = p3
    print("array:", arr)
    print("aos[0]:", aos[0], "aos[1]:", aos[1])
    assert aos[0].x == arr[0][0] == -3
    assert aos[0].y == arr[0][1] == 0
    assert aos[0].z == arr[0][2] == 0

    arr[1][0] = 0
    arr[1][1] = -5
    arr[1][2] = 0
    arr[1][3] = 0
    arr[1][4] = 0  # np.array([0, -5, 0,0,0,0,0, ...])
    print("array:", arr)
    print("aos[0]:", aos[0], "aos[1]:", aos[1])
    assert aos[1].y == arr[1][1] == -5
    assert aos[1].x == arr[1][0] == 0
    assert aos[1].z == arr[1][2] == 0
