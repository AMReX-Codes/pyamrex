# -*- coding: utf-8 -*-

import ctypes

import numpy as np
import pytest

import amrex.space3d as amr


##########
def test_ptile_data():
    ptd = amr.ParticleTileData_2_1_3_1()
    assert ptd.m_size == 0
    assert ptd.m_num_runtime_real == 0
    assert ptd.m_num_runtime_int == 0


def test_ptile_funs():
    pt = amr.ParticleTile_2_1_3_1_default()

    assert pt.empty and pt.size == 0
    assert pt.num_particles == pt.num_real_particles == pt.num_neighbor_particles == 0
    assert pt.num_total_particles == pt.get_num_neighbors() == 0

    pt.set_num_neighbors(3)
    assert pt.num_particles == 0 == pt.num_real_particles
    assert pt.num_neighbor_particles == pt.get_num_neighbors() == 3
    assert pt.num_total_particles == 3

    pt.resize(5)
    assert not pt.empty and pt.size == 5
    assert pt.num_particles == 2 == pt.num_real_particles
    assert pt.num_neighbor_particles == pt.get_num_neighbors() == 3
    assert pt.num_total_particles == 5


################
def test_ptile_pushback_ptiledata():
    pt = (
        amr.ParticleTile_2_1_3_1_managed()
        if amr.Config.have_gpu
        else amr.ParticleTile_2_1_3_1_default()
    )
    p = amr.Particle_2_1(1.0, 2.0, 3.0, 4.0, 5.0, 6)
    sp = amr.Particle_5_2(5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 11, 12)
    pt.push_back(p)
    pt.push_back(sp)

    print("num particles", pt.num_particles)
    print("num real particles", pt.num_real_particles)
    print("num neighbor particles", pt.num_neighbor_particles)
    print("num totalparticles", pt.num_total_particles)
    print("num Neighbors", pt.get_num_neighbors())
    print("tile is empty?", pt.empty)
    print("tile size", pt.size)
    assert not pt.empty
    assert pt.num_particles == pt.num_real_particles == pt.num_total_particles == 2
    assert pt.num_neighbor_particles == pt.get_num_neighbors() == 0

    td = pt.get_particle_tile_data()
    assert (
        np.isclose(td[0].get_rdata(0), 4.0)
        and np.isclose(td[1].get_rdata(2), 10.0)
        and td[1].get_idata(1) == 12
    )


def test_particle_tile_data_keeps_tile_alive(assert_keeps_python_alive):
    pt = (
        amr.ParticleTile_2_1_3_1_managed()
        if amr.Config.have_gpu
        else amr.ParticleTile_2_1_3_1_default()
    )
    pt.push_back(amr.Particle_2_1())

    assert_keeps_python_alive(pt, lambda: pt.get_particle_tile_data())


@pytest.mark.skipif(amr.Config.spacedim != 3, reason="Requires AMREX_SPACEDIM = 3")
def test_ptile_access():
    pt = (
        amr.ParticleTile_2_1_3_1_managed()
        if amr.Config.have_gpu
        else amr.ParticleTile_2_1_3_1_default()
    )
    sp1 = amr.Particle_5_2()
    pt.push_back(sp1)
    pt.push_back(sp1)
    sp1.x = 2.0
    sp1.z = 3.0
    td = pt.get_particle_tile_data()
    td[0] = sp1
    sp2 = amr.Particle_5_2()
    sp2.x = 5.0
    sp2.y = 4.5
    pt[1] = sp2
    assert np.isclose(pt[0].x, 2) and np.isclose(pt[0].y, 0) and np.isclose(pt[0].z, 3)
    assert (
        np.isclose(pt[1].x, 5) and np.isclose(pt[1].y, 4.5) and np.isclose(pt[1].z, 0)
    )


def test_ptile_index():
    """Same index rules as for a list"""
    empty = amr.ParticleTileData_2_1_3_1()
    with pytest.raises(IndexError):
        empty[0]

    pt = amr.ParticleTile_2_1_3_1_pinned()
    for value in (1, 2, 3):
        sp = amr.Particle_5_2()
        sp.set_idata([value, 0])
        pt.push_back(sp)
    td = pt.get_particle_tile_data()

    sp = amr.Particle_5_2()
    for data in (pt, td):
        assert [data[i].get_idata()[0] for i in (0, 1, 2, -1, -3)] == [1, 2, 3, 3, 1]
        for i in (3, 1000, -4):
            with pytest.raises(IndexError, match="out of range"):
                data[i]
            with pytest.raises(IndexError, match="out of range"):
                data[i] = sp
        # Python iterates until it gets an IndexError
        assert len([p for p in data]) == 3

    assert td.get_super_particle(-1).get_idata()[0] == 3
    with pytest.raises(IndexError, match="out of range"):
        td.get_super_particle(3)
    with pytest.raises(IndexError, match="out of range"):
        td.set_super_particle(sp, 3)


def test_ptile_soa():
    pt = (
        amr.ParticleTile_2_1_3_1_managed()
        if amr.Config.have_gpu
        else amr.ParticleTile_2_1_3_1_default()
    )

    pt.push_back_real(1, 2, 2.1)
    pt.push_back_real([1.1, 1.3, 1.5])
    pt.push_back_real(1, 3, 3.14)

    pt.push_back_int(0, 10)
    pt.push_back_int([12])
    pt.push_back_int(0, 3, 31)

    rdata = pt.get_struct_of_arrays().get_real_data()
    idata = pt.get_struct_of_arrays().get_int_data()
    print("rdata: ", rdata)

    ar0 = np.array(rdata[0], copy=False)
    ar1 = np.array(rdata[1], copy=False)
    ir0 = np.array(idata[0], copy=False)
    print(ar0.dtype)
    assert ar0.dtype == "float" or ar0.dtype == "float32"
    assert ir0.dtype == "int32"
    print("---------")
    ir0[0] = -55
    print(ir0)
    print(idata)
    assert ir0[0] == idata[0][0] == -55
    print("-------")
    idata[0][0] = -66
    print(ir0)
    print(idata)
    assert ir0[0] == idata[0][0] == -66
    print("-------")
    # np.array(rdata[0])
    assert np.allclose(ar0, np.array([1.1]))
    assert np.allclose(ar1, np.array([2.1, 2.1, 1.3, 3.14, 3.14, 3.14]))
    assert np.allclose(ir0, np.array([-66, 12, 31, 31, 31]))


@pytest.mark.skipif(amr.Config.spacedim != 3, reason="Requires AMREX_SPACEDIM = 3")
def test_ptile_aos_3d():
    pt = (
        amr.ParticleTile_2_1_3_1_managed()
        if amr.Config.have_gpu
        else amr.ParticleTile_2_1_3_1_default()
    )
    p1 = amr.Particle_2_1()
    p2 = amr.Particle_2_1()
    p1.x = 3.0
    p2.x = 4.0
    p2.y = 8
    pt.push_back(p1)

    pt.push_back(p2)
    p3 = amr.Particle_2_1()
    p3.z = 20
    pt.push_back(p3)
    pt.resize(3)
    aos = np.array(pt.get_array_of_structs())
    print(aos)
    assert np.isclose(aos[0]["x"], 3.0) and np.isclose(aos[0]["y"], 0)
    assert np.isclose(aos[2][0], 0.0) and np.isclose(aos[2][2], 20)


def test_ptile_aos():
    idcpu = np.array(
        [
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
        ],
        dtype=np.uint64,
    )
    ids = amr.unpack_ids(idcpu)
    cpus = amr.unpack_cpus(idcpu)
    assert np.array_equal(ids, np.array([1, 1, 1, 1, 1]))
    assert np.array_equal(cpus, np.array([100, 100, 100, 100, 100]))

    assert amr.is_valid(idcpu[0])
    idcpu[0] = amr.make_invalid(idcpu[0])
    assert not amr.is_valid(idcpu[0])
    idcpu[0] = amr.make_valid(idcpu[0])
    assert amr.is_valid(idcpu[0])

    # the leftmost bit stores the sign of the id
    # the next 39 store its absolute value
    # the rightmost 24 then store the cpu number
    # using this scheme, id = 1 cpu = 100
    # corresponds to 9223372036871553124
    assert idcpu[0] == 9223372036871553124

    idcpu = np.array([0, 0, 0, 0, 0], dtype=np.uint64)
    amr.pack_ids(idcpu, np.array([1, 1, 1, 1, 1], dtype=np.int64))
    amr.pack_cpus(idcpu, np.array([100, 100, 100, 100, 100], dtype=np.int32))
    print(idcpu)
    assert np.array_equal(
        idcpu,
        np.array(
            [
                9223372036871553124,
                9223372036871553124,
                9223372036871553124,
                9223372036871553124,
                9223372036871553124,
            ]
        ),
    )

    idcpu = np.array(
        [
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
            9223372036871553124,
        ]
    )
    ids = amr.unpack_ids(idcpu)
    cpus = amr.unpack_cpus(idcpu)
    assert np.array_equal(ids, np.array([1, 1, 1, 1, 1]))
    assert np.array_equal(cpus, np.array([100, 100, 100, 100, 100]))


def test_ptile_pack_strides():
    """Only writes to the elements that the target shows, however they are stored"""
    ids = np.array([1, 2, 3], dtype=np.int64)
    cpus = np.array([4, 5, 6], dtype=np.int32)

    # a field of a record, e.g., in ArrayOfStructs.to_numpy()
    aos = np.zeros(3, dtype=[("x", "f8"), ("idcpu", "u8"), ("idata_0", "i4", 2)])
    aos["x"] = 20.0
    aos["idata_0"] = 7
    idcpu = aos["idcpu"]
    amr.pack_ids(idcpu, ids)
    amr.pack_cpus(idcpu, cpus)
    np.testing.assert_array_equal(amr.unpack_ids(idcpu), ids)
    np.testing.assert_array_equal(amr.unpack_cpus(idcpu), cpus)
    assert np.all(aos["x"] == 20.0)
    assert np.all(aos["idata_0"] == 7)

    # strided and reversed
    for view in (np.s_[::2], np.s_[4::-2]):
        data = np.zeros(6, dtype=np.uint64)
        amr.pack_ids(data[view], ids)
        amr.pack_cpus(data[view], cpus)
        np.testing.assert_array_equal(amr.unpack_ids(data[view]), ids)
        np.testing.assert_array_equal(amr.unpack_cpus(data[view]), cpus)
        assert np.all(data[1::2] == 0)

    # strided ids and cpus
    idcpu = np.zeros(3, dtype=np.uint64)
    amr.pack_ids(idcpu, np.repeat(ids, 2)[::2])
    amr.pack_cpus(idcpu, cpus[::-1])
    np.testing.assert_array_equal(amr.unpack_ids(idcpu), ids)
    np.testing.assert_array_equal(amr.unpack_cpus(idcpu), cpus[::-1])


def test_ptile_pack_misaligned():
    """Writes to misaligned targets, e.g., a field of a packed record"""
    ids = np.array([1, -2, 3], dtype=np.int64)
    cpus = np.array([4, 5, 6], dtype=np.int32)
    packed = np.zeros(3, dtype=[("a", "u1"), ("idcpu", "u8"), ("b", "u1")])
    packed["a"] = packed["b"] = 7
    idcpu = packed["idcpu"]
    assert idcpu.strides == (10,)

    amr.pack_ids(idcpu, ids)
    amr.pack_cpus(idcpu, cpus)
    np.testing.assert_array_equal(amr.unpack_ids(idcpu.copy()), ids)
    np.testing.assert_array_equal(amr.unpack_cpus(idcpu.copy()), cpus)
    assert np.all(packed["a"] == 7) and np.all(packed["b"] == 7)


def test_ptile_pack_targets():
    """Writes always reach the object that was passed"""
    ids = np.array([1, 2, 3], dtype=np.int64)
    cpus = np.array([4, 5, 6], dtype=np.int32)

    # objects that share their memory
    pod = amr.PODVector_uint64_pinned(3)
    data = np.zeros(3, dtype=np.uint64)
    for target in (pod, (ctypes.c_uint64 * 3)(), memoryview(data)):
        np.array(target, copy=False)[:] = 0
        amr.pack_ids(target, ids)
        amr.pack_cpus(target, cpus)
        idcpu = np.array(target, copy=False)
        np.testing.assert_array_equal(amr.unpack_ids(idcpu), ids)
        np.testing.assert_array_equal(amr.unpack_cpus(idcpu), cpus)

    # objects that need a copy
    for target in (
        [0, 0, 0],
        np.zeros(3, dtype=np.int64),
        np.zeros(3, dtype=np.uint32),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.dtype(np.uint64).newbyteorder()),
    ):
        with pytest.raises(TypeError, match="uint64"):
            amr.pack_ids(target, ids)
        with pytest.raises(TypeError, match="uint64"):
            amr.pack_cpus(target, cpus)
        assert not np.any(target)


def test_ptile_pack_empty():
    """No particles, e.g., in a loop over tiles"""
    for target in (amr.PODVector_uint64_pinned(), np.zeros(0, dtype=np.uint64)):
        amr.pack_ids(target, np.arange(0))
        amr.pack_cpus(target, np.arange(0))
        with pytest.raises(RuntimeError, match="sizes do not match"):
            amr.pack_ids(target, [1])


def test_ptile_pack_range():
    """Values that do not fit must not change other parts of an idcpu"""
    max_id = min(2**39 - 1, np.iinfo(amr.unpack_ids(np.uint64([0])).dtype).max)
    max_cpu = 2**24 - 1
    idcpu = np.zeros(3, dtype=np.uint64)

    ids = [max_id, -max_id, 0]
    cpus = [max_cpu, 0, 1]
    amr.pack_ids(idcpu, ids)
    amr.pack_cpus(idcpu, cpus)
    before = idcpu.copy()
    np.testing.assert_array_equal(amr.unpack_ids(idcpu), ids)
    np.testing.assert_array_equal(amr.unpack_cpus(idcpu), cpus)

    int64 = np.iinfo(np.int64)
    for bad in (max_id + 1, -max_id - 1, int64.min, int64.max):
        with pytest.raises(ValueError, match=f"pack_ids: value {bad} at index 1 "):
            amr.pack_ids(idcpu, np.array([1, bad, 3], dtype=np.int64))
    # also not if they would fit after a conversion to int
    for bad in (max_cpu + 1, -1, 2**32 + 5, int64.min, int64.max):
        with pytest.raises(ValueError, match=f"pack_cpus: value {bad} at index 1 "):
            amr.pack_cpus(idcpu, np.array([1, bad, 3], dtype=np.int64))

    # nothing was written
    np.testing.assert_array_equal(idcpu, before)


def test_ptile_pack_readonly():
    """Raises instead of writing to memory that must not change"""
    idcpu = np.zeros(3, dtype=np.uint64)
    idcpu.flags.writeable = False
    with pytest.raises(ValueError, match="not writeable"):
        amr.pack_ids(idcpu, np.ones(3, dtype=np.int64))
    with pytest.raises(ValueError, match="not writeable"):
        amr.pack_cpus(idcpu, np.ones(3, dtype=np.int32))
    assert np.all(idcpu == 0)
