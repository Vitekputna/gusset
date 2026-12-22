import numpy as np
import pytest

from gusset.core.cs import CoordinateSystem, CSRegistry


def test_rect_roundtrip_and_from_points():
    cs = CoordinateSystem.from_points([1, 2, 3], [1, 2, 4], [2, 2, 3])
    np.testing.assert_allclose(cs.axes, np.eye(3), atol=1e-14)
    p = np.random.default_rng(0).normal(size=(10, 3))
    np.testing.assert_allclose(cs.to_global(cs.from_global(p)), p, atol=1e-12)


def test_cylindrical():
    cs = CoordinateSystem(kind="cyl")
    np.testing.assert_allclose(cs.to_global([2.0, 90.0, 5.0]), [0, 2, 5], atol=1e-12)
    np.testing.assert_allclose(cs.from_global([0, -3, 1]), [3, -90, 1], atol=1e-12)
    v = cs.vectors_to_global([[1, 0, 0]], [[0, 2, 0]])  # radial at theta=90 -> +y
    np.testing.assert_allclose(v, [[0, 1, 0]], atol=1e-12)


def test_spherical():
    cs = CoordinateSystem(kind="sph")
    np.testing.assert_allclose(cs.to_global([1.0, 90.0, 0.0]), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(cs.from_global([0, 0, 2]), [2, 0, 0], atol=1e-12)


def test_parent_chain_in_parent_coordinates():
    parent = CoordinateSystem(origin=[10, 0, 0], kind="cyl")
    child = CoordinateSystem.from_points([5, 90, 0], [5, 90, 1], [6, 90, 0], parent=parent)
    np.testing.assert_allclose(child.global_origin, [10, 5, 0], atol=1e-12)
    np.testing.assert_allclose(child.to_global([0, 0, 0]), [10, 5, 0], atol=1e-12)


def test_tensor_rotation_invariants():
    cs = CoordinateSystem.from_axes([0, 0, 0], z=[0, 0, 1], x=[1, 1, 0])
    T = np.array([[1.0, 2, 0], [2, 3, 0], [0, 0, 4]])
    Tl = cs.tensors_from_global(T[None], [[0, 0, 0]])[0]
    assert np.trace(Tl) == pytest.approx(np.trace(T))
    assert np.linalg.det(Tl) == pytest.approx(np.linalg.det(T))


def test_registry():
    reg = CSRegistry()
    c = reg.add(CoordinateSystem(name="hub", kind="cyl"))
    assert c.id == 1 and reg["hub"] is c and 0 in reg
    with pytest.raises(KeyError):
        reg.add(CoordinateSystem(), id=0)
