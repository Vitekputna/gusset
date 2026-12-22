import numpy as np
import pytest

from gusset import EntitySet, Field
from gusset.core.sets import SetKindError


def test_algebra():
    a = EntitySet("face", [3, 1, 2, 2])
    b = EntitySet("face", [2, 5])
    assert a.tolist() == [1, 2, 3]
    assert (a | b).tolist() == [1, 2, 3, 5]
    assert (a & b).tolist() == [2]
    assert (a - b).tolist() == [1, 3]
    assert (a ^ b).tolist() == [1, 3, 5]
    assert 2 in a and 7 not in a
    assert EntitySet("face", [1, 2]) <= a
    assert a.compact() == "1-3"
    with pytest.raises(SetKindError):
        a | EntitySet("edge", [1])
    with pytest.raises(TypeError):
        EntitySet("face", [1.5])


def test_field_lookup_and_magnitude():
    f = Field("u", "node", [10, 3, 7], [[1, 0, 0], [0, 2, 0], [0, 0, 3]], ("x", "y", "z"))
    np.testing.assert_allclose(f.at([7, 10]), [[0, 0, 3], [1, 0, 0]])
    assert f.magnitude().max() == (7, 3.0)
    assert len(f.subset(EntitySet("node", [3, 7]))) == 2
    with pytest.raises(KeyError):
        f.at([99])


def test_field_validation():
    with pytest.raises(ValueError):
        Field("p", "node", [1, 2], [1.0])
    with pytest.raises(ValueError):
        Field("p", "element_node", [1, 2], [1.0, 2.0])
    f = Field("F", "node", [1, 2], [[1, 0, 0], [2, 0, 0]], ("x", "y", "z"), extensive=True)
    np.testing.assert_allclose(f.total(), [3, 0, 0])
