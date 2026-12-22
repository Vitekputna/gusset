import pytest

from gusset import Geometry
from gusset.viz.pick import PickSession, suggest_queries


@pytest.fixture(scope="module")
def plate(ref):
    return Geometry.from_step(ref("plate_with_holes").path)


def test_every_suggestion_evaluates_to_its_selection(plate):
    geo = plate  # noqa: F841 - used by eval
    for fid in range(1, plate.n_faces + 1):
        for s in suggest_queries(plate, fid):
            assert fid in s.selection
            assert eval(s.code) == s.selection, s.code


def test_hole_suggestions_include_pattern(plate):
    fid = plate.faces.where(type="cylinder", radius=4).first()
    sug = suggest_queries(plate, fid)
    assert len(sug[0].selection) == 1  # most specific first: the face itself
    assert any(len(s.selection) == 6 for s in sug)  # the d8 pattern


def test_session_add_remove_code(plate):
    geo = plate  # noqa: F841
    holes = plate.faces.where(type="cylinder", radius=4)
    s = PickSession(plate)
    s.click(holes.ids[0], choice=1)  # all r=4 cylinders
    assert len(s.selection) == 6
    s.click(holes.ids[1], mode="remove")
    assert len(s.selection) == 5
    s.click(plate.face_at((0, 0, 5)).one(), mode="add")
    assert len(s.selection) == 6
    assert eval(s.code()) == s.selection
