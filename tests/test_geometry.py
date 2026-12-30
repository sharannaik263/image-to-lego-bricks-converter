import math

import pytest
import trimesh

from brickforge.geometry import (Fit, PITCH, PLATE_H, STUD_H, fit_test, make_part, to_arrays)

SIZES = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 2), (2, 8)]


@pytest.mark.parametrize("h", [1, 3])
@pytest.mark.parametrize("w,d", SIZES)
def test_part_is_one_watertight_solid(w, d, h):
    m = make_part(w, d, h)
    v, f = to_arrays(m)
    mesh = trimesh.Trimesh(v, f)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert len(m.decompose()) == 1, "a tube or stud is not attached"
    lo, hi = mesh.bounds
    assert lo[2] == pytest.approx(0, abs=1e-6)
    assert hi[2] == pytest.approx(h * PLATE_H + STUD_H, abs=1e-4)
    assert hi[0] - lo[0] == pytest.approx(w * PITCH - 0.2, abs=1e-4)


@pytest.mark.parametrize("scale", [1.0, 1.5])
@pytest.mark.parametrize("w,d", [(1, 1), (1, 2), (2, 2), (2, 4)])
@pytest.mark.parametrize("h", [1, 3])
def test_stacked_parts_fit_with_requested_clearance(w, d, h, scale):
    c = 0.08
    fit = Fit(c, scale)
    lower = make_part(w, d, 3, fit)
    upper = make_part(w, d, h, fit).translate((0, 0, 3 * PLATE_H * scale))
    # Mating faces touch, so any overlap must be numerically nil.
    assert (lower ^ upper).volume() < 1e-3
    # Pushing sideways by more than the clearance must hit a stud: that is the grip.
    pushed = upper.translate((c * 2.5, 0, 0))
    assert (lower ^ pushed).volume() > 1e-3


def test_offset_bond_fits():
    """Half-overlapped bricks: the real situation in a wall."""
    fit = Fit(0.05)
    lower = make_part(2, 4, 3, fit)
    upper = make_part(4, 2, 3, fit).translate((PITCH, PITCH, 3 * PLATE_H))
    assert (lower ^ upper).volume() < 1e-3


def test_neighbours_do_not_touch():
    a = make_part(2, 4, 3)
    b = make_part(2, 4, 3).translate((2 * PITCH, 0, 0))
    assert a.min_gap(b, 1.0) == pytest.approx(0.2, abs=1e-3)


def test_fit_test_parts_are_distinct():
    parts = fit_test([0.0, 0.05, 0.1])
    assert len(parts) == 3
    assert all(len(m.decompose()) == 1 for _, m in parts)
    assert len({round(m.volume(), 2) for _, m in parts}) == 3
