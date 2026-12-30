"""The Detailed style: pieces fit, wheels turn, and the build order works by hand."""
from pathlib import Path
import re
import zipfile

from manifold3d import Manifold, OpType
import numpy as np
import pytest
import trimesh

from brickforge import wheels as wh
from brickforge.detailed import export
from brickforge.export import NAMES, color_names
from brickforge.geometry import Fit
from brickforge.pipeline import Options
from brickforge.sculpt import make_model
from brickforge.voxelize import InputError, load_mesh

ROOT = Path(__file__).parent.parent
FIT = Fit()


@pytest.fixture(scope="module")
def car():
    return make_model(load_mesh(ROOT / "examples" / "supercar.glb"), 26, 2, FIT, log=lambda s: None)


def moving(p):
    return p.kind in ("rod", "rim", "tyre")


def test_pieces_are_whole_and_never_overlap(car):
    ps = car.pieces
    assert car.loose == 0 and len(ps) > 80
    assert all(len(p.print_solid.decompose()) == 1 for p in ps)
    box = np.array([p.solid.bounding_box() for p in ps])
    for i, p in enumerate(ps):
        near = np.flatnonzero((box[i + 1:, :3] < box[i, 3:]).all(1) & (box[i + 1:, 3:] > box[i, :3]).all(1)) + i + 1
        for j in near:
            assert (p.solid ^ ps[j].solid).volume() < 0.05, (i, j, p.kind, ps[j].kind)


def test_nothing_breaks_through_the_outside(car):
    for i, p in enumerate(car.pieces):
        if not moving(p):
            assert (p.solid - car.solid).volume() < 1, (i, p.kind)
    # A wall is left round every stud and socket.
    room = Manifold.batch_boolean([Manifold.cylinder(4, 3.1, 3.1, 32).translate((x, y, z - 2)) for x, y, z in car.studs], OpType.Add)
    assert len(car.studs) > 100 and (room - car.solid).volume() < 1


def test_wheels_turn_and_carry_the_car(car):
    a, body = car.axles, [p for p in car.pieces if not moving(p)]
    tyres = [p.solid.bounding_box() for p in car.pieces if p.kind == "tyre"]
    assert len(tyres) == 4 and all(abs(b[2]) < 1e-3 for b in tyres)
    assert min(p.solid.bounding_box()[2] for p in body) > 1.0
    for x0, y0, _, x1, y1, _ in tyres:                 # room for the whole turn, not just as drawn
        sweep = Manifold.cylinder(y1 - y0, a.radius + 0.4, a.radius + 0.4, 96).rotate((-90, 0, 0)).translate(((x0 + x1) / 2, y0, a.radius))
        assert sum((sweep ^ p.solid).volume() for p in body) < 0.05
    for x in (a.front, a.rear):                        # the axle slides in from the side after building
        path = Manifold.cylinder(300, wh.ROD_R, wh.ROD_R, 64).rotate((-90, 0, 0)).translate((x, -150, a.radius))
        assert sum((path ^ p.solid).volume() for p in body) < 0.05


def test_build_order_can_be_followed(car):
    ps, placed = car.pieces, set()
    seen = [i for s in car.steps for i in s.sub + s.parts]
    assert sorted(seen) == list(range(len(ps)))
    at = {}
    for i, p in enumerate(ps):
        for c in p.cells:
            at[c] = i
    top = car.shape[2]
    ground = min(p.z for p in ps if not moving(p))
    for s in car.steps:
        now = [i for i in s.sub + s.parts if not moving(ps[i])]
        for k, i in enumerate(now):
            touching = {at.get((x, y, z + d)) for x, y, z in ps[i].cells for d in (-1, 1)} - {None, i}
            assert ps[i].z == ground or touching & (placed | set(now)), "nothing to clip onto"
            if not s.sub:                              # lowered straight down, so nothing may be above it
                above = {at.get((x, y, k)) for x, y, z in ps[i].cells for k in range(z + 1, top)} - {None, i}
                assert not above & (placed | set(now[:k])), f"piece {i} ({ps[i].kind}) is blocked from above"
        placed |= set(now)


def test_print_files_hold_every_piece_once(car, tmp_path):
    export(car, tmp_path, "car", FIT, (256, 256))
    for folder in ("plates", "plates_multicolour"):
        n = 0
        for f in (tmp_path / folder).glob("*.3mf"):
            xml = zipfile.ZipFile(f).read("3D/3dmodel.model").decode()
            n += len(re.findall("<item ", xml))
        assert n == len(car.pieces), folder
    page = (tmp_path / "instructions.html").read_text(encoding="utf-8")
    assert not re.search(r"\{\{[A-Z]+\}\}", page) and page.count('<article class="step"') == len(car.steps)
    for f in (tmp_path / "parts").glob("*.stl"):
        m = trimesh.load(f)
        assert m.is_watertight and abs(m.bounds[0][2]) < 1e-3, f.name


@pytest.mark.parametrize("r,w", [(9, 8), (14, 12), (22, 20)])
def test_wheel_parts_fit_each_other(r, w):
    rim, tyre = wh.rim(r, w, 0.05), wh.tyre(r, w, 0.05)
    assert len(rim.decompose()) == len(tyre.decompose()) == 1
    assert (rim ^ tyre).volume() < 1e-3
    rod = wh.rod(w).translate((0, 0, -wh.ROD_FLAT)).rotate((0, -90, 0))
    x0, y0, z0 = rod.bounding_box()[:3]
    rod = rod.translate((0, 0, 1.7 - z0))
    both = min((rim ^ rod).volume(), (rim ^ rod.rotate((0, 0, 90))).volume())
    assert both < 1e-3                                 # goes in one way ...
    assert (rim ^ rod.rotate((0, 0, 45))).volume() > 1  # ... and cannot slip round


def test_shape_without_wheels_still_works():
    s = trimesh.creation.icosphere(3, 10)
    m = make_model([(np.asarray(s.vertices), np.asarray(s.faces), None)], 16, 1, FIT, log=lambda t: None)
    assert m.axles is None and m.loose == 0 and any("No wheels" in n for n in m.notes)


def test_bad_wheel_positions_are_refused():
    with pytest.raises(InputError, match="percent"):
        Options(style="detailed", wheels=(80, 20, 15)).check()


def test_wheels_that_cannot_be_printed_are_refused():
    with pytest.raises(InputError, match="too small"):
        make_model(load_mesh(ROOT / "examples" / "supercar.glb"), 26, 1, FIT, wheel_hint=(18, 78, 4), log=lambda t: None)


def test_colour_names():
    assert color_names(list(NAMES.values())) == list(NAMES)
    assert color_names([(.1, .075, .08), (.765, .34, .373), (.96, .7, .08)]) == ["black", "red", "yellow"]


def test_piece_trapped_between_a_hanging_group_and_its_carrier():
    # 0 stands on the ground. 1 hangs from 3. 2 rests only on 1, and 3 reaches over 2.
    from brickforge.layout import order_steps
    cells = [np.array(c) for c in ([(0, 0, 0)], [(1, 0, 0), (2, 0, 0)], [(2, 0, 1)], [(0, 0, 1), (1, 0, 1), (2, 0, 2)])]
    steps = order_steps([0, 1, 2, 2], [cells[0], cells[1] + [0, 0, 1], cells[2] + [0, 0, 1], cells[3] + [0, 0, 1]],
                        [set(), set(), {1}, {0, 1}], (3, 1, 5), over=[set(), set(), set(), {2}])
    last = steps[-1]
    assert last.parts == [3] and sorted(last.sub) == [1, 2]
