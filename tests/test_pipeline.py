"""End-to-end checks. They re-derive the facts from part positions instead of
calling the converter's own checking code."""
from collections import Counter, defaultdict
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from lxml import etree
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

from brickforge import images
from brickforge.export import MARGIN, MAX_PER_PLATE, pack
from brickforge.layout import make_layout
from brickforge.pipeline import Options, convert
from brickforge.voxelize import InputError, load_mesh, voxelize

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def car():
    f = ROOT / "examples" / "supercar.glb"
    if not f.exists():
        subprocess.run([sys.executable, str(ROOT / "examples" / "make_supercar.py")], check=True)
    return f


def cells(p):
    return {(x, y, z) for x in range(p.x, p.x + p.w) for y in range(p.y, p.y + p.d) for z in range(p.z, p.z + p.h)}


def joined(a, b):
    """b sits directly on a, or the reverse, sharing at least one stud."""
    ox = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    oy = min(a.y + a.d, b.y + b.d) - max(a.y, b.y)
    return ox > 0 and oy > 0 and (a.z + a.h == b.z or b.z + b.h == a.z)


def groups(parts, ids):
    ids, out = set(ids), []
    while ids:
        todo, seen = [ids.pop()], set()
        while todo:
            i = todo.pop()
            seen.add(i)
            for j in [j for j in ids if joined(parts[i], parts[j])]:
                ids.discard(j)
                todo.append(j)
        out.append(seen)
    return out


def check_layout(L):
    ps = L.parts
    seen = Counter(c for p in ps for c in cells(p))
    assert max(seen.values()) == 1, "parts overlap"
    assert len(groups(ps, range(len(ps)))) == 1 + L.loose
    used = [i for s in L.steps for i in s.parts + s.sub]
    assert sorted(used) == list(range(len(ps))), "each part is placed exactly once"
    # At every step the new parts must hold on to something already there, or rest on the table.
    placed = set()
    for s in L.steps:
        if s.sub:
            assert len(groups(ps, s.sub + s.parts)) == 1, "a hanging group is not one piece"
        for i in s.parts:
            assert ps[i].z == 0 or any(joined(ps[i], ps[j]) and ps[j].z < ps[i].z for j in placed), "floating part"
        if not s.blocked:
            for i in s.parts + s.sub:      # nothing already built may be in the way from above
                p = ps[i]
                assert not any(ps[j].z >= p.z + p.h and min(p.x + p.w, ps[j].x + ps[j].w) > max(p.x, ps[j].x)
                               and min(p.y + p.d, ps[j].y + ps[j].d) > max(p.y, ps[j].y) for j in placed)
        placed.update(s.parts + s.sub)


@pytest.mark.parametrize("studs,plates,colors", [(16, 1, 1), (24, 1, 2), (24, 3, 2)])
def test_car_layout_is_buildable(car, studs, plates, colors):
    g = voxelize(load_mesh(car), studs, plates, colors)
    L = make_layout(g, seconds=8)
    assert L.loose == 0
    check_layout(L)


def test_shape_is_kept():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=10)
    g = voxelize([(ball.vertices, ball.faces, None)], 20, 1)
    vol = g.solid.sum() * (3.2 / 8)                 # in cubic studs
    assert vol == pytest.approx(4 / 3 * np.pi * 10 ** 3, rel=0.03)


def test_mesh_with_a_hole_is_still_solid():
    box = trimesh.creation.box((10, 6, 6))
    keep = box.triangles_center[:, 2] > -2.9        # open bottom
    g = voxelize([(box.vertices, box.faces[keep], None)], 10, 3)
    assert g.solid.mean() > 0.9


def test_floating_wing_is_kept_and_attached():
    a = trimesh.creation.box((20, 10, 4))
    b = trimesh.creation.box((4, 10, 1.5))
    b.apply_translation((7, 0, 6))
    g = voxelize([(m.vertices, m.faces, None) for m in (a, b)], 20, 1)
    L = make_layout(g, seconds=5)
    assert L.loose == 0
    assert L.shape[2] >= 13
    check_layout(L)


def test_colour_seam_is_bridged():
    a, b = trimesh.creation.box((4, 2, 12)), trimesh.creation.box((4, 2, 12))
    b.apply_translation((4, 0, 0))
    parts = [(m.vertices, m.faces, ("face", np.tile(c, (len(m.faces), 1)))) for m, c in ((a, (1., 0, 0)), (b, (0, 0, 1.)))]
    L = make_layout(voxelize(parts, 12, 3, 2), seconds=6)
    assert L.loose == 0
    check_layout(L)


def test_output_files_match_the_model(car, tmp_path):
    r = convert(car, tmp_path, Options(studs=20, colors=2, bed=(180, 180)), log=lambda s: None)
    out = Path(r["folder"])
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    printed = 0
    for f in (out / "plates").glob("*.3mf"):
        root = etree.fromstring(zipfile.ZipFile(f).read("3D/3dmodel.model"))
        size = {}
        for o in root.iterfind(".//m:object", ns):
            v = np.array([[float(q.get(a)) for a in "xy"] for q in o.iterfind(".//m:vertex", ns)])
            size[o.get("id")] = v.max(0)
        boxes = []
        for it in root.iterfind(".//m:item", ns):
            x, y = map(float, it.get("transform").split()[9:11])
            w, d = size[it.get("objectid")]
            assert x >= MARGIN - .01 and y >= MARGIN - .01 and x + w <= 172.01 and y + d <= 172.01
            boxes.append((x, y, x + w, y + d))
        b = np.array(boxes)
        hit = ((b[:, None, 0] < b[None, :, 2]) & (b[:, None, 2] > b[None, :, 0]) &
               (b[:, None, 1] < b[None, :, 3]) & (b[:, None, 3] > b[None, :, 1]))
        assert hit.sum() == len(b), "parts overlap on the bed"
        printed += len(b)
    assert printed == r["parts"]
    for f in (out / "parts").glob("*.stl"):
        assert trimesh.load(f).is_watertight
    page = (out / "instructions.html").read_text(encoding="utf-8")
    assert not re.search(r"\{\{[A-Z]+\}\}", page)
    assert page.count('class="step"') == r["steps"]


def test_packing_refuses_oversize():
    with pytest.raises(ValueError):
        pack([("a", 300, 16)], (256, 256))


def test_plates_are_not_overfilled():
    beds = pack([(i, 8, 8) for i in range(400)], (256, 256))
    assert [len(b) for b in beds] == [MAX_PER_PLATE, MAX_PER_PLATE, 400 - 2 * MAX_PER_PLATE]


def _picture(path, draw, size=(400, 200)):
    im = Image.new("RGB", size, "white")
    draw(ImageDraw.Draw(im))
    im.save(path)
    return path


def test_three_views_give_the_right_proportions(tmp_path):
    side = _picture(tmp_path / "s.png", lambda d: d.rectangle((50, 50, 349, 149), fill="red"))
    front = _picture(tmp_path / "f.png", lambda d: d.rectangle((50, 50, 199, 149), fill="red"))
    v = images.from_views(side, front)[0][0]
    ext = np.ptp(v, axis=0)
    assert ext[1] / ext[0] == pytest.approx(0.5, abs=.03) and ext[2] / ext[0] == pytest.approx(1 / 3, abs=.03)


def test_bad_inputs_get_plain_messages(tmp_path):
    noise = tmp_path / "n.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8)).save(noise)
    with pytest.raises(InputError, match="background"):
        convert(noise, tmp_path, Options(flat=True), log=lambda s: None)
    blocks = np.random.default_rng(1).integers(0, 255, (10, 10, 3), np.uint8).repeat(30, 0).repeat(30, 1)
    Image.fromarray(blocks).save(noise)
    with pytest.raises(InputError, match="background"):
        convert(noise, tmp_path, Options(flat=True), log=lambda s: None)
    bad = tmp_path / "b.stl"
    bad.write_bytes(b"not a model")
    with pytest.raises(InputError):
        convert(bad, tmp_path, log=lambda s: None)
    with pytest.raises(InputError, match="not supported"):
        convert(tmp_path / "x.docx", tmp_path, log=lambda s: None)
