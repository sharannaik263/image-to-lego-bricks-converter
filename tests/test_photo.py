"""The photo step. All but the last test use made-up shapes, not the AI model."""
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

from brickforge import images, photo
from brickforge.app import State
from brickforge.pipeline import Options, convert, set_proportions
from brickforge.voxelize import Grid, InputError, flat_base, load_mesh, voxelize


def toy_car():
    """10 x 4 x 2.5 symmetric wedge on a flat base, coloured red with a blue left (+y) side."""
    m = trimesh.convex.convex_hull([(x, s * w, z) for x, w, z in
                                    [(0, 1.6, 0), (10, 2, 0), (0, 1.6, .8), (10, 2, 1.8), (5, 1.4, 2.5), (8, 1.4, 2.5)]
                                    for s in (-1, 1)])
    for _ in range(4):
        m = m.subdivide()
    v = np.asarray(m.vertices)
    c = np.where(v[:, 1:2] > 0.01, [[0, 0, 1.]], [[1., 0, 0]])
    return v, np.asarray(m.faces), c


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (35, 15, 0), (-50, 20, 6), (120, -12, -8)])
def test_tilted_shape_is_put_upright_and_straight(yaw, pitch, roll):
    v, f, c = toy_car()
    r = photo._rot((0, 0, 1), yaw) @ photo._rot((0, 1, 0), pitch) @ photo._rot((1, 0, 0), roll)
    out, _, _ = photo.straighten(v @ r.T, f, c, mirror=False)
    assert np.ptp(out, axis=0) == pytest.approx([10, 4, 2.5], rel=0.04)
    low = out[out[:, 2] < out[:, 2].min() + 0.1]
    assert np.ptp(low[:, 0]) > 9, "not standing on its base"


@pytest.mark.parametrize("yaw", [35, -35])
def test_mirroring_keeps_the_side_the_camera_saw(yaw):
    v, f, c = toy_car()
    r = photo._rot((0, 0, 1), yaw)
    seen_y = (r.T @ [1, 0, 0])[1]              # which side of the car faces the camera
    _, _, (_, fc) = photo.straighten(v @ r.T, f, c)
    want = [0, 0, 1] if seen_y > 0 else [1, 0, 0]
    assert (np.abs(fc - want).max(1) < .01).mean() > 0.9


def test_mirrored_shape_is_symmetric_and_solid():
    v, f, c = toy_car()
    part = photo.straighten(v @ photo._rot((0, 0, 1), 30).T, f, c)
    g = voxelize([part], 20, 1)
    assert (g.solid == g.solid[:, ::-1]).mean() > 0.98
    assert g.solid.sum() * .4 / 8 == pytest.approx(trimesh.Trimesh(v, f).volume, rel=0.1)


def test_specks_are_removed():
    v, f, c = toy_car()
    s = trimesh.creation.icosphere(1, 0.1)
    v2 = np.vstack([v, s.vertices + [0, 0, 9]])
    f2, c2 = np.vstack([f, s.faces + len(v)]), np.vstack([c, np.zeros((len(s.vertices), 3))])
    out, faces, _ = photo.main_piece(v2, f2, c2)
    assert len(out) == len(v) and faces.max() < len(v)


def test_real_size_sets_proportions():
    v, f, c = toy_car()
    out = set_proportions([(v, f, None)], (203, 478, 114))[0][0]
    e = np.ptp(out, axis=0)
    assert e / e[0] == pytest.approx([1, 203 / 478, 114 / 478])
    assert State._size("478 x 203 x 114 cm") == (478, 203, 114)
    assert State._size("4.78, 2.03, 1.14") == (4.78, 2.03, 1.14)
    assert State._size("  ") is None
    with pytest.raises(InputError):
        State._size("478 x 203")
    with pytest.raises(InputError):
        Options(real_size=(1, 0, 2)).check()


def test_blotchy_shading_gives_two_clean_colours():
    b = trimesh.creation.box((12, 6, 6))
    for _ in range(5):
        b = b.subdivide()
    ctr, rng = b.triangles_center, np.random.default_rng(0)
    base = np.where(ctr[:, :1] < 2, [[.85, .2, .2]], [[.12, .12, .12]])
    fc = np.clip(base * rng.uniform(.6, 1.1, (len(ctr), 1)), 0, 1)
    g = voxelize([(b.vertices, b.faces, ("face", fc))], 12, 1, 2)
    c = g.color
    for half in (c[:7], c[9:]):
        shown = half[half >= 0]
        assert (shown == np.bincount(shown).argmax()).mean() > 0.99


def test_false_feet_are_trimmed_but_real_ones_kept():
    s = np.zeros((20, 10, 8), bool)
    s[:, :, 2:] = True
    s[4:6, 1:9:7, 0:2] = True                 # two bumps under the front only
    g = flat_base(Grid(s, np.where(s, 0, -1), [(1, 0, 0)]))
    assert g.solid.shape[2] == 6 and g.solid.all()
    s[15:17, 1:9:7, 0:2] = True               # now it stands on four feet
    assert flat_base(Grid(s, np.where(s, 0, -1), [(1, 0, 0)])).solid.shape[2] == 8


def test_saved_shape_opens_upright(tmp_path):
    v, f, c = toy_car()
    images.parts_to_mesh([(v, f, ("face", c[f].mean(1)))]).export(tmp_path / "a.glb")
    again = np.vstack([p[0] for p in load_mesh(tmp_path / "a.glb")])
    assert np.ptp(again, axis=0) == pytest.approx([10, 4, 2.5], rel=1e-3)


@pytest.mark.skipif(not photo.available(), reason="photo model not installed")
def test_ai_model_makes_a_buildable_shape(tmp_path):
    im = Image.new("RGBA", (400, 300))
    d = ImageDraw.Draw(im)                      # a simple shaded crate seen from a corner
    d.polygon([(60, 110), (200, 160), (200, 270), (60, 210)], fill=(200, 60, 50, 255))
    d.polygon([(200, 160), (340, 110), (340, 210), (200, 270)], fill=(150, 40, 35, 255))
    d.polygon([(60, 110), (200, 60), (340, 110), (200, 160)], fill=(235, 90, 80, 255))
    im.save(tmp_path / "crate.png")
    r = convert(tmp_path / "crate.png", tmp_path, Options(studs=10, detail="chunky"), log=lambda s: None)
    assert r["loose"] == 0 and r["parts"] > 5
    assert (tmp_path / "crate" / "generated_shape.glb").is_file()
