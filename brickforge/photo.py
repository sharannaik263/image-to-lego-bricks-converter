"""One photo to a full 3D shape, using the AI model installed in ai/."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
import trimesh

from .voxelize import InputError

AI = Path(__file__).resolve().parents[1] / "ai"
PY = AI / "env" / "Scripts" / "python.exe"


def available() -> bool:
    return PY.is_file() and (AI / "models" / "triposr" / "model.ckpt").is_file() and (AI / "TripoSR" / "tsr").is_dir()


def from_photo(path, work: Path, mirror: bool = True, log=print):
    """Mesh parts, z up, lined up with the brick grid."""
    if not available():
        raise InputError("The photo model is not installed.")
    out, cut = Path(work) / "photo_mesh.ply", Path(work) / "photo_cutout.png"
    out.unlink(missing_ok=True)
    log("Imagining the 3D shape from the photo")
    try:
        r = subprocess.run([str(PY), str(AI / "photo_to_mesh.py"), str(Path(path).resolve()), str(out.resolve()),
                            "--cutout", str(cut.resolve())], capture_output=True, text=True, timeout=1200,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise InputError("The photo model took over 20 minutes and was stopped.") from None
    if "NOSUBJECT" in r.stderr:
        raise InputError("No clear subject was found in the photo. Try one where the whole object is visible.")
    if r.returncode or not out.is_file():
        print(r.stdout, r.stderr)
        raise InputError("The photo model failed: " + ((r.stderr or r.stdout).strip().splitlines() or ["no message"])[-1])
    m = trimesh.load(out, process=False)
    v, f = np.asarray(m.vertices, float), np.asarray(m.faces)
    c = np.asarray(m.visual.vertex_colors)[:, :3].astype(float) / 255
    v, f, c = main_piece(v, f, c)
    return [straighten(v, f, c, mirror)]


def straighten(v, f, c, mirror=True):
    """Stand the shape on the ground, line it up with the grid and optionally make
    it symmetric. Returns one mesh part."""
    camera = np.array([1.0, 0, 0])          # the model always looks along -x
    r = level(v)
    v, camera = v @ r.T, r @ camera
    r = square_up(v)
    v, camera = v @ r.T, r @ camera
    if mirror:
        r, offset = symmetry(v)
        v, camera = v @ r.T, r @ camera
        v[:, 1] -= offset
        v, f, c = mirrored(v, f, c, 1 if camera[1] >= 0 else -1)
    if camera[0] > 0:                        # the end facing the camera goes on the left, like other pictures
        v = v * [-1, -1, 1]
    return v, f, ("face", c[f].mean(1))


def _rot(axis, degrees):
    return trimesh.transformations.rotation_matrix(np.radians(degrees), axis)[:3, :3]


def main_piece(v, f, c):
    """Drop floating specks the model sometimes invents."""
    n = len(v)
    e = np.vstack([f[:, :2], f[:, 1:]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(n, n)), directed=False)
    size = np.bincount(lab)
    keep = size[lab] > size.max() * 0.02
    new = np.cumsum(keep) - 1
    f = f[keep[f].all(1)]
    return v[keep], new[f], c[keep]


def level(v, limit=32):
    """Rotation that puts the shape on its feet. Photos taken from above make the
    model tilt; the right tilt is the one with the widest footprint on the ground."""
    hull = ConvexHull(v)
    h = v[hull.vertices]
    size = np.ptp(h, axis=0).max()

    def footprint(pitch, roll):
        q = h @ (_rot((0, 1, 0), pitch) @ _rot((1, 0, 0), roll)).T
        low = q[q[:, 2] < q[:, 2].min() + 0.015 * size][:, :2]
        if len(low) < 3 or np.linalg.matrix_rank(low - low[0], tol=1e-6 * size) < 2:
            return 0.0
        # Prefer small corrections when the footprints are about equal.
        return ConvexHull(low).volume * (1 - 0.006 * np.hypot(pitch, roll))

    # A resting object touches the ground with a face of its hull, so try those faces.
    n = np.unique(np.round(hull.equations[:, :3], 3), axis=0)
    roll = np.degrees(np.arctan2(-n[:, 1], -n[:, 2]))
    pitch = np.degrees(np.arctan2(n[:, 0], np.hypot(n[:, 1], n[:, 2])))
    ok = np.hypot(pitch, roll) <= limit
    best = (footprint(0, 0) * 1.1, 0.0, 0.0)
    for p, r in zip(pitch[ok], roll[ok]):
        best = max(best, (footprint(p, r), float(p), float(r)))
    return _rot((0, 1, 0), best[1]) @ _rot((1, 0, 0), best[2])


def square_up(v):
    """Rotation about the vertical that fits the tightest box, longest side on x."""
    p = v[:, :2]
    hull = p[ConvexHull(p).vertices]
    best = None
    for a in np.arange(0, 180, 0.5):
        q = hull @ _rot((0, 0, 1), a)[:2, :2].T
        w, d = np.ptp(q, axis=0)
        if w >= d and (best is None or w * d < best[0]):
            best = (w * d, a)
    return _rot((0, 0, 1), best[1])


def symmetry(v, samples=2500):
    """Rotation about the vertical, and y offset, of the best left/right mirror plane."""
    rng = np.random.default_rng(0)
    p = v[rng.choice(len(v), min(samples, len(v)), replace=False)]
    size = np.ptp(p, axis=0).max()

    def error(angle, y):
        q = p @ _rot((0, 0, 1), angle).T
        d, _ = cKDTree(q).query(q * [1, -1, 1] + [0, 2 * y, 0])
        return float(np.minimum(d, 0.1 * size).mean())

    best = None
    for base in (0, 90):
        for a in np.arange(base - 16, base + 17, 4):
            q = p @ _rot((0, 0, 1), a).T
            mid = (q[:, 1].min() + q[:, 1].max()) / 2
            for y in mid + size * np.arange(-.06, .061, .02):
                e = error(a, y)
                if best is None or e < best[0]:
                    best = (e, a, y)
    for da, dy in ((1.5, .008), (.5, .003)):
        _, a0, y0 = best
        for a in a0 + da * np.arange(-2, 3):
            for y in y0 + dy * size * np.arange(-2, 3):
                best = min(best, (error(a, y), a, y))
    return _rot((0, 0, 1), best[1]), best[2]


def mirrored(v, f, c, side):
    """Keep the half on `side` of y=0 and reflect it."""
    keep = (v[f][:, :, 1] * side > 0).any(1)
    f = f[keep]
    v = v.copy()
    v[:, 1] = side * np.maximum(v[:, 1] * side, 0)     # triangles that cross end on the plane
    n = len(v)
    return (np.vstack([v, v * [1, -1, 1]]), np.vstack([f, f[:, ::-1] + n]), np.vstack([c, c]))
