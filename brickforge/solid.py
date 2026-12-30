"""A clean solid in millimetres from whatever mesh came in, and finding its wheels."""
from __future__ import annotations

from dataclasses import dataclass

from manifold3d import Manifold, Mesh, OpType
import numpy as np
from scipy import ndimage
import trimesh

from .voxelize import InputError, _colors_at, _sample


@dataclass
class Axles:
    front: float        # x of each axle, mm
    rear: float
    radius: float
    width: float        # tyre width, mm


@dataclass
class Body:
    solid: Manifold
    points: np.ndarray  # surface samples with their colours, for colouring the parts
    colors: np.ndarray


def build_body(parts, length: float, organic: bool = False) -> Body:
    """x from 0 to `length`, y centred on 0, z from 0 up. `organic` meshes (from the
    photo model) are always rebuilt and smoothed."""
    allv = np.vstack([p[0] for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    k = length / (hi - lo)[0]
    shift = np.array([lo[0], (lo[1] + hi[1]) / 2, lo[2]])
    parts = [((v - shift) * k, f, c) for v, f, c in parts]
    rng = np.random.default_rng(0)
    step = max(0.6, length / 420)
    P, C = [], []
    for v, f, src in parts:
        p, fi, bary = _sample(v, f, step, rng)
        P.append(p)
        C.append(_colors_at(src, f, fi, bary))
    P, C = np.vstack(P), np.vstack(C)
    solid = None if organic else _exact(parts)
    if solid is None:
        solid = _rebuild(P, step, 1.3 if organic else 0.7)
    return Body(solid, P, C)


def _exact(parts):
    """The mesh as it is, when it is properly closed."""
    out = []
    for v, f, _ in parts:
        m = trimesh.Trimesh(v, f)             # merges shared corners
        for piece in m.split(only_watertight=False) if len(f) < 400_000 else [m]:
            if not piece.is_watertight:
                return None
            if piece.volume < 0:
                piece.invert()
            s = Manifold(Mesh(np.asarray(piece.vertices, np.float32), np.asarray(piece.faces, np.uint32)))
            if s.is_empty() or s.volume() <= 0:
                return None
            out.append(s)
    return Manifold.batch_boolean(out, OpType.Add) if out else None


def _rebuild(points, step, sigma):
    from skimage import measure
    pad = 5
    lo = points.min(0) - pad * step
    dims = np.ceil((points.max(0) - lo) / step).astype(int) + pad
    shell = np.zeros(dims, bool)
    shell[tuple(np.floor((points - lo) / step).astype(int).T)] = True
    filled = ndimage.binary_fill_holes(shell)
    if filled.sum() < shell.sum() * 1.3:
        filled = ndimage.binary_fill_holes(ndimage.binary_closing(shell, iterations=4)) | shell
    # The sampled shell straddles the surface, so take half a step back off.
    field = ndimage.gaussian_filter(filled.astype(np.float32) - 0.5 * (shell & filled), sigma)
    v, f, _, _ = measure.marching_cubes(field, 0.5)
    v = (v + 0.5) * step + lo
    m = Manifold(Mesh(v.astype(np.float32), f[:, ::-1].astype(np.uint32)))
    if m.is_empty():
        raise InputError("The shape could not be turned into a solid.")
    if m.volume() < 0:
        m = Manifold(Mesh(v.astype(np.float32), f.astype(np.uint32)))
    pieces = sorted(m.decompose(), key=lambda s: -s.volume())
    keep = [p for p in pieces if p.volume() > 0.002 * pieces[0].volume()]
    return Manifold.batch_boolean(keep, OpType.Add).simplify(0.05)


def side_maps(body: Body, step: float):
    """Pictures of the side: how far out the surface is, and its colour. [x, z]"""
    p, c = body.points, body.colors
    size = np.ceil((p.max(0)[[0, 2]]) / step).astype(int) + 1
    ix = np.clip((p[:, [0, 2]] / step).astype(int), 0, size - 1)
    out = np.abs(p[:, 1])
    order = np.argsort(out)
    depth = np.zeros(size)
    color = np.ones((*size, 3))
    depth[tuple(ix[order].T)] = out[order]
    color[tuple(ix[order].T)] = c[order]
    return depth, color, depth > 0


def find_axles(body: Body, log=lambda s: None) -> Axles | None:
    """Two circles of one size standing on the ground, seen from the side. A tyre
    shows as an edge, in colour or in depth, along the upper part of its circle."""
    p = body.points
    L, W, H = p[:, 0].max(), 2 * np.abs(p[:, 1]).max(), p[:, 2].max()
    step = L / 240
    depth, color, seen = side_maps(body, step)
    near = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    grey = ndimage.gaussian_filter(color[tuple(near)].mean(2), 1.2)
    rel = ndimage.gaussian_filter(np.where(seen, depth, 0) / (W / 2), 1.2)
    ang = np.radians(np.arange(8, 173, 4))
    dx, dz = np.cos(ang), np.sin(ang)

    def at(img, x, z):
        return ndimage.map_coordinates(img, [x / step, z / step], order=1, mode="nearest")

    radii = np.arange(0.05, 0.125, 0.0025) * L
    xs = np.arange(0.06, 0.94, 0.004) * L
    score = np.full((len(radii), len(xs)), -1.0)
    d = 0.012 * L
    for i, r in enumerate(radii):
        if 2 * r > 0.95 * H:
            break
        X, Z = xs[:, None] + r * dx, r + r * dz
        n = np.broadcast_to(dz, X.shape)
        # Darker inside than outside, or a step in depth; judged by how much of the arc shows it.
        jump = at(grey, X + d * dx, Z + d * n) - at(grey, X - d * dx, Z - d * n)
        # A step in depth, minus what a smoothly curved surface would show anyway.
        r3, r1, l1, l3 = (at(rel, X + k * d * dx, Z + k * d * n) for k in (3, 1, -1, -3))
        step_d = np.clip(np.abs(r1 - l1) - 0.75 * np.maximum(np.abs(r3 - r1), np.abs(l1 - l3)), 0, None)
        edge = np.clip(jump / 0.25, 0, 1) + 0.6 * np.clip(step_d / 0.08, 0, 1)
        ring = np.radians(np.arange(0, 360, 15))
        dark = 1 - at(grey, xs[:, None] + .85 * r * np.cos(ring), np.broadcast_to(r + .85 * r * np.sin(ring), (len(xs), len(ring))))
        # The weakest third counts most: a vent or a shadow only matches part of the circle.
        third = np.stack([q.mean(1) for q in np.array_split(edge, 3, axis=1)])
        sector = np.stack([q.mean(1) for q in np.array_split(dark, 6, axis=1)])
        score[i] = 0.4 * edge.mean(1) + 0.8 * third.min(0) + 0.2 * dark.mean(1) + 0.4 * sector.min(0)
    best = None
    for i, r in enumerate(radii):
        a, b = np.where(xs < 0.45 * L, score[i], -1), np.where(xs > 0.55 * L, score[i], -1)
        s = min(a.max(), b.max()) + 0.5 * (a.max() + b.max())
        if best is None or s > best[0]:
            best = (s, float(xs[a.argmax()]), float(xs[b.argmax()]), float(r))
    s, x1, x2, r = best
    log(f'wheel score {s:.2f}')
    if s < 0.93:
        return None
    return Axles(x1, x2, r, float(0.14 * W))
