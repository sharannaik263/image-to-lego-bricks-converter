"""Turn a mesh into a grid of brick-sized cells.

The grid is (x, y, z) with x/y in studs and z in plates (or bricks when
`layer_plates` is 3). Meshes from the internet are often not watertight, so the
solid is found by densely sampling the surface on a finer grid and flood-filling
the outside, not by trusting the mesh's inside/outside.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
import trimesh

from .geometry import PITCH, PLATE_H

DEFAULT_COLOR = (0.93, 0.70, 0.13)
Y_UP = {".glb", ".gltf", ".obj"}


@dataclass
class Grid:
    solid: np.ndarray                 # bool (nx, ny, nz)
    color: np.ndarray                 # int, palette index; -1 = hidden, any colour
    palette: list                     # [(r, g, b) 0..1]
    layer_plates: int = 1
    notes: list = field(default_factory=list)


class InputError(ValueError):
    """A problem with the user's file, phrased so it can be shown to them."""


def load_mesh(path, up: str = "auto", turn: int = 0):
    """Returns (vertices, faces, face_colors, sampler), z up, longest side on x.

    `face_colors` is None when the file has no colour information.
    """
    path = Path(path)
    try:
        scene = trimesh.load(path, force="scene")
        geoms = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    except Exception as e:  # trimesh raises many different types on bad files
        raise InputError(f"Could not read {path.name}: {e}") from e
    if not geoms:
        raise InputError(f"{path.name} contains no 3D surface.")

    if up == "auto":
        up = "y" if path.suffix.lower() in Y_UP else "z"
    rot = np.eye(3)
    if up == "y":
        rot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    elif up == "x":
        rot = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    pts = np.vstack([g.vertices for g in geoms]) @ rot.T
    ext = np.ptp(pts, axis=0)
    if not np.all(np.isfinite(ext)) or ext.max() <= 0 or ext[2] <= 0:
        raise InputError(f"{path.name} is flat or empty, so it has no volume to build.")
    if ext[1] > ext[0] * 1.001:
        turn += 90
    a = math.radians(turn)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rot = rz @ rot
    parts = []
    for g in geoms:
        parts.append((np.asarray(g.vertices) @ rot.T, np.asarray(g.faces), _color_source(g)))
    return parts


def _color_source(g):
    vis = g.visual
    img = None
    if vis.kind == "texture" and getattr(vis, "uv", None) is not None:
        mat = vis.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is not None:
        return ("tex", np.asarray(img.convert("RGB"), float) / 255, np.asarray(vis.uv))
    mat = getattr(vis, "material", None)
    base = getattr(mat, "baseColorFactor", None)
    if base is None and mat is not None and not hasattr(mat, "baseColorFactor"):
        base = getattr(mat, "diffuse", None)
    if base is not None:
        c = np.asarray(base, float)[:3]
        c = c / 255 if c.max() > 1 else c
        return ("face", np.tile(c, (len(g.faces), 1)))
    if vis.kind is None:
        return None
    try:
        cv = vis.to_color() if vis.kind == "texture" else vis
        return ("face", np.asarray(cv.face_colors)[:, :3].astype(float) / 255)
    except Exception:
        return None


def _sample(verts, faces, spacing, rng):
    """Surface points dense enough to leave no hole at `spacing`."""
    tri = verts[faces]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.linalg.norm(np.cross(e1, e2), axis=1) / 2
    want = area / spacing ** 2 * 14
    n = np.floor(want).astype(int) + (rng.random(len(want)) < (want % 1))
    fi = np.repeat(np.arange(len(faces)), n)
    r1, r2 = np.sqrt(rng.random(len(fi))), rng.random(len(fi))
    bary = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
    pts = np.einsum("ij,ijk->ik", bary, tri[fi])
    # Slivers can receive no random point; their corners close the gap.
    k = len(faces)
    corner = np.zeros((k * 3, 3))
    corner[np.arange(k * 3), np.tile([0, 1, 2], k)] = 1
    cf = np.repeat(np.arange(k), 3)
    pts = np.vstack([pts, np.einsum("ij,ijk->ik", corner, tri[cf])])
    return pts, np.concatenate([fi, cf]), np.vstack([bary, corner])


def _colors_at(src, faces, fi, bary):
    if src is None:
        return np.tile(DEFAULT_COLOR, (len(fi), 1))
    if src[0] == "face":
        return src[1][fi]
    _, img, uv = src
    p = np.einsum("ij,ijk->ik", bary, uv[faces[fi]]) % 1.0
    h, w = img.shape[:2]
    x = np.minimum((p[:, 0] * w).astype(int), w - 1)
    y = np.minimum(((1 - p[:, 1]) * h).astype(int), h - 1)
    return img[y, x]


def voxelize(parts, studs: int = 24, layer_plates: int = 1, colors: int = 1,
             threshold: float = 0.45, sub: int = 6, seed: int = 0) -> Grid:
    """`studs` is the length of the model's longest side, in studs."""
    notes = []
    allv = np.vstack([p[0] for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    size = (hi - lo)
    unit = size.max() / studs                      # model units per stud
    cell = np.array([unit, unit, unit * PLATE_H * layer_plates / PITCH])
    dims = np.maximum(np.ceil(size / cell - 0.02).astype(int), 1)
    # Same fine step in all axes, a whole number of steps per cell.
    subs = np.array([sub, sub, max(2, round(sub * cell[2] / unit))])
    fine = cell / subs
    pad = 1
    origin = (lo + hi) / 2 - dims * cell / 2
    origin[2] = lo[2]                              # sit on the ground
    fdims = dims * subs + 2 * pad

    rng = np.random.default_rng(seed)
    P, C = [], []
    for verts, faces, src in parts:
        p, fi, bary = _sample(verts, faces, fine.min(), rng)
        P.append(p)
        C.append(_colors_at(src, faces, fi, bary))
    P, C = np.vstack(P), np.vstack(C)

    idx = np.clip(np.floor((P - origin) / fine).astype(int) + pad, pad, fdims - pad - 1)
    shell = np.zeros(fdims, bool)
    shell[tuple(idx.T)] = True
    filled = ndimage.binary_fill_holes(shell)
    if filled.sum() < shell.sum() * 1.15:
        # The surface leaks. Call a cell inside if surface lies on both sides of
        # it along at least two of the three axes.
        votes = np.zeros(fdims, np.uint8)
        for ax in range(3):
            fwd = np.maximum.accumulate(shell, axis=ax)
            bwd = np.flip(np.maximum.accumulate(np.flip(shell, ax), axis=ax), ax)
            votes += (fwd & bwd)
        closed = votes >= 2
        if closed.sum() > filled.sum() * 1.3:
            filled = closed | shell
            notes.append("The mesh has holes in it; the inside was estimated.")
    # The sampled shell is centred on the surface, so it sticks out half a step.
    core = filled & ~shell
    w = core + 0.5 * (filled & shell)
    w = w[pad:-pad, pad:-pad, pad:-pad].reshape(
        dims[0], subs[0], dims[1], subs[1], dims[2], subs[2])
    cover = w.mean(axis=(1, 3, 5))
    solid = cover >= threshold
    if not solid.any():
        raise InputError("Nothing is thick enough to become a brick at this size. "
                         "Use more studs.")
    solid, posts, dropped = _attach_floating(solid, layer_plates)
    if posts:
        notes.append(f"Added {posts} cell(s) of support post to hold floating pieces "
                     "(their real supports are thinner than a stud).")
    if dropped:
        notes.append(f"Dropped {dropped} cell(s) that were not attached to the main shape.")
    # Trim empty borders (the model may lose a thin edge to the threshold).
    where = np.argwhere(solid)
    a, b = where.min(0), where.max(0) + 1
    solid = solid[a[0]:b[0], a[1]:b[1], a[2]:b[2]]

    palette, color = _color_cells(P, C, origin + a * cell, cell, solid, colors)
    return Grid(solid, color, palette, layer_plates, notes)


def _attach_floating(solid, layer_plates):
    """Connect pieces that float free of the main shape (wings, mirrors) with
    one-stud posts. Specks are dropped. Returns solid, cells added, cells dropped."""
    solid = solid.copy()
    added = dropped = 0
    while True:
        lab, n = ndimage.label(solid)
        if n <= 1:
            return solid, added, dropped
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        main = counts.argmax()
        k = min((i for i in range(1, n + 1) if i != main), key=lambda i: -counts[i])
        piece = lab == k
        if counts[k] < 3:
            solid[piece] = False
            dropped += int(counts[k])
            continue
        # Straight up or down is best: every (x, y) where the piece faces the main shape.
        posts = []
        for x, y in np.argwhere(piece.any(2) & (lab == main).any(2)):
            pz, mz = np.flatnonzero(piece[x, y]), np.flatnonzero(lab[x, y] == main)
            gap = np.abs(pz[:, None] - mz[None])
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            lo, hi = sorted((int(pz[i]), int(mz[j])))
            if not solid[x, y, lo + 1:hi].any():
                posts.append((hi - lo - 1, int(x), int(y), lo, hi))
        if posts:
            low = min(p[0] for p in posts)
            best = [p for p in posts if p[0] == low]
            # One post near each end of the piece.
            along_x = np.ptp([p[1] for p in best]) > np.ptp([p[2] for p in best])
            best = sorted(best, key=lambda p: (p[1], p[2]) if along_x else (p[2], p[1]))
            m = len(best) // 5
            for g, x, y, lo, hi in {best[m], best[-1 - m]}:
                solid[x, y, lo:hi + 1] = True
                added += g
            continue
        # Otherwise walk from the closest cell of the piece to the main shape.
        scale = np.array([1, 1, 0.4 * layer_plates])
        a, b = np.argwhere(piece), np.argwhere(lab == main)
        d, nn = cKDTree(b * scale).query(a * scale)
        p, q = a[d.argmin()].copy(), b[nn[d.argmin()]]
        for ax in (2, 0, 1):
            while p[ax] != q[ax]:
                p[ax] += np.sign(q[ax] - p[ax])
                added += int(not solid[tuple(p)])
                solid[tuple(p)] = True


def visible(solid):
    """Cells with at least one open face."""
    return solid & ~ndimage.binary_erosion(solid)


def _color_cells(P, C, origin, cell, solid, n):
    color = np.full(solid.shape, -1, int)
    surf = np.argwhere(visible(solid))
    if n <= 1:
        color[tuple(surf.T)] = 0
        # The colour covering most of the surface.
        q = np.round(C * 15).astype(int)
        _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        return [tuple(C[inv.ravel() == cnt.argmax()].mean(0))], color
    # Average the samples nearest to each visible cell, then cluster the cells.
    centers = (origin + (surf + 0.5) * cell) / cell
    tree = cKDTree(P / cell)
    _, nn = tree.query(centers, k=min(24, len(P)))
    nn = nn.reshape(len(surf), -1)
    return color_palette(np.median(C[nn], axis=1), surf, solid.shape, n)


def color_palette(med, surf, shape, n):
    """Reduce the colours `med` of the cells `surf` to n. Returns palette, index grid."""
    color = np.full(shape, -1, int)
    lab_c = perceptual(med)
    uniq = np.unique(np.round(med, 3), axis=0)
    if len(uniq) <= n:
        pal = perceptual(uniq)
    else:
        best = None
        for seed in range(6):
            cand, lab = kmeans2(lab_c, n, minit="++", seed=seed, iter=30)
            err = ((lab_c - cand[lab]) ** 2).sum()
            if best is None or err < best[0]:
                best = (err, cand)
        pal = best[1]
        lab = ((lab_c[:, None] - pal[None]) ** 2).sum(2).argmin(1)
        # Cells on a colour border blend both colours; the median ignores them.
        pal = np.array([np.median(lab_c[lab == k], axis=0) if (lab == k).any() else pal[k] for k in range(len(pal))])
    lab = _smooth_labels(lab_c, pal, surf, shape)
    # Most used colour first: hidden parts are printed in it.
    used = np.array(sorted(np.unique(lab), key=lambda k: -(lab == k).sum()))
    rank = np.zeros(len(pal), int)
    rank[used] = np.arange(len(used))
    color[tuple(surf.T)] = rank[lab]
    # Slightly above the median, because shading only ever darkens a colour.
    return [tuple(np.clip(np.percentile(med[lab == k], 65, axis=0), 0, 1)) for k in used], color


def perceptual(rgb):
    """CIELAB with lightness halved, so a colour in shadow stays the same colour."""
    c = np.clip(rgb, 0, 1)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.column_stack([0.5 * (116 * f[:, 1] - 16), 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def _smooth_labels(c, pal, surf, shape, weight=0.6):
    """Nearest palette colour, but a cell that could be either follows its
    neighbours. Blotches would otherwise become lots of 1x1 parts."""
    d = ((c[:, None] - pal[None]) ** 2).sum(2)
    if len(pal) < 2:
        return d.argmin(1)
    gaps = ((pal[:, None] - pal[None]) ** 2).sum(2)
    cost = d / gaps[gaps > 0].min() if (gaps > 0).any() else d
    lab = cost.argmin(1)
    kernel = np.ones((3, 3, 3))
    for _ in range(6):
        votes = np.zeros((len(pal), *shape), np.float32)
        votes[(lab, *surf.T)] = 1
        near = np.stack([ndimage.convolve(v, kernel, mode="constant")[tuple(surf.T)] for v in votes], 1)
        near[np.arange(len(lab)), lab] -= 1
        new = (cost - weight * near / np.maximum(near.sum(1, keepdims=True), 1)).argmin(1)
        if (new == lab).all():
            break
        lab = new
    return lab


def flat_base(grid: Grid, layers: int = 4) -> Grid:
    """Cut stray bumps off the underside. If the lowest layer is too small to stand
    on but one just above it is not, the model starts at that one."""
    span = np.array([np.ptp(np.flatnonzero(grid.solid.any((1, 2)))) + 1, np.ptp(np.flatnonzero(grid.solid.any((0, 2)))) + 1])
    for z in range(min(layers + 1, grid.solid.shape[2])):
        at = np.argwhere(grid.solid[:, :, z])
        if len(at) and (np.ptp(at, axis=0) + 1 >= 0.5 * span).all():
            break
    else:
        return grid
    if z == 0:
        return grid
    solid, _, _ = _attach_floating(grid.solid[:, :, z:], grid.layer_plates)
    return Grid(solid, np.where(solid, grid.color[:, :, z:], -1), grid.palette, grid.layer_plates,
                grid.notes + [f"Trimmed {int(grid.solid[:, :, :z].sum())} cell(s) from the underside so the model stands flat."])


def hollow(grid: Grid, wall: int = 2) -> Grid:
    """Remove hidden cells more than `wall` studs from the outside."""
    k = max(1, round(6 / grid.layer_plates))        # roof and floor: 2 bricks
    s = np.pad(grid.solid, ((wall, wall), (wall, wall), (k, k)))
    core = ndimage.binary_erosion(s, np.ones((2 * wall + 1, 2 * wall + 1, 2 * k + 1)))
    core = core[wall:-wall, wall:-wall, k:-k]
    # Leave 2x2 pillars so wide roofs are held up from below.
    x, y = np.indices(core.shape[:2])
    pillar = (x % 6 < 2) & (y % 6 < 2)
    core &= ~pillar[:, :, None]
    solid = grid.solid & ~core
    return Grid(solid, np.where(solid, grid.color, -1), grid.palette,
                grid.layer_plates, grid.notes + [f"Hollowed out {int(core.sum())} hidden cells."])
