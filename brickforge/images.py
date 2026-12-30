"""Pictures to a 3D shape, without any AI model.

Two or three views (side + front and/or top) are cut out and intersected, which
suits cars, planes, buildings and characters at brick resolution. One picture on
its own has no depth information, so it becomes a flat standing figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
import trimesh

from .voxelize import InputError

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RES = 160     # steps along the longest side


def cutout(path, tolerance: float = 0.12):
    """(mask, rgb) cropped to the subject. Needs a transparent or fairly plain background."""
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    except Exception as e:
        raise InputError(f"Could not read the picture {Path(path).name}: {e}") from e
    im.thumbnail((900, 900))
    a = np.asarray(im, float) / 255
    rgb, alpha = a[..., :3], a[..., 3]
    if (alpha < 0.5).mean() > 0.02:
        mask = alpha >= 0.5
    else:
        busy = InputError(f"The background of {Path(path).name} is too busy to separate from the "
                          "subject. Use a picture with a plain or transparent background.")
        rgb_s = ndimage.gaussian_filter(rgb, (1, 1, 0))
        edge = np.concatenate([rgb_s[0], rgb_s[-1], rgb_s[:, 0], rgb_s[:, -1]])
        bg = np.median(edge, axis=0)
        if (np.linalg.norm(edge - bg, axis=1) > 2 * tolerance).mean() > 0.35:
            raise busy
        like = np.linalg.norm(rgb_s - bg, axis=2) < tolerance
        lab, _ = ndimage.label(like)
        rim = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        mask = ~np.isin(lab, rim[rim > 0])      # background = plain areas touching the border
        if np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean() > 0.35:
            raise busy
    mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask, np.ones((3, 3)))
    if n == 0:
        raise InputError(f"No subject found in {Path(path).name}.")
    size = np.bincount(lab.ravel())[1:]
    mask = np.isin(lab, np.flatnonzero(size > size.max() * 0.03) + 1)
    ys, xs = np.nonzero(mask)
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    return mask[box], rgb[box]


def _fit(view, w, h):
    """Resample to w x h; returns arrays indexed [right, up]."""
    mask, rgb = view
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BOX)
    # Bleed subject colours outwards so edges do not pick up the background.
    near = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    c = Image.fromarray((rgb[tuple(near)] * 255).astype(np.uint8)).resize((w, h), Image.BOX)
    m = np.asarray(m) >= 128
    c = np.asarray(c, float) / 255
    return m[::-1].T, c[::-1].transpose(1, 0, 2)


def from_views(side, front=None, top=None):
    """Mesh parts from pictures. Side and top views must show the front facing LEFT."""
    if front is None and top is None:
        raise InputError("Give a front or a top picture as well as the side picture.")
    s = cutout(side)
    f = cutout(front) if front else None
    t = cutout(top) if top else None
    h_over_l = s[0].shape[0] / s[0].shape[1]
    if t is not None:
        w_over_l = t[0].shape[0] / t[0].shape[1]
    else:
        w_over_l = f[0].shape[1] / f[0].shape[0] * h_over_l
    k = RES / max(1.0, h_over_l, w_over_l)
    nx, ny, nz = (max(4, round(k * r)) for r in (1.0, w_over_l, h_over_l))
    sm, sc = _fit(s, nx, nz)
    vol = np.repeat(sm[:, None, :], ny, axis=1)
    fc = tc = None
    if f is not None:
        fm, fc = _fit(f, ny, nz)
        fm, fc = fm[::-1], fc[::-1]              # seen from the front, right is -y
        vol &= fm[None]
    if t is not None:
        tm, tc = _fit(t, nx, ny)
        vol &= tm[:, :, None]
    if not vol.any():
        raise InputError("The pictures do not overlap into a shape. Check that each one is in the right slot.")
    return volume_to_part(vol, sc, fc, tc)


def from_single(path, depth: float = 0.25):
    """Flat standing figure; depth is a fraction of the longest side."""
    s = cutout(path)
    h, w = s[0].shape
    k = RES / max(h, w)
    nx, nz = max(4, round(w * k)), max(4, round(h * k))
    m, c = _fit(s, nx, nz)
    return volume_to_part(np.repeat(m[:, None, :], max(4, round(RES * depth)), axis=1), c)


def volume_to_part(vol, side_c, front_c=None, top_c=None):
    """Boundary faces of a voxel volume, coloured from the picture facing each one."""
    v = np.pad(vol, 1)
    V, F, C = [], [], []
    n = 0
    for ax in range(3):
        for sign in (1, -1):
            idx = np.argwhere(v & ~np.roll(v, -sign, ax)) - 1
            if not len(idx):
                continue
            u, w = [(1, 2), (2, 0), (0, 1)][ax]
            quad = np.zeros((4, 3))
            quad[:, u], quad[:, w] = [0, 1, 1, 0], [0, 0, 1, 1]
            if sign > 0:
                quad[:, ax] = 1
            else:
                quad = quad[::-1]
            V.append((idx[:, None] + quad).reshape(-1, 3))
            b = n + 4 * np.arange(len(idx))[:, None]
            F.append(np.stack([b + [0, 1, 2], b + [0, 2, 3]], 1).reshape(-1, 3))
            n += 4 * len(idx)
            x, y, z = idx.T
            col = side_c[x, z]
            if ax == 0 and front_c is not None and sign < 0:
                col = front_c[y, z]
            if ax == 2 and top_c is not None and sign > 0:
                col = top_c[x, y]
            C.append(np.repeat(col, 2, axis=0))
    return [(np.vstack(V).astype(float), np.vstack(F), ("face", np.vstack(C)))]


def parts_to_mesh(parts) -> trimesh.Trimesh:
    """One coloured mesh, so the generated 3D file can be saved for the user."""
    meshes = []
    for v, f, src in parts:
        m = trimesh.Trimesh(v, f, process=False)
        if src is not None and src[0] == "face":
            m.visual = trimesh.visual.ColorVisuals(m, face_colors=(src[1] * 255).astype(np.uint8))
        meshes.append(m)
    out = trimesh.util.concatenate(meshes)
    # GLB files are y-up. Without this the saved shape would lie on its side when opened.
    out.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    return out
