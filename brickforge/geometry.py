"""Printable brick geometry.

All parts sit studs-up on z=0 with their minimum corner at the origin, which is
also the orientation they should be printed in (no supports needed).

Nominal dimensions are the widely published ones for 8 mm-pitch toy bricks, so
at scale 1.0 the parts also clip onto store-bought bricks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from manifold3d import CrossSection, Manifold

PITCH = 8.0          # stud to stud
PLATE_H = 3.2        # one plate; a brick is three plates
STUD_R = 2.4
STUD_H = 1.8
SIDE_GAP = 0.1       # removed from each outer side so neighbours do not bind
ROOF = 1.2           # thickness of the top skin
TUBE_R = PITCH / math.sqrt(2) - STUD_R   # 3.257: touches the 4 studs around it
TUBE_BORE_R = 2.4
PIN_R = PITCH / 2 - STUD_R               # 1.6: touches the 2 studs beside it
LEAD_IN = 0.3        # chamfer at the bottom edge, also absorbs elephant's foot
SEG = 48
LAYER = 3 * PLATE_H  # height of a brick
SOCKET_R = 2.95      # corners of a socket are clipped to this radius
SOCKET_H = 2.0


@dataclass(frozen=True)
class Fit:
    """How parts are sized.

    clearance: radial gap (mm) at every stud contact. Larger = looser.
    scale: overall size multiplier. The clearance is NOT scaled, because it
    depends on the printer and not on the brick size.
    """
    clearance: float = 0.05
    scale: float = 1.0


def _box(x0, y0, z0, x1, y1, z1) -> Manifold:
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def _rect_frustum(x0, y0, x1, y1, z0, z1, grow0, grow1) -> Manifold:
    """Rectangle that is `grow0` bigger per side at z0 and `grow1` at z1."""
    pts = [(x, y, z)
           for z, g in ((z0, grow0), (z1, grow1))
           for x in (x0 - g, x1 + g) for y in (y0 - g, y1 + g)]
    return Manifold.hull_points(pts)


def _cyl(cx, cy, z0, z1, r0, r1=None) -> Manifold:
    return Manifold.cylinder(z1 - z0, r0, r0 if r1 is None else r1, SEG).translate((cx, cy, z0))


@lru_cache(maxsize=None)
def make_part(w: int, d: int, h: int, fit: Fit = Fit()) -> Manifold:
    """Part `w` x `d` studs and `h` plates high."""
    s, c = fit.scale, fit.clearance
    p, height = PITCH * s, PLATE_H * s * h
    stud_r, stud_h, roof = STUD_R * s, STUD_H * s, ROOF * s
    lead = LEAD_IN
    X, Y = w * p, d * p
    g = SIDE_GAP

    # Outer body with a small bottom chamfer.
    body = _rect_frustum(g, g, X - g, Y - g, 0, lead, -lead, 0)
    body += _box(g, g, lead, X - g, Y - g, height)

    # Cavity: its walls touch the outermost studs, minus the clearance.
    inset = p / 2 - stud_r - c
    top = height - roof
    cav = _box(inset, inset, -1, X - inset, Y - inset, top)
    cav += _rect_frustum(inset, inset, X - inset, Y - inset, 0, lead, lead, 0)
    body -= cav

    # Clutch features between the studs.
    adds, cuts = [], []
    if w > 1 and d > 1:
        r = TUBE_R * s - c
        bore = min(TUBE_BORE_R * s, r - 0.8)
        for i in range(1, w):
            for j in range(1, d):
                adds.append(_cyl(i * p, j * p, 0, lead, r - lead, r) +
                            _cyl(i * p, j * p, lead, top + 0.05, r))
                cuts.append(_cyl(i * p, j * p, -1, top, bore))
    elif max(w, d) > 1:
        r = PIN_R * s - c
        for i in range(1, max(w, d)):
            cx, cy = (i * p, p / 2) if w > 1 else (p / 2, i * p)
            adds.append(_cyl(cx, cy, 0, lead, r - lead, r) +
                        _cyl(cx, cy, lead, top + 0.05, r))
    if adds:
        clutch = Manifold.batch_boolean(adds, _op_add())
        if cuts:
            clutch -= Manifold.batch_boolean(cuts, _op_add())
        body += clutch

    studs = []
    ch = 0.25
    for i in range(w):
        for j in range(d):
            cx, cy = (i + .5) * p, (j + .5) * p
            studs.append(_cyl(cx, cy, height - 0.05, height + stud_h - ch, stud_r) +
                         _cyl(cx, cy, height + stud_h - ch, height + stud_h, stud_r, stud_r - ch))
    body += Manifold.batch_boolean(studs, _op_add())
    return body


def add_studs(m: Manifold, at) -> Manifold:
    """Studs standing on the points `at` = [(x, y, z)]."""
    ch = 0.25
    s = [_cyl(x, y, z - 0.6, z + STUD_H - ch, STUD_R) + _cyl(x, y, z + STUD_H - ch, z + STUD_H, STUD_R, STUD_R - ch)
         for x, y, z in at]
    return m + Manifold.batch_boolean(s, _op_add()) if s else m


def cut_sockets(m: Manifold, at, clearance: float) -> Manifold:
    """Square holes with clipped corners. A stud touches the four flats, the same
    grip as the walls of an ordinary brick, so both kinds of part fit each other."""
    h, lead = STUD_R + clearance, LEAD_IN
    cuts = []
    for x, y, z in at:
        hole = _box(x - h, y - h, z - 1, x + h, y + h, z + SOCKET_H) ^ _cyl(x, y, z - 2, z + 9, SOCKET_R)
        cuts.append(hole + _rect_frustum(x - h, y - h, x + h, y + h, z, z + lead, lead, 0))
    return m - Manifold.batch_boolean(cuts, _op_add()) if cuts else m


def _op_add():
    from manifold3d import OpType
    return OpType.Add


def fit_test(fit_values, scale: float = 1.0) -> list[tuple[float, Manifold]]:
    """2x2 bricks with 1..N notches on one side, one per clearance value."""
    out = []
    for n, c in enumerate(fit_values, 1):
        m = make_part(2, 2, 3, Fit(c, scale))
        for k in range(n):
            x = (2.5 + k * 1.8) * scale
            m -= _box(x, -1, 4 * scale, x + 0.9 * scale, 0.7, 8 * scale)
        out.append((c, m))
    return out


def to_arrays(m: Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(np.float64), np.asarray(mesh.tri_verts).astype(np.int64)


def part_name(w: int, d: int, h: int) -> str:
    a, b = sorted((w, d))
    kind = {1: "plate", 3: "brick"}.get(h, f"h{h}")
    return f"{kind}_{a}x{b}"
