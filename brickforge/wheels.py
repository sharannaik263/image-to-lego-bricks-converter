"""Rolling wheels: tyre, spoked rim, and an axle rod turning in a chassis block.

Rims and tyres are made lying flat with the outer face down, which is also how
they print best.
"""
from __future__ import annotations

import math

from manifold3d import CrossSection, Manifold, OpType
import numpy as np

from .geometry import LAYER, SIDE_GAP, _box, _cyl, add_studs, cut_sockets

ROD_R = 2.5
ROD_FLAT = 2.0            # half height between the two flats that stop the wheel slipping
HOLE_R = 2.85             # the rod turns freely in this
HOLE_Z = 5.7              # height of the axle above the bottom of its chassis block
SIDE_PLAY = 0.8           # between wheel and chassis


def _rod_section(grow=0.0) -> CrossSection:
    c = CrossSection.circle(ROD_R + grow, 48)
    return c ^ CrossSection.square((20, 2 * (ROD_FLAT + grow)), True)


def rod(length: float) -> Manifold:
    """Lying on its flat side."""
    bar = Manifold.extrude(_rod_section(), length)
    tip = Manifold.extrude(_rod_section(-0.5), 0.8, scale_top=(1, 1))
    bar = bar.trim_by_plane((0, 0, 1), 0.8).trim_by_plane((0, 0, -1), -(length - 0.8))
    bar += tip + tip.translate((0, 0, length - 0.8))
    return bar.rotate((0, 90, 0)).rotate((90, 0, 0)).translate((0, 0, ROD_FLAT))


def rim_radius(r: float) -> float:
    return 0.70 * r


def rim(r: float, width: float, clearance: float) -> Manifold:
    R = rim_radius(r)
    n = 5
    face = 3.4
    barrel = _cyl(0, 0, 0, width, R) - _cyl(0, 0, -1, width + 1, R - 1.8)
    lip = _cyl(0, 0, 0, 1.2, R + 0.9)  - _cyl(0, 0, -1, 2, R - 1.8)
    hub_r = max(ROD_R + 2.0, 0.24 * R)
    hub = _cyl(0, 0, 0, width, hub_r)
    spokes = []
    # Five pairs of tapering spokes that lean together towards the rim.
    for k in range(n):
        for s in (-1, 1):
            a0, a1 = s * 0.45, s * 0.20
            p0 = np.array([math.cos(a0), math.sin(a0)]) * hub_r * 0.8
            p1 = np.array([math.cos(a1), math.sin(a1)]) * (R - 0.9)
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            q = np.array([-d[1], d[0]])
            w0, w1 = max(0.8, 0.055 * R), max(0.7, 0.045 * R)
            sec = CrossSection([np.array([p0 - q * w0, p1 - q * w1, p1 + q * w1, p0 + q * w0])])
            spokes.append(Manifold.extrude(sec, face).rotate((0, 0, 360 / n * k)))
    m = Manifold.batch_boolean([barrel, lip, hub, *spokes], OpType.Add)
    cap = _cyl(0, 0, -0.01, 0.5, hub_r * 0.62) - _cyl(0, 0, -0.02, 0.6, hub_r * 0.45)
    bore = Manifold.extrude(_rod_section(clearance), width).translate((0, 0, 1.6))
    return m - cap - bore


def tyre(r: float, width: float, clearance: float) -> Manifold:
    R = rim_radius(r) + clearance + 0.05
    ch = min(1.6, 0.12 * width)
    t = _cyl(0, 0, 0, ch, r - ch, r) + _cyl(0, 0, ch, width - ch, r) + _cyl(0, 0, width - ch, width, r, r - ch)
    t -= _cyl(0, 0, -1, width + 1, R) + _cyl(0, 0, -1, 1.4, R + 0.95)
    n = max(16, int(2 * math.pi * r / 4.5))
    cut = []
    for k in range(n):                     # tread blocks, staggered left and right
        for z0, off in ((-1, 0), (width * 0.56, 0.5)):
            g = _box(r - 0.9, -0.6, z0, r + 1, 0.6, z0 + 1 + width * 0.44)
            cut.append(g.rotate((0, 0, 360 / n * (k + off))))
    cut.append(_cyl(0, 0, width / 2 - 0.5, width / 2 + 0.5, r + 1) - _cyl(0, 0, width / 2 - 1, width / 2 + 1, r - 0.9))
    return t - Manifold.batch_boolean(cut, OpType.Add)


def chassis_block(studs_y: int, socket_mask, stud_mask, clearance: float) -> Manifold:
    """2 x studs_y studs, one brick high, with the axle hole running along y."""
    X, Y = 16.0, studs_y * 8.0
    m = _box(SIDE_GAP, SIDE_GAP, 0, X - SIDE_GAP, Y - SIDE_GAP, LAYER)
    m -= Manifold.cylinder(Y + 2, HOLE_R, HOLE_R, 48).rotate((-90, 0, 0)).translate((X / 2, -1, HOLE_Z))
    m = cut_sockets(m, [(i * 8 + 4, j * 8 + 4, 0) for i, j in np.argwhere(socket_mask)], clearance)
    return add_studs(m, [(i * 8 + 4, j * 8 + 4, LAYER) for i, j in np.argwhere(stud_mask)])
