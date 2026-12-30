"""The Detailed style: the body is cut into sculpted pieces that follow the real
surface and still clip together with studs, around a chassis with rolling wheels.

Everything is in millimetres on the normal grid: 8 mm studs, 9.6 mm layers.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math

from manifold3d import CrossSection, JoinType, Manifold, OpType
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

from . import wheels as wh
from .geometry import LAYER, PITCH, SIDE_GAP, Fit, add_studs, cut_sockets, make_part
from .layout import Part, Step, _Builder, order_steps
from .solid import Axles, build_body, find_axles
from .voxelize import Grid, InputError, color_palette, perceptual, visible

SUB = 8                       # raster steps per stud and per layer
STUD_ROOM = 3.6               # solid radius needed around a stud and its socket
CORE = 0.40                   # share of a cell that must be solid to carry studs


@dataclass
class Piece:
    solid: Manifold           # in place on the model
    color: int
    kind: str                 # sculpted, brick, chassis, rod, rim, tyre
    cells: list = field(default_factory=list)
    z: int = 0
    size: tuple = ()          # brick: (w, d)
    print_solid: Manifold | None = None     # as it should lie on the bed
    supports: bool = False
    skins: list = field(default_factory=list)   # [(palette index, solid in place)], for multi-colour printing


@dataclass
class Model:
    pieces: list
    steps: list
    shape: tuple
    origin: np.ndarray
    palette: list
    loose: int
    fragile: int
    notes: list
    axles: Axles | None
    solid: Manifold = None    # the whole body before it was cut
    studs: list = field(default_factory=list)       # [(x, y, z)] where a stud meets a socket


def make_model(parts, studs: int, colors: int, fit: Fit, max_len: int = 6, rolling: bool = True,
               organic: bool = False, wheel_hint=None, seconds: float = 15, log=print) -> Model:
    notes = []
    log("Making a clean solid")
    body = build_body(parts, studs * PITCH, organic)
    axles = None
    if rolling:
        if wheel_hint:
            f, r, d = wheel_hint                     # percent of the length
            L = studs * PITCH
            axles = Axles(f / 100 * L, r / 100 * L, d / 200 * L, 0.14 * np.ptp(body.points[:, 1]))
        else:
            log("Looking for the wheels")
            axles = find_axles(body)
        if axles is None:
            notes.append("No wheels were found, so the model does not roll. If it has wheels, type their positions in and convert again.")
    solid, P, C = body.solid, body.points, body.colors

    # ---- line the axles up with the grid
    inner = 0
    if axles:
        base = max(PITCH * 4, round((axles.rear - axles.front) / PITCH) * PITCH)
        sx = base / (axles.rear - axles.front)
        if not 0.85 < sx < 1.15:
            raise InputError("The wheels are too close together. Use more studs.")
        solid = solid.scale((sx, 1, 1))
        P = P * [sx, 1, 1]
        axles.front *= sx
        axles.rear = axles.front + base
        half = np.abs(P[:, 1]).max()
        n_side = max(1, math.ceil(axles.width / PITCH - 0.25))
        # Width of the car at its wheels: mirrors stick out further and must not count.
        at_wheel = min(np.percentile(np.abs(P[(np.abs(P[:, 0] - ax) < axles.radius) & (P[:, 2] < 2 * axles.radius), 1]), 99.5)
                       for ax in (axles.front, axles.rear))
        inner = math.floor(at_wheel / PITCH + 0.2) - n_side       # studs from the centre to the wheel
        if inner < 1:
            raise InputError("The model is too narrow for rolling wheels at this size. Use more studs, or turn rolling wheels off.")
        drawn = axles.radius                             # size of the wheels in the original model
        axles.radius, lift = _fit_wheels(solid, P, axles, inner * PITCH, at_wheel)
        if axles.radius < 6:
            raise InputError("The wheels came out too small to print. Type the wheel positions in, use more studs, or turn rolling wheels off.")
        solid = solid.translate((0, 0, lift))            # z = 0 is where the tyres touch the ground
        P = P + [0, 0, lift]
        axles.width = min(at_wheel - inner * PITCH - wh.SIDE_PLAY, axles.width * 1.25)
        x0 = axles.front - PITCH * math.ceil(axles.front / PITCH + 1)
        zc = axles.radius - wh.HOLE_Z
        z0 = zc - LAYER * math.ceil(zc / LAYER)
        kc = round((zc - z0) / LAYER)
    else:
        half = np.abs(P[:, 1]).max()
        x0, z0, kc = 0.0, 0.0, 0
    box = np.array(solid.bounding_box())
    ny = 2 * math.ceil((half - 0.6) / PITCH)
    nx = math.ceil((box[3] - x0 - 0.6) / PITCH)
    nz = math.ceil((box[5] - z0 - 0.6) / LAYER)
    origin = np.array([x0, -ny / 2 * PITCH, z0])
    shape = (nx, ny, nz)

    # ---- wheel arches and chassis blocks
    blocks, wells = [], []
    near_wheel = np.zeros(len(P), bool)
    if axles:
        for ax in (axles.front, axles.rear):
            for s in (-1, 1):
                w = Manifold.cylinder(half + 5 - inner * PITCH, axles.radius + 1.6, axles.radius + 1.6, 96).rotate((-90, 0, 0))
                y = inner * PITCH if s > 0 else -half - 5
                wells.append(w.translate((ax, y, axles.radius)))
                solid -= wells[-1]
            # The old tyres are gone, so their black must not colour the bodywork.
            near_wheel |= (np.hypot(P[:, 0] - ax, P[:, 2] - drawn - lift) < drawn * 1.06) & (np.abs(P[:, 1]) > inner * PITCH - 1)
            near_wheel |= (np.hypot(P[:, 0] - ax, P[:, 2] - axles.radius) < axles.radius + 1.6) & (np.abs(P[:, 1]) > inner * PITCH - 1)
            i = round((ax - x0) / PITCH) - 1
            j = ny // 2 - inner
            blocks.append(Part(i, j, kc, 2, 2 * inner, 1, 0))
            lo = origin + np.array([i, j, kc]) * [PITCH, PITCH, LAYER]
            solid += Manifold.cube((2 * PITCH, 2 * inner * PITCH, LAYER)).translate(tuple(lo))
    P, C = P[~near_wheel], C[~near_wheel]

    added = 0
    for attempt in range(2):
        log("Cutting it into cells")
        V = rasterise(solid, origin, shape)
        cover = V.reshape(nx, SUB, ny, SUB, nz, SUB).mean((1, 3, 5))
        core, owner_of = classify(V, cover)
        if not core.any():
            raise InputError("Nothing is thick enough to become a brick at this size. Use more studs.")
        stud_ok = stud_places(V, core)
        palette, col = cell_colors(P, C, origin, core, owner_of, colors)

        log("Choosing pieces and checking that they hold together")
        dark = min(range(len(palette)), key=lambda k: sum(palette[k]))
        best = None
        for seed in range(3):
            b = _Builder(Grid(core, col, palette, 3), max_len, seed, stud_ok)
            todo = core.copy()
            for p in blocks:
                b.locked.add(b.place(Part(p.x, p.y, p.z, p.w, p.d, p.h, dark)))
                todo[p.box] = False
            b.fill(todo)
            if best is None or b.score() < best.score():
                best = b
        b = best
        b.repair(seconds)
        groups, stray = join_loose(b, V)
        loose = len(stray)
        posts = [] if attempt or not loose else find_posts(stray, core, V, b, origin)
        if not posts:
            break
        # A part would float: give it posts thick enough for studs and cut again.
        solid = Manifold.batch_boolean([solid, *posts], OpType.Add)
        for w in wells:
            solid -= w
        added = len(posts)
    if added:
        notes.append(f"Added {added} post(s) to hold up a part that would otherwise float, such as a wing.")
    fragile = len(b.fragile()) if not loose else 0
    n_fused = len(b.parts) - len(groups)
    if n_fused:
        notes.append(f"Fused {n_fused} small piece(s) to their neighbours because a stud would not fit there.")

    log("Sculpting the pieces")
    skins = color_skins(solid, V, P, C, origin, palette) if len(palette) > 1 else {}
    reassign_strays(V, core, owner_of, b, groups)
    lost = clear_overhangs(V, core, owner_of, b, groups)
    slivers = defaultdict(list)
    for s, c in owner_of.items():
        slivers[int(b.owner[c])].append(s)
    root = {i: g for g, ids in groups.items() for i in ids}
    who = np.vectorize(lambda i: root.get(int(i), -1))(b.owner)
    layers = [solid.trim_by_plane((0, 0, 1), origin[2] + (k - 1) * LAYER - 0.1)
              .trim_by_plane((0, 0, -1), -(origin[2] + (k + 3) * LAYER + 0.1)) for k in range(nz)]
    pieces, joints = [], []
    for g, ids in groups.items():
        cells = [tuple(int(v) for v in c) for i in ids for c in np.argwhere(np.ones((b.parts[i].w, b.parts[i].d, 1))) + 
                 (b.parts[i].x, b.parts[i].y, b.parts[i].z)]
        extra = [s for i in ids for s in slivers[i]]
        first = b.parts[ids[0]]
        z = min(c[2] for c in cells)
        up = [c for c in cells if c[2] + 1 < nz and stud_ok[c] and who[c[0], c[1], c[2] + 1] not in (-1, g)]
        down = [c for c in cells if c[2] > 0 and stud_ok[c[0], c[1], c[2] - 1] and who[c[0], c[1], c[2] - 1] not in (-1, g)]
        joints += [tuple(origin + np.array([x + .5, y + .5, k + 1]) * [PITCH, PITCH, LAYER]) for x, y, k in up]
        whole = len(ids) == 1 and not extra and len(up) == len(cells) and \
            all(cover[c] > 0.995 for c in cells) and \
            (_cells_prism([c[:2] for c in cells], origin, origin[2] + z * LAYER, origin[2] + (z + 1) * LAYER) - layers[z]).volume() < 0.5
        if any(i in b.locked for i in ids):
            m, kind = _block(first, up, down, fit), "chassis"
            m = m.translate(tuple(_at(origin, first)))
        elif whole:
            m, kind = make_part(first.w, first.d, 3, fit).translate(tuple(_at(origin, first))), "brick"
        else:
            m, gone = _sculpt(layers[z], cells + extra, up, down, origin, fit)
            lost += gone
            kind = "sculpted"
            if m is None:
                continue
        pieces.append(Piece(m, first.color, kind, cells + extra, z, (first.w, first.d)))
    # Pieces nobody can see have no colour of their own: use the most common one.
    used = Counter()
    for p in pieces:
        if p.color >= 0:
            used[p.color] += p.solid.volume()
    common = used.most_common(1)[0][0] if used else 0
    for p in pieces:
        if p.color < 0:
            p.color = common
    if lost > 200:
        notes.append(f"Left out {lost / 1000:.1f} cm³ of thin slivers that could not be attached to a piece.")
    for p in pieces:
        if p.kind == "sculpted":
            for c, s in skins.items():
                bit = p.solid ^ s if c != p.color else Manifold()
                if bit.volume() > 4:
                    p.skins.append((c, bit))
        x, y, z = p.solid.bounding_box()[:3]
        p.print_solid = p.solid.translate((-x, -y, -z))
        p.supports = p.kind == "sculpted" and needs_support(p)

    # ---- build order
    own = np.full(shape, -1)
    for i, p in enumerate(pieces):
        for c in p.cells:
            own[c] = i
    corep = np.where(core, own, -1)
    under = []
    for i, p in enumerate(pieces):
        under.append({int(corep[x, y, z - 1]) for x, y, z in p.cells
                      if z > 0 and core[x, y, z] and stud_ok[x, y, z - 1]} - {-1, i})
    over = reach_over(own, [p.z for p in pieces])
    steps = order_steps([p.z for p in pieces], [np.array(p.cells) for p in pieces], under, shape, per_step=6, over=over)
    if loose:
        notes.append(f"WARNING: {loose} piece(s) or group(s) have no stud to hold them. Glue them on.")
    if fragile:
        notes.append(f"{fragile} joint(s) rely on a single stud. A drop of glue there is a good idea.")
    if axles:
        add_wheels(pieces, steps, axles, inner * PITCH, fit, palette, dark)
    if axles and any(p.solid.bounding_box()[2] < 0.8 for p in pieces if p.kind not in ("tyre", "rim")):
        notes.append("Parts of the body hang almost to the ground and may rub when the car rolls.")
    return Model(pieces, steps, shape, origin, palette, loose, fragile, notes, axles, solid, joints)


def _at(origin, p):
    return origin + np.array([p.x, p.y, p.z]) * [PITCH, PITCH, LAYER]


def _block(p, up, down, fit):
    a, b = np.zeros((p.w, p.d), bool), np.zeros((p.w, p.d), bool)
    for x, y, _ in up:
        a[x - p.x, y - p.y] = True
    for x, y, _ in down:
        b[x - p.x, y - p.y] = True
    return wh.chassis_block(p.d, b, a, fit.clearance)


def _fit_wheels(solid, P, axles, y_in, half, clearance=2.5, wing=2.6):
    """Largest wheel that fits under the bodywork, and how far to lift the body so
    that it clears the ground. The arch leaves `wing` mm of bodywork above it."""
    r = axles.radius
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    away = np.minimum(np.abs(x - axles.front), np.abs(x - axles.rear)) > r * 1.15
    belly = np.percentile(z[away], 0.5) if away.any() else 0.0
    lift = float(np.clip(clearance - belly, 0, clearance))
    for ax in (axles.front, axles.rear):
        # Highest bodywork at each distance from the centre, then the lowest of those.
        tops = []
        for y0 in np.arange(y_in + 1, 0.9 * half - 2, 2):
            here = (np.abs(x - ax) < 0.35 * r) & (y >= y0) & (y < y0 + 2)
            if here.any():
                tops.append(z[here].max())
        if tops:
            r = min(r, (np.percentile(tops, 20) + lift - 1.6 - wing) / 2)
    return float(r), lift


def color_skins(solid, V, P, C, origin, palette, depth=1.7):
    """For each colour, a solid just under the surface where the model has that colour."""
    from skimage import measure
    from manifold3d import Mesh
    step = np.array([PITCH / SUB, PITCH / SUB, LAYER / SUB])
    pad = 4
    W = np.pad(V, pad)
    inside, outside = ndimage.distance_transform_edt(W, step), ndimage.distance_transform_edt(~W, step)
    band = np.argwhere((inside <= depth + 1.5) & (outside <= 3.0))
    pal, lab_p = perceptual(np.array(palette)), perceptual(C)
    label = ((lab_p[:, None] - pal[None]) ** 2).sum(2).argmin(1)
    _, near = cKDTree(P).query(origin + (band - pad + 0.5) * step, k=min(20, len(P)))
    votes = np.stack([(label[near] == c).mean(1) for c in range(len(palette))])
    fields = np.zeros((len(palette), *W.shape), np.float32)
    fields[(slice(None), *band.T)] = votes
    weight = ndimage.gaussian_filter((fields.sum(0) > 0).astype(np.float32), 1.3) + 1e-6
    fields = np.stack([ndimage.gaussian_filter(f, 1.3) / weight for f in fields])
    win = fields.argmax(0)
    allowed = np.clip((depth - inside) / step[0] + 0.5, 0, 1) * (outside <= 2.4)
    out = {}
    for c in range(len(palette)):
        m = win == c
        m &= fields[c] > 0.2
        lab, n = ndimage.label(m & (inside <= depth) & (outside <= 1.5))
        if not n:
            continue
        size = np.bincount(lab.ravel())
        small = np.isin(lab, np.flatnonzero(size < 60))       # specks are noise, not detail
        f = ndimage.gaussian_filter((m & ~small).astype(np.float32), 0.8) * allowed
        if f.max() <= 0.5:
            continue
        v, tri, _, _ = measure.marching_cubes(np.pad(f, 1), 0.5)
        v = (v - 1 - pad + 0.5) * step + origin
        s = Manifold(Mesh(v.astype(np.float32), tri[:, ::-1].astype(np.uint32)))
        if s.volume() < 0:
            s = Manifold(Mesh(v.astype(np.float32), tri.astype(np.uint32)))
        if s.volume() > 1:
            out[c] = s.simplify(0.05)
    # Regions meet edge to edge; make sure no two claim the same spot.
    done = Manifold()
    for c in sorted(out, key=lambda c: out[c].volume()):
        out[c] = out[c] - done
        done = done + out[c]
    return out


def reach_over(own, z_of):
    """over[i]: pieces placed at the same time as i or later that have i above them."""
    over = [set() for _ in z_of]
    for x, y in np.argwhere((own >= 0).any(2)):
        col = own[x, y]
        z = np.flatnonzero(col >= 0)
        for k, top in enumerate(z):
            for low in z[:k]:
                i, j = int(col[top]), int(col[low])
                if i != j and z_of[j] >= z_of[i]:
                    over[i].add(j)
    return over


def clear_overhangs(V, core, owner_of, b, groups):
    """Pieces are lowered from above. Where a thin edge would cover the place of a
    piece that has to come later, that piece gets the edge. Returns the volume of
    edges (mm3) that could not be handed over and are left out."""
    root = {i: g for g, ids in groups.items() for i in ids}
    ids = list(groups)
    num = {g: k for k, g in enumerate(ids)}
    z_of = [min(b.parts[i].z for i in groups[g]) for g in ids]
    lost = 0
    for _ in range(6):
        own = np.full(core.shape, -1)
        for c in np.argwhere(core):
            own[tuple(c)] = num[root[int(b.owner[tuple(c)])]]
        for s, c in owner_of.items():
            own[s] = own[c]
        over = reach_over(own, z_of)
        # Pieces that can be placed one after the other are fine; the rest go round in circles.
        left = {i for i in range(len(ids)) if over[i]}
        while True:
            free = {i for i in left if not (over[i] & left) and all(z_of[j] == z_of[i] for j in over[i])}
            if not free:
                break
            left -= free
        bad = []
        for s in owner_of:
            i = int(own[s])
            if i in left:
                low = [int(j) for j in own[s[0], s[1], :s[2]] if j >= 0 and j != i]
                if any(z_of[j] > z_of[i] or (z_of[j] == z_of[i] and j in left) for j in low):
                    bad.append((s, i))
        if not bad:
            break
        for s, i in bad:
            best = (0, None)
            for d in STEPS[:5]:
                q = tuple(a + e for a, e in zip(s, d))
                if min(q) < 0 or any(a >= e for a, e in zip(q, core.shape)) or own[q] in (-1, i):
                    continue
                if z_of[own[q]] < z_of[i]:
                    continue
                t = _touch(V, s, q) * (2 if d[2] else 1)
                if t > best[0]:
                    best = (t, q if core[q] else owner_of.get(q))
            if best[1]:
                owner_of[s] = best[1]
            else:
                del owner_of[s]
                lost += int(V[tuple(slice(v * SUB, (v + 1) * SUB) for v in s)].sum())
    return lost * PITCH * PITCH * LAYER / SUB ** 3


def reassign_strays(V, core, owner_of, b, groups):
    """A thin cell can end up beside its piece without really being joined to it.
    Hand such cells to the neighbour they do touch."""
    root = {i: g for g, ids in groups.items() for i in ids}
    piece = lambda c: root[int(b.owner[c])]
    for _ in range(2):
        by = defaultdict(list)
        for s, c in owner_of.items():
            by[piece(c)].append(s)
        moved = 0
        for g, thin in by.items():
            cells = [tuple(int(v) for v in c) for i in groups[g]
                     for c in np.argwhere(np.ones((b.parts[i].w, b.parts[i].d, 1))) + (b.parts[i].x, b.parts[i].y, b.parts[i].z)]
            allc = np.array(cells + thin)
            lo, hi = allc.min(0), allc.max(0) + 1
            mask = np.zeros((hi - lo) * SUB, bool)
            for c in allc - lo:
                mask[tuple(slice(v * SUB, (v + 1) * SUB) for v in c)] = True
            mask &= V[tuple(slice(l * SUB, h * SUB) for l, h in zip(lo, hi))]
            lab, n = ndimage.label(mask)
            if n < 2:
                continue
            main = np.bincount(lab.ravel())[1:].argmax() + 1
            for s in thin:
                box = lab[tuple(slice((v - l) * SUB, (v - l + 1) * SUB) for v, l in zip(s, lo))]
                if (box == main).sum() * 2 > (box > 0).sum():
                    continue
                best = (4, None)
                for d in STEPS:
                    q = tuple(a + e for a, e in zip(s, d))
                    if min(q) < 0 or any(a >= e for a, e in zip(q, core.shape)):
                        continue
                    target = q if core[q] else owner_of.get(q)
                    if target is None or piece(target) == g:
                        continue
                    t = _touch(V, s, q)
                    if t > best[0]:
                        best = (t, target)
                if best[1]:
                    owner_of[s] = best[1]
                    moved += 1
        if not moved:
            return


def rasterise(solid, origin, shape):
    """Boolean grid with SUB steps per stud and per layer: is the middle of each step solid?"""
    fine = 5                  # Pillow fills up to a pixel too far, so draw finer and read the middle pixel
    nx, ny, nz = shape
    px, pz = PITCH / SUB, LAYER / SUB
    V = np.zeros((nx * SUB, ny * SUB, nz * SUB), bool)
    for k in range(nz * SUB):
        out = np.zeros((ny * SUB * fine, nx * SUB * fine), bool)
        for poly in solid.slice(origin[2] + (k + 0.5) * pz).to_polygons():
            im = Image.new("1", (nx * SUB * fine, ny * SUB * fine))
            q = (np.asarray(poly) - origin[:2]) / px * fine - 0.5
            if len(q) > 2:
                ImageDraw.Draw(im).polygon([tuple(v) for v in q], fill=1)
                out ^= np.asarray(im)          # holes flip back to empty
        V[:, :, k] = out[fine // 2::fine, fine // 2::fine].T
    return V


def _touch(V, a, b):
    """Solid contact between two neighbouring cells, in raster squares."""
    ax = next(i for i in range(3) if a[i] != b[i])
    lo, hi = (a, b) if a[ax] < b[ax] else (b, a)
    s1 = [slice(v * SUB, (v + 1) * SUB) for v in lo]
    s2 = [slice(v * SUB, (v + 1) * SUB) for v in hi]
    s1[ax], s2[ax] = (lo[ax] + 1) * SUB - 1, hi[ax] * SUB
    return int((V[tuple(s1)] & V[tuple(s2)]).sum())


STEPS = [(0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]


def classify(V, cover):
    """Cells that carry studs, and for every thinner cell the core cell it grows from."""
    core = cover >= CORE
    # A thin feature (wing, mirror) with no core cell of its own gets its thickest cells.
    lab, n = ndimage.label(cover > 0.03)
    main = np.bincount(lab[core]).argmax() if core.any() else 0
    for k in range(1, n + 1):
        here = lab == k
        if k != main and not core[here].any() and here.sum() > 1:
            core |= here & (cover >= max(0.12, 0.7 * cover[here].max()))
    owner = {}
    todo = {tuple(int(v) for v in c) for c in np.argwhere(~core & (cover > 0.01))}
    for _ in range(4):
        found = {}
        for c in todo:
            best = (5, None)
            for d in STEPS:
                q = tuple(a + b for a, b in zip(c, d))
                if min(q) < 0 or any(a >= b for a, b in zip(q, core.shape)):
                    continue
                target = q if core[q] else owner.get(q)
                if target is None:
                    continue
                t = _touch(V, c, q)
                if d[2] > 0:                       # hanging below a piece makes it hard to print
                    if cover[c] < 0.3 and not found.get(c):
                        t = min(t, 4)
                    t *= 0.4
                if t > best[0]:
                    best = (t, target)
            if best[1] is not None:
                found[c] = best[1]
        if not found:
            break
        owner.update(found)
        todo -= set(found)
    return core, owner


def stud_places(V, core):
    """[x, y, z] True when a stud fits between layer z and z + 1: enough solid all
    round it, in the piece below and in the piece above."""
    nx, ny, nz = core.shape
    a = (np.arange(SUB) + 0.5) * PITCH / SUB - PITCH / 2
    disc = np.hypot(a[:, None], a[None]) <= STUD_ROOM
    ok = np.zeros(core.shape, bool)
    W = V.reshape(nx, SUB, ny, SUB, nz * SUB)
    need = lambda z: W[:, :, :, :, z][:, disc_i, :, disc_j].all(0)
    disc_i, disc_j = np.nonzero(disc)
    for z in range(nz - 1):
        s = (z + 1) * SUB
        good = core[:, :, z] & core[:, :, z + 1]
        for q in (s - 2, s - 1, s, s + 1, s + 2):      # 2.4 mm below to 3.6 mm above
            good &= need(q)
        ok[:, :, z] = good
    return ok


def cell_colors(P, C, origin, core, owner_of, n):
    size = np.array([PITCH, PITCH, LAYER])
    surf = np.argwhere(visible(core) | _has_sliver(core, owner_of))
    idx = np.clip(np.floor((P - origin) / size).astype(int), 0, np.array(core.shape) - 1)
    code = lambda q: q[:, 0] * core.shape[1] * core.shape[2] + q[:, 1] * core.shape[2] + q[:, 2]
    home = np.arange(core.size)
    for s, c in owner_of.items():
        home[code(np.array([s]))[0]] = code(np.array([c]))[0]
    mine = home[code(idx)]
    order = np.argsort(mine, kind="stable")
    start = np.searchsorted(mine[order], code(surf), "left")
    stop = np.searchsorted(mine[order], code(surf), "right")
    _, near = cKDTree(P / size).query((origin + (surf + 0.5) * size) / size, k=min(16, len(P)))
    near = near.reshape(len(surf), -1)
    med = np.array([np.median(C[order[a:b]] if b - a >= 8 else C[near[i]], axis=0)
                    for i, (a, b) in enumerate(zip(start, stop))])
    if n <= 1:
        grid = np.full(core.shape, -1)
        grid[tuple(surf.T)] = 0
        return [tuple(np.median(med, axis=0))], grid
    return color_palette(med, surf, core.shape, n)


def _has_sliver(core, owner_of):
    m = np.zeros(core.shape, bool)
    for c in owner_of.values():
        m[c] = True
    return m


def join_loose(b, V):
    """Fuse pieces that no stud holds to a neighbour in the same layer.
    Returns {id: [ids]} and, for each group that is still loose, its parts."""
    groups = {i: [i] for i in b.parts}
    root = {i: i for i in b.parts}
    lab = b._labels()
    comp = dict(lab)
    main = Counter(comp.values()).most_common(1)[0][0]
    for i in b.locked:
        main = comp[i]
        break
    changed = True
    while changed:
        changed = False
        for i in sorted(b.parts, key=lambda i: b.parts[i].w * b.parts[i].d):
            if comp[i] == main or i in b.locked:
                continue
            p, best = b.parts[i], (3, None)
            touch = Counter()
            for x in range(p.x, p.x + p.w):
                for y in range(p.y, p.y + p.d):
                    for d in STEPS[1:5] + [STEPS[0], STEPS[5]]:
                        q = (x + d[0], y + d[1], p.z + d[2])
                        if min(q) < 0 or any(u >= v for u, v in zip(q, b.owner.shape)):
                            continue
                        j = int(b.owner[q])
                        if j < 0 or comp[j] != main or j in b.locked:
                            continue
                        if d[2] and not _only_over(b, p, j, d[2]):
                            continue
                        touch[j] += _touch(V, (x, y, p.z), q) * (0.3 if d[2] else 1)
            for j, t in touch.items():
                if t > best[0]:
                    best = (t, j)
            if best[1] is None:
                continue
            a, c = root[best[1]], root[i]
            groups[a] += groups.pop(c)
            for k in groups[a]:
                root[k] = a
            old = comp[i]
            for k in comp:
                if comp[k] == old:
                    comp[k] = main
            changed = True
    stray = defaultdict(list)
    for i, c in comp.items():
        if c != main:
            stray[c].append(b.parts[i])
    return groups, list(stray.values())


def find_posts(stray, core, V, b, origin):
    """For each loose group, a full-width post down to the model where that adds
    the least material, and the same post mirrored to the other side."""
    nx, ny, _ = core.shape
    loose = {(x, y, p.z) for g in stray for p in g for x in range(p.x, p.x + p.w) for y in range(p.y, p.y + p.d)}
    columns = {}
    for x, y, z in sorted(loose, key=lambda c: c[2]):
        if (x, y) in columns:
            continue
        below = [k for k in range(z) if core[x, y, k]]
        if below and (x, y, below[-1]) not in loose:
            k = below[-1]
            gap = V[x * SUB:(x + 1) * SUB, y * SUB:(y + 1) * SUB, k * SUB + SUB // 2:z * SUB + SUB // 2]
            columns[x, y] = (int((~gap).sum()), k, z)
    out, used = [], set()
    for g in stray:
        cells = {(x, y) for p in g for x in range(p.x, p.x + p.w) for y in range(p.y, p.y + p.d)} & set(columns)
        if not cells or cells & used:
            continue
        x, y = min(cells, key=lambda c: columns[c][0])
        for q in {(x, y), (x, ny - 1 - y)} & set(columns):
            if q in used:
                continue
            used.add(q)
            _, k, z = columns[q]
            z0, z1 = origin[2] + (k + 0.5) * LAYER, origin[2] + z * LAYER + 3.9
            out.append(Manifold.cube((PITCH, PITCH, z1 - z0)).translate(
                (origin[0] + q[0] * PITCH, origin[1] + q[1] * PITCH, z0)))
    return out


def _only_over(b, p, j, dz):
    o = b.owner[p.x:p.x + p.w, p.y:p.y + p.d, p.z + dz]
    return bool(np.isin(o, [-1, j]).all())


def _cells_prism(cells, origin, z0, z1):
    sq = [CrossSection.square((PITCH, PITCH)).translate((x * PITCH, y * PITCH)) for x, y in cells]
    c = CrossSection.batch_boolean(sq, OpType.Add).offset(-SIDE_GAP, JoinType.Miter)
    return Manifold.extrude(c, z1 - z0).translate((origin[0], origin[1], z0))


def _sculpt(solid, cells, up, down, origin, fit):
    by = defaultdict(list)
    for x, y, z in cells:
        by[z].append((x, y))
    prisms = []
    for z, cs in by.items():
        z0, z1 = origin[2] + z * LAYER, origin[2] + (z + 1) * LAYER
        prisms.append(_cells_prism(cs, origin, z0, z1))
        both = [c for c in cs if c in by.get(z + 1, ())]
        if both:                                   # weld this piece's own layers together
            prisms.append(_cells_prism(both, origin, z1 - 0.2, z1 + 0.2))
    m = solid ^ Manifold.batch_boolean(prisms, OpType.Add)
    bits = sorted(m.decompose(), key=lambda q: -q.volume())
    if not bits or bits[0].volume() < 15:
        return None, m.volume()
    gone = sum(q.volume() for q in bits[1:])
    m = bits[0]
    pos = lambda c, top: (origin[0] + (c[0] + .5) * PITCH, origin[1] + (c[1] + .5) * PITCH, origin[2] + (c[2] + top) * LAYER)
    m = cut_sockets(m, [pos(c, 0) for c in down], fit.clearance)
    m = add_studs(m, [pos(c, 1) for c in up])
    bits = sorted(m.decompose(), key=lambda q: -q.volume())
    return bits[0], gone + sum(q.volume() for q in bits[1:])


def needs_support(p: Piece) -> bool:
    """Whether a noticeable area hangs in the air when the piece stands on the bed."""
    mesh = p.print_solid.to_mesh()
    v, f = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    down = -n[:, 2] / np.maximum(a, 1e-9)
    z = t[:, :, 2].mean(1)
    flat_roof = (down > 0.999) & (np.abs(z - wh_socket_roof) < 0.05)      # sockets bridge on their own
    return float((a / 2)[(down > 0.72) & (z > 0.35) & ~flat_roof].sum()) > 30


wh_socket_roof = 2.0


def add_wheels(pieces, steps, axles, y_in, fit, palette, dark):
    """Appends rods, rims and tyres with their building steps."""
    r, w, c = axles.radius, axles.width, fit.clearance
    grip = max(4.0, w - 2.2)                    # how far the rod reaches into the wheel
    length = 2 * (y_in + wh.SIDE_PLAY + grip)
    palette += [(.75, .76, .78)] if min(math.dist(q, (.75, .76, .78)) for q in palette) > .2 else []
    silver = min(range(len(palette)), key=lambda k: math.dist(palette[k], (.75, .76, .78)))
    black = dark if sum(palette[dark]) < 0.9 else len(palette)
    if black == len(palette):
        palette.append((.1, .1, .1))
    rod, rim, tyre = wh.rod(length), wh.rim(r, w, c), wh.tyre(r, w, c)
    rods, rims, tyres = [], [], []
    for ax in (axles.front, axles.rear):
        rods.append(len(pieces))
        pieces.append(Piece(rod.translate((-length / 2, 0, -wh.ROD_FLAT)).rotate((0, 0, 90)).translate((ax, 0, r)),
                            black, "rod", print_solid=_to_bed(rod)))
        for s in (-1, 1):
            put = lambda m: m.rotate((90 * s, 0, 0)).translate((ax, s * (y_in + wh.SIDE_PLAY + w), r))
            rims.append(len(pieces))
            pieces.append(Piece(put(rim), silver, "rim", print_solid=_to_bed(rim)))
            tyres.append(len(pieces))
            pieces.append(Piece(put(tyre), black, "tyre", print_solid=_to_bed(tyre)))
    steps.append(Step(rods))
    steps.append(Step(rims + tyres))


def _to_bed(m):
    x, y, z = m.bounding_box()[:3]
    return m.translate((-x, -y, -z))
