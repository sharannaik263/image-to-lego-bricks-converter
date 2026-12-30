"""Split a cell grid into bricks that actually hold together.

1. Greedy fill, bottom up, preferring big parts that bridge seams below.
2. Local repair: re-lay the area around loose pieces and one-stud joints.
3. Anything still loose gets a small strap part, or is dropped if tiny.
4. A build order in which every part can be clipped on.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import time

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .voxelize import Grid

FOOTPRINTS = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8),
              (2, 2), (2, 3), (2, 4), (2, 6), (2, 8)]


@dataclass(frozen=True)
class Part:
    x: int
    y: int
    z: int      # in grid layers
    w: int
    d: int
    h: int      # in grid layers
    color: int

    @property
    def box(self):
        return (slice(self.x, self.x + self.w), slice(self.y, self.y + self.d),
                slice(self.z, self.z + self.h))


@dataclass
class Step:
    parts: list                  # indices of parts added to the model
    sub: list = field(default_factory=list)   # built on the table first, hung under parts[0]
    blocked: bool = False        # the sub-assembly cannot simply be lowered in


@dataclass
class Layout:
    parts: list
    shape: tuple
    layer_plates: int
    palette: list
    steps: list
    loose: int                   # connected pieces beyond the first (0 = solid model)
    fragile: int                 # joints where a single stud holds a whole section
    notes: list


class _Builder:
    def __init__(self, grid: Grid, max_len: int, seed: int, stud_ok=None):
        """stud_ok[x, y, z]: whether a stud fits between layer z and z + 1."""
        self.stud_ok = stud_ok
        self.locked = set()
        self.solid = grid.solid.copy()
        self.color = grid.color.copy()
        self.tall = 3 if grid.layer_plates == 1 else 1
        self.owner = np.full(self.solid.shape, -1, int)
        self.parts: dict[int, Part] = {}
        self.next = 0
        self.rng = np.random.default_rng(seed)
        fps = {(a, b) for w, d in FOOTPRINTS if max(w, d) <= max_len for a, b in ((w, d), (d, w))}
        self.fps = sorted(fps, key=lambda f: -f[0] * f[1])

    # ---- placing -------------------------------------------------------
    def place(self, p: Part):
        i = self.next
        self.next += 1
        self.parts[i] = p
        self.owner[p.box] = i
        return i

    def remove(self, i):
        self.owner[self.parts.pop(i).box] = -1

    def fill(self, todo, plate_bias=0.0):
        """Cover every cell of `todo` (all currently free)."""
        comp = self._labels()
        nz = self.solid.shape[2]
        for base in range(0, nz, self.tall):
            if self.tall > 1 and base + self.tall <= nz:
                cols = todo[:, :, base:base + 3].all(2)
                if cols.any():
                    c = self.color[:, :, base:base + 3]
                    hi = c.max(2)
                    lo = np.where(c < 0, 10 ** 6, c).min(2)
                    cols &= (hi < 0) | (hi == lo)
                    if plate_bias:
                        cols &= self.rng.random(cols.shape) >= plate_bias
                    self._fill_layer(cols, hi, base, 3, todo, comp)
            for z in range(base, min(base + self.tall, nz)):
                if todo[:, :, z].any():
                    self._fill_layer(todo[:, :, z].copy(), self.color[:, :, z], z, 1, todo, comp)

    def _fill_layer(self, free, col, z, h, todo, comp):
        nx_, ny_, nz_ = self.solid.shape
        below = self.owner[:, :, z - 1] if z > 0 else None
        above = self.owner[:, :, z + h] if z + h < nz_ else None
        if self.stud_ok is not None:
            if below is not None:
                below = np.where(self.stud_ok[:, :, z - 1], below, -1)
            if above is not None:
                above = np.where(self.stud_ok[:, :, z + h - 1], above, -1)
        multi = col.max(initial=-1) > 0
        left = int(free.sum())
        while left:
            f = np.pad(free, 1).astype(np.int8)
            n = f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
            n = np.where(free, n, 9)
            cand = np.flatnonzero(n == n.min())
            x, y = divmod(int(cand[self.rng.integers(len(cand))]), ny_)
            best, best_s = None, -1e9
            for w, d in self.fps:
                if w * d + 14 < best_s:        # cannot catch up any more
                    break
                for x0 in range(max(0, x - w + 1), min(x, nx_ - w) + 1):
                    for y0 in range(max(0, y - d + 1), min(y, ny_ - d) + 1):
                        if not free[x0:x0 + w, y0:y0 + d].all():
                            continue
                        c = 0
                        if multi:
                            cs = col[x0:x0 + w, y0:y0 + d]
                            seen = set(cs[cs >= 0].tolist())
                            if len(seen) > 1:
                                continue
                        s = w * d + self.rng.random() * 1.5
                        ids = set()
                        if below is not None:
                            ids.update(below[x0:x0 + w, y0:y0 + d].ravel().tolist())
                        if above is not None:
                            ids.update(above[x0:x0 + w, y0:y0 + d].ravel().tolist())
                        ids.discard(-1)
                        if ids:
                            s += 5 * min(len({comp[i] for i in ids}) - 1, 2) + 1.0 * min(len(ids) - 1, 3)
                        elif z > 0:
                            s -= 6
                        if s > best_s:
                            best, best_s = (x0, y0, w, d, ids), s
            x0, y0, w, d, ids = best
            cs = col[x0:x0 + w, y0:y0 + d]
            i = self.place(Part(x0, y0, z, w, d, h, int(cs.max())))
            comp[i] = i
            if ids:
                old = {comp[j] for j in ids}
                for k, v in comp.items():
                    if v in old:
                        comp[k] = i
            free[x0:x0 + w, y0:y0 + d] = False
            todo[x0:x0 + w, y0:y0 + d, z:z + h] = False
            left -= w * d

    # ---- structure -----------------------------------------------------
    def contacts(self):
        """{(lower, upper): number of studs}"""
        a, b = self.owner[:, :, :-1].ravel(), self.owner[:, :, 1:].ravel()
        m = (a >= 0) & (b >= 0) & (a != b)
        if self.stud_ok is not None:
            m &= self.stud_ok[:, :, :-1].ravel()
        if not m.any():
            return {}
        pairs, cnt = np.unique(np.stack([a[m], b[m]], 1), axis=0, return_counts=True)
        return {(int(p), int(q)): int(c) for (p, q), c in zip(pairs, cnt)}

    def _labels(self):
        ids = list(self.parts)
        pos = {k: n for n, k in enumerate(ids)}
        con = self.contacts()
        if not ids:
            return {}
        r = [pos[p] for p, _ in con]
        c = [pos[q] for _, q in con]
        _, lab = connected_components(
            coo_matrix((np.ones(len(r)), (r, c)), shape=(len(ids),) * 2), directed=False)
        return {k: -int(lab[n]) - 1 for k, n in pos.items()}   # never collides with part ids

    def fragile(self):
        """Joints of one stud that alone hold two or more parts."""
        g = nx.Graph()
        g.add_nodes_from(self.parts)
        for (p, q), c in self.contacts().items():
            g.add_edge(p, q, studs=c)
        out = []
        total = {}
        for comp in nx.connected_components(g):
            for n in comp:
                total[n] = len(comp)
        for p, q in nx.bridges(g):
            if g[p][q]["studs"] > 1:
                continue
            g.remove_edge(p, q)
            side = len(nx.node_connected_component(g, p))
            g.add_edge(p, q, studs=1)
            if min(side, total[p] - side) >= 2:
                out.append((p, q))
        return out

    def score(self):
        return (len(set(self._labels().values())), len(self.fragile()), len(self.parts))

    def repair(self, seconds):
        end = time.monotonic() + seconds
        cur = self.score()
        misses = 0
        while time.monotonic() < end and misses < 150 and (cur[0] > 1 or cur[1] > 0):
            lab = self._labels()
            if cur[0] > 1:
                sizes = Counter(lab.values())
                main = sizes.most_common(1)[0][0]
                small = sorted({v for v in lab.values() if v != main})
                pick = small[self.rng.integers(len(small))]
                target = [k for k, v in lab.items() if v == pick]
                if len(target) > 12:
                    target = [target[i] for i in self.rng.choice(len(target), 12, replace=False)]
            else:
                fr = self.fragile()
                target = list(fr[self.rng.integers(len(fr))])
            new = self._relay(target, 1 + int(self.rng.integers(2)),
                              float(self.rng.choice([0, 0, .2, .6])), cur)
            misses = 0 if new < cur else misses + 1
            cur = min(new, cur)

    def _relay(self, target, reach, plate_bias, cur):
        """Re-lay the parts around `target`. Undone if the result is worse than `cur`."""
        near = set(target)
        for i in target:
            p = self.parts[i]
            box = self.owner[max(0, p.x - reach):p.x + p.w + reach, max(0, p.y - reach):p.y + p.d + reach,
                             max(0, p.z - 1):p.z + p.h + 1]
            near.update(np.unique(box[box >= 0]).tolist())
        near -= self.locked
        saved = {i: self.parts[i] for i in near}
        todo = np.zeros_like(self.solid)
        for i in near:
            todo[self.parts[i].box] = True
            self.remove(i)
        first_new = self.next
        self.fill(todo, plate_bias=plate_bias)
        new = self.score()
        if new > cur:
            for i in [i for i in self.parts if i >= first_new]:
                self.remove(i)
            for i, p in saved.items():
                self.parts[i] = p
                self.owner[p.box] = i
        return new

    def recolor(self, seconds):
        """Two colours meeting in one straight vertical seam can never lock together.
        Carry one colour a stud across the seam so that a part can span it."""
        end = time.monotonic() + seconds
        cur, changed = self.score(), 0
        for _ in range(200):
            if cur[0] == 1 or time.monotonic() > end:
                break
            lab = self._labels()
            lut = np.zeros(self.next + 1, int)
            for k, v in lab.items():
                lut[k] = -v
            L = np.where(self.owner >= 0, lut[self.owner], 0)
            seams = []
            for ax in (0, 1):
                n = L.shape[ax]
                a, b = L.take(range(n - 1), ax), L.take(range(1, n), ax)
                seams += [(ax, *c) for c in np.argwhere((a > 0) & (b > 0) & (a != b)).tolist()]
            if not seams:
                break
            ax, x, y, z = seams[self.rng.integers(len(seams))]
            one, two = (x, y), (x + (ax == 0), y + (ax == 1))
            if self.rng.random() < .5:
                one, two = two, one
            z0 = z // self.tall * self.tall
            col = self.color[two[0], two[1], z0:z0 + self.tall]
            before = col.copy()
            ids = [int(self.owner[one[0], one[1], z]), int(self.owner[two[0], two[1], z])]
            col[col >= 0] = self.parts[ids[0]].color
            new = self._relay(ids, 1, 0.0, (cur[0] - 1, 10 ** 9, 10 ** 9))
            if new[0] < cur[0]:
                changed += int((before != col).sum())
                cur = new
            else:
                col[:] = before
        return changed

    def strap(self):
        """Join loose pieces to a side neighbour with an extra part above or below."""
        added = 0
        while True:
            lab = self._labels()
            if len(set(lab.values())) <= 1:
                return added
            main = Counter(lab.values()).most_common(1)[0][0]
            lut = np.zeros(self.next + 1, int)
            for k, v in lab.items():
                lut[k] = 1 if v == main else 2
            L = np.where(self.owner >= 0, lut[self.owner], 0)
            spot = None
            nz = L.shape[2]
            for ax in (0, 1):
                a = L.take(range(L.shape[ax] - 1), ax)
                b = L.take(range(1, L.shape[ax]), ax)
                for x, y, z in np.argwhere((a * b) == 2):
                    x2, y2 = (x + 1, y) if ax == 0 else (x, y + 1)
                    for zz in (z - 1, z + 1):
                        if 0 <= zz < nz and L[x, y, zz] == 0 and L[x2, y2, zz] == 0:
                            spot = (int(x), int(y), int(zz), 2 - ax, 1 + ax, int(z))
                            break
                    if spot:
                        break
                if spot:
                    break
            if spot is None:
                return added
            x, y, zz, w, d, z = spot
            c = self.parts[int(self.owner[x, y, z])].color
            p = Part(x, y, zz, w, d, 1, c)
            self.solid[p.box] = True
            self.place(p)
            added += 1

    def drop_loose(self, limit):
        lab = self._labels()
        main = Counter(lab.values()).most_common(1)[0][0]
        groups = defaultdict(list)
        for k, v in lab.items():
            if v != main:
                groups[v].append(k)
        gone = 0
        for ids in groups.values():
            vol = sum(self.parts[i].w * self.parts[i].d * self.parts[i].h for i in ids)
            if vol <= limit:
                for i in ids:
                    self.solid[self.parts[i].box] = False
                    self.remove(i)
                gone += vol
        return gone


def make_layout(grid: Grid, max_len: int = 8, tries: int = 4, seconds: float = 15, seed: int = 0) -> Layout:
    t0 = time.monotonic()
    best = None
    for k in range(tries):
        b = _Builder(grid, max_len, seed + k)
        b.fill(grid.solid.copy())
        if best is None or b.score() < best.score():
            best = b
        if time.monotonic() - t0 > seconds / 2:
            break
    b = best
    b.repair(max(5.0, seconds - (time.monotonic() - t0)))
    notes = list(grid.notes)
    recolored = b.recolor(5) if b.score()[0] > 1 else 0
    if recolored:
        notes.append(f"Changed the colour of {recolored} cell(s) so parts can lock across a colour seam.")
        b.repair(2)
    straps = b.strap()
    if straps:
        notes.append(f"Added {straps} small joining part(s) so nothing is loose.")
    gone = b.drop_loose(limit=max(3, 0.01 * grid.solid.sum()))
    if gone:
        notes.append(f"Left out {gone} cell(s) that no part could hold in place.")

    lift = min(p.z for p in b.parts.values())
    parts = [Part(p.x, p.y, p.z - lift, p.w, p.d, p.h, max(p.color, 0)) for p in b.parts.values()]
    order = sorted(range(len(parts)), key=lambda i: (parts[i].z, parts[i].x // 8, parts[i].y, parts[i].x))
    parts = [parts[i] for i in order]
    ncomp, fragile, _ = b.score()
    if ncomp > 1:
        notes.append(f"WARNING: the model comes apart into {ncomp} pieces. Glue them, or use more studs.")
    if fragile:
        notes.append(f"{fragile} joint(s) rely on a single stud. A drop of glue there is a good idea.")
    shape = tuple(max(getattr(p, a) + getattr(p, s) for p in parts) for a, s in ("xw", "yd", "zh"))
    steps = build_steps(parts, shape)
    return Layout(parts, shape, grid.layer_plates, grid.palette, steps, ncomp - 1, fragile, notes)


def owner_grid(parts, shape):
    o = np.full(shape, -1, int)
    for i, p in enumerate(parts):
        assert (o[p.box] == -1).all(), "parts overlap"
        o[p.box] = i
    return o


def build_steps(parts, shape, per_step: int = 10) -> list[Step]:
    owner = owner_grid(parts, shape)
    cells = [np.argwhere(np.ones((p.w, p.d, p.h), bool)) + (p.x, p.y, p.z) for p in parts]
    under = []
    for p in parts:
        u = owner[p.x:p.x + p.w, p.y:p.y + p.d, p.z - 1] if p.z else np.array([-1])
        under.append(set(u[u >= 0].tolist()))
    return order_steps([p.z for p in parts], cells, under, shape, per_step)


def _lower_first(ids, over, later):
    """Sorts ids so that nothing is placed before a part it reaches over. Also returns
    the ids that have to wait for something in `later`."""
    left, out, wait = list(ids), [], []
    late = set(later)
    while True:
        more = [i for i in left if over[i] & late]
        if not more:
            break
        wait += more
        late |= set(more)
        left = [i for i in left if i not in late]
    while left:
        k = next((k for k, i in enumerate(left) if not over[i] & set(left)), 0)   # 0: a cycle, reported elsewhere
        out.append(left.pop(k))
    return out, wait


def order_steps(z_of, cells, under, shape, per_step: int = 10, over=None) -> list[Step]:
    """Bottom-up order. A part with nothing under it cannot be placed on its own,
    so it waits and is hung under the first part that can carry it.

    z_of: layer of each part; cells: the cells it fills; under: parts it is clipped onto;
    over: parts of the same layer it reaches over, which must be placed before it."""
    group = {}                      # part -> group id (hanging groups only)
    members = defaultdict(list)
    placed = np.zeros(shape, bool)
    done = set()
    steps: list[Step] = []
    ground = min(z_of)

    def put(ids):
        for j in ids:
            placed[tuple(cells[j].T)] = True
            group.pop(j, None)
            done.add(j)

    def in_the_way(j):
        c = cells[j]
        return any(placed[x, y, z + 1:].any() for x, y, z in c.tolist())

    def take(gs):
        return sorted((j for g in gs for j in members.pop(g)), key=lambda j: (z_of[j], j))

    def join_group(i):
        """i rests only on hanging parts: it becomes part of their group."""
        for g in {group[j] for j in under[i] if j in group}:
            for j in members.pop(g):
                group[j] = i
                members[i].append(j)
        group[i] = i
        members[i].append(i)

    for z in sorted(set(z_of)):
        plain, carriers, waiting = [], [], []
        # Parts resting on the model go first, so hanging groups can attach to them.
        for i in [i for i, q in enumerate(z_of) if q == z]:
            hang = {group[j] for j in under[i] if j in group}
            if z == ground or any(j in done for j in under[i]):
                (carriers if hang else plain).append(i)
            else:
                waiting.append(i)
        if over:
            plain, late = _lower_first(plain, over, {*carriers, *waiting})
            carriers = _lower_first(carriers + late, over, set())[0]
        for k in range(0, len(plain), per_step):
            steps.append(Step(plain[k:k + per_step]))
        put(plain)
        for i in carriers:
            # Something i reaches over may rest only on the group i is about to carry.
            todo = _lower_first([j for j in waiting if j not in group and j not in done], over, set())[0] if over else []
            for j in todo:
                if j in over[i] and not any(k in done for k in under[j]):
                    join_group(j)
            sub = take({group[j] for j in under[i] if j in group})
            blocked = any(in_the_way(j) for j in sub)
            if sub:
                steps.append(Step([i], sub, blocked))
            elif steps and len(steps[-1].parts) < per_step and not steps[-1].sub and \
                    all(z_of[j] == z for j in steps[-1].parts):
                steps[-1].parts.append(i)     # its group was already attached by a neighbour
            else:
                steps.append(Step([i]))
            put(sub + [i])
        for i in _lower_first(waiting, over, set())[0] if over else waiting:
            if i in done or i in group:
                continue
            gs = {group[j] for j in under[i] if j in group}
            if any(j in done for j in under[i]):   # its support got attached just now
                sub = take(gs)
                steps.append(Step([i], sub, any(in_the_way(j) for j in sub)))
                put(sub + [i])
                continue
            join_group(i)
    for m in members.values():         # only when the model is in several pieces
        steps.append(Step(sorted(m)))
    return steps
