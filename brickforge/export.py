"""STL and 3MF files, and packing parts onto the print bed."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
from pathlib import Path
import struct
import zipfile

import numpy as np

from .geometry import Fit, PITCH, fit_test, make_part, part_name, to_arrays
from .voxelize import perceptual

DENSITY = 1.24e-3     # g/mm3, PLA
MAX_PER_PLATE = 150    # more is slow to slice, and one loose part can ruin the whole plate
GAP = 3.0             # mm between parts
MARGIN = 8.0          # mm kept free around the bed
CORNER = 30.0         # front-left corner kept free (purge / cutter area on some printers)

NAMES = {"white": (.95, .95, .95), "light grey": (.68, .68, .68), "dark grey": (.36, .36, .38), "grey": (.54, .54, .56), "silver": (.79, .8, .82),
         "black": (.1, .1, .1), "red": (.8, .1, .1), "dark red": (.45, .06, .08), "orange": (.95, .5, .1),
         "yellow": (.96, .8, .1), "gold": (.8, .6, .2), "tan": (.85, .75, .55), "brown": (.4, .25, .13),
         "green": (.15, .55, .2), "lime": (.6, .8, .2), "dark green": (.08, .3, .15), "teal": (.1, .55, .55),
         "light blue": (.5, .75, .92), "blue": (.1, .3, .75), "navy": (.08, .12, .32),
         "purple": (.45, .2, .6), "pink": (.95, .55, .7)}


@dataclass
class Plate:
    file: str
    color: int
    items: list          # [((w, d, h_plates), x, y)]


def color_names(palette) -> list[str]:
    out, keys = [], list(NAMES)
    known = perceptual(np.array(list(NAMES.values())))
    chroma, hue = np.hypot(known[:, 1], known[:, 2]), np.arctan2(known[:, 2], known[:, 1])
    for c in palette:
        # Colours from a photo are pale, so go by hue first: a washed-out red is still "red".
        L, a, b = perceptual(np.array([c], float))[0]
        c0 = np.hypot(a, b)
        turn = np.degrees(np.abs(np.angle(np.exp(1j * (hue - np.arctan2(b, a))))))
        if c0 < 12:
            cost = (known[:, 0] - L) ** 2 + np.where(chroma < 12, 0, 1e4)
        else:
            cost = (known[:, 0] - L) ** 2 + 0.3 * turn ** 2 + 8 * (np.sqrt(chroma) - np.sqrt(c0)) ** 2 + np.where(chroma < 12, 1e4, 0)
        base = keys[int(cost.argmin())]
        name, k = base, 2
        while name in out:
            name, k = f"{base} {k}", k + 1
        out.append(name)
    return out


def hex_color(c) -> str:
    return "#" + "".join(f"{round(max(0, min(1, float(v))) * 255):02x}" for v in c)


def part_key(p, layer_plates):
    """Orientation-free type: longest side along x."""
    return (max(p.w, p.d), min(p.w, p.d), p.h * layer_plates)


def write_stl(path, m):
    v, f = to_arrays(m)
    tri = v[f].astype("<f4")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"brickforge".ljust(80, b" ") + struct.pack("<I", len(tri)) + rec.tobytes())


def write_3mf(path, objects, items):
    """objects: {id: (name, manifold)}; items: [(id, x, y)]"""
    res = []
    for oid, (name, m) in objects.items():
        v, f = to_arrays(m)
        vs = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
        fs = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
        res.append(f'<object id="{oid}" type="model" name="{name}"><mesh><vertices>{vs}</vertices>'
                   f"<triangles>{fs}</triangles></mesh></object>")
    build = "".join(f'<item objectid="{o}" transform="1 0 0 0 1 0 0 0 1 {x:.3f} {y:.3f} 0"/>' for o, x, y in items)
    xml = ('<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
           f'<resources>{"".join(res)}</resources><build>{build}</build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/'
                   '2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                   'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.'
                   '3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://'
                   'schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", xml)


def pack(sizes, bed, gap=GAP):
    """Shelf packing. sizes: [(key, w, d)] in mm. Returns [[(key, x, y)], ...] per bed."""
    sizes = sorted(sizes, key=lambda s: (-s[2], -s[1]))
    lim_x, lim_y = bed[0] - MARGIN, bed[1] - MARGIN
    plates = []          # each: [items, shelves]; shelf: [y, depth, next_x]
    for key, w, d in sizes:
        if w > lim_x - CORNER or d > lim_y - MARGIN:
            raise ValueError("A part is larger than the print bed. Lower the scale or the longest-brick limit.")
        for items, shelves in plates:
            if len(items) >= MAX_PER_PLATE:
                continue
            for sh in shelves:
                if d <= sh[1] and sh[2] + w <= lim_x:
                    items.append((key, sh[2], sh[0]))
                    sh[2] += w + gap
                    break
            else:
                y = shelves[-1][0] + shelves[-1][1] + gap
                if y + d > lim_y:
                    continue
                x = CORNER if y < CORNER else MARGIN
                shelves.append([y, d, x + w + gap])
                items.append((key, x, y))
            break
        else:
            plates.append(([(key, CORNER, MARGIN)], [[MARGIN, d, CORNER + w + gap]]))
    return [p[0] for p in plates]


def export_parts(layout, out: Path, fit: Fit, bed=(256, 256)):
    """Writes parts/, plates/ and parts_list.csv. Returns (counts, plates, grams per colour)."""
    (out / "parts").mkdir(parents=True, exist_ok=True)
    (out / "plates").mkdir(exist_ok=True)
    lp = layout.layer_plates
    counts = Counter((part_key(p, lp), p.color) for p in layout.parts)
    types = sorted({k for k, _ in counts}, key=lambda k: (-k[2], k[1], k[0]))
    mesh = {k: make_part(*k, fit) for k in types}
    for k in types:
        write_stl(out / "parts" / f"{part_name(*k)}.stl", mesh[k])

    names = color_names(layout.palette)
    plates, grams = [], defaultdict(float)
    for c in range(len(layout.palette)):
        todo = []
        for k in types:
            n = counts.get((k, c), 0)
            grams[c] += n * mesh[k].volume() * DENSITY
            todo += [(k, k[0] * PITCH * fit.scale, k[1] * PITCH * fit.scale)] * n
        for items in (pack(todo, bed) if todo else []):
            fn = f"plate_{len(plates) + 1:02d}_{names[c].replace(' ', '_')}.3mf"
            ids = {k: i + 1 for i, k in enumerate(sorted({i[0] for i in items}))}
            write_3mf(out / "plates" / fn, {ids[k]: (part_name(*k), mesh[k]) for k in ids},
                      [(ids[k], x, y) for k, x, y in items])
            plates.append(Plate(fn, c, items))
    with open(out / "parts_list.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "colour", "quantity", "file"])
        for (k, c), n in sorted(counts.items(), key=lambda kv: (kv[0][1], types.index(kv[0][0]))):
            w.writerow([part_name(*k), names[c], n, f"parts/{part_name(*k)}.stl"])
    return counts, plates, dict(grams)


FIT_VALUES = (0.0, 0.04, 0.08, 0.12, 0.16)


def export_fit_test(path, scale=1.0):
    objs, items = {}, []
    step = 2 * PITCH * scale + 6
    for i, (c, m) in enumerate(fit_test(FIT_VALUES, scale), 1):
        objs[i] = (f"clearance_{c:.2f}_{i}_notches", m)
        items.append((i, 60 + (i - 1) * step, 60))
    objs[99] = ("plain_brick", make_part(2, 2, 3, Fit(0.08, scale)))
    items.append((99, 60, 60 + step))
    write_3mf(path, objs, items)
