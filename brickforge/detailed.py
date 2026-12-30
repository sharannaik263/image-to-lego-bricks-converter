"""Print files and instructions for the Detailed style."""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import zipfile

import numpy as np

from .export import (DENSITY, FIT_VALUES, GAP, color_names, hex_color, pack, write_3mf, write_stl)
from .geometry import Fit, fit_test, make_part, to_arrays
from .instructions import _text_on, render_page
from .sculpt import Model
from . import wheels as wh

PER_PLATE = 60
SUPPORT_GAP = 9           # mm between pieces that need room for supports
TOWER = 62                # mm kept free at the back of multi-colour plates for the purge tower


def label_pieces(m: Model):
    """Numbers follow the building order. Plain bricks and wheel parts that are
    identical share a name instead of having a number each."""
    names, n = {}, 0
    for s in m.steps:
        for i in s.sub + s.parts:
            p = m.pieces[i]
            if p.kind == "brick":
                a, b = sorted(p.size)
                names[i] = f"{a}x{b}"
            elif p.kind in ("rod", "rim", "tyre"):
                names[i] = p.kind
            else:
                n += 1
                names[i] = str(n)
    return names


def split_colors(p):
    """[(colour, solid on the bed)] with the main colour first."""
    if not p.skins:
        return [(p.color, p.print_solid)]
    x, y, z = p.solid.bounding_box()[:3]
    base, out = p.print_solid, []
    for c, s in p.skins:
        s = s.translate((-x, -y, -z))
        base = base - s
        out.append((c, s))
    return [(p.color, base)] + out


def plan_plates(m: Model, names, bed, multicolor: bool):
    """[(group title, support?, [(piece, x, y)])]. Each plate holds pieces that are
    built one after the other, so finished plates can be built straight away."""
    order = [i for s in m.steps for i in s.sub + s.parts]
    groups = defaultdict(list)
    for i in order:
        p = m.pieces[i]
        key = (-1 if multicolor and p.kind in ("sculpted", "brick", "chassis") else p.color, p.supports)
        groups[key].append(i)
    out = []
    for (c, sup), ids in sorted(groups.items()):
        while ids:
            take = min(PER_PLATE, len(ids))
            while True:
                sizes = []
                for i in ids[:take]:
                    b = m.pieces[i].print_solid.bounding_box()
                    sizes.append((i, b[3], b[4]))
                beds = pack(sizes, (bed[0], bed[1] - TOWER) if c < 0 else bed, SUPPORT_GAP if sup else GAP)
                if len(beds) == 1:
                    break
                take = max(1, min(take - 1, len(beds[0])))
            out.append((c, sup, beds[0]))
            ids = ids[take:]
    return out


def write_color_3mf(path, items):
    """Every piece is one object whose parts use different filaments.
    items: [(name, [(colour, solid)], x, y)]

    The filament numbers are in the file Bambu Studio and OrcaSlicer keep them in.
    The file does not claim to be a Bambu project: it has no printer settings, and
    Bambu Studio 2.8 crashes on projects without them."""
    meshes, objects, build, conf = [], [], [], []
    nid = 1
    for name, bodies, x, y in items:
        ids = []
        for c, s in bodies:
            v, f = to_arrays(s)
            if not len(f):
                continue
            vs = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{d:.4f}"/>' for a, b, d in v)
            fs = "".join(f'<triangle v1="{a}" v2="{b}" v3="{d}"/>' for a, b, d in f)
            meshes.append(f'<object id="{nid}" type="model"><mesh><vertices>{vs}</vertices><triangles>{fs}</triangles></mesh></object>')
            ids.append((nid, c))
            nid += 1
        comp = "".join(f'<component objectid="{i}"/>' for i, _ in ids)
        objects.append(f'<object id="{nid}" type="model"><components>{comp}</components></object>')
        build.append(f'<item objectid="{nid}" transform="1 0 0 0 1 0 0 0 1 {x:.3f} {y:.3f} 0" printable="1"/>')
        parts = "".join(f'<part id="{i}" subtype="normal_part"><metadata key="name" value="{html.escape(name)}"/>'
                        f'<metadata key="extruder" value="{c + 1}"/></part>' for i, c in ids)
        conf.append(f'<object id="{nid}"><metadata key="name" value="{html.escape(name)}"/>'
                    f'<metadata key="extruder" value="{ids[0][1] + 1}"/>{parts}</object>')
        nid += 1
    model = ('<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(meshes)}{"".join(objects)}</resources><build>{"".join(build)}</build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   '<Default Extension="config" ContentType="text/xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", f'<?xml version="1.0" encoding="UTF-8"?><config>{"".join(conf)}</config>')


def write_fit_test(path, m: Model, fit: Fit):
    """The usual fit bricks, plus a wheel, a short rod and a bearing to try rolling."""
    objs, items = {}, []
    step = 22
    for i, (c, s) in enumerate(fit_test(FIT_VALUES), 1):
        objs[i] = (f"clearance_{c:.2f}_{i}_notches", s)
        items.append((i, 60 + (i - 1) * step, 60))
    objs[20] = ("plain_brick", make_part(2, 2, 3, Fit(0.08)))
    items.append((20, 60, 60 + step))
    if m.axles:
        r, w = m.axles.radius, m.axles.width
        ones = np.ones((2, 2), bool)
        for k, (name, s) in enumerate([("test_bearing", wh.chassis_block(2, ones, ones, fit.clearance)),
                                       ("test_rod", wh.rod(16 + wh.SIDE_PLAY + max(4.0, w - 2.2))),
                                       ("test_rim", wh.rim(r, w, fit.clearance)), ("test_tyre", wh.tyre(r, w, fit.clearance))]):
            b = s.bounding_box()
            objs[30 + k] = (name, s.translate((-b[0], -b[1], -b[2])))
            items.append((30 + k, 90 + (k % 2) * 45, 60 + step + (k // 2) * 25))
    write_3mf(path, objs, items)


def _b64(a):
    return base64.b64encode(a.tobytes()).decode()


def view_model(m: Model, step_of):
    """Meshes for the 3D view, reduced to what a screen can show."""
    lo = np.min([p.solid.bounding_box()[:3] for p in m.pieces], axis=0)
    hi = np.max([p.solid.bounding_box()[3:] for p in m.pieces], axis=0)
    unit = 0.02
    V, F, E, bodies = [], [], [], []
    nv = nf = ne = 0
    for i, p in enumerate(m.pieces):
        base, todo = p.solid, []
        for c, s in p.skins:
            base = base - s
            todo.append((c, s, False))
        for c, s, edges in [(p.color, base, True)] + todo:
            s = s.simplify(0.12)
            v, f = to_arrays(s)
            if not len(f):
                continue
            v = v - lo
            seg = _edges(p.solid.simplify(0.12), lo) if edges else np.zeros((0, 3))
            V.append(v)
            F.append(f + nv)
            E.append(seg)
            bodies.append([nf, len(f), ne, len(seg) // 2, c, p.color, step_of[i]])
            nv, nf, ne = nv + len(v), nf + len(f), ne + len(seg)
    q = lambda a: np.round(np.vstack(a) / unit).astype("<i2")
    return {"size": [float(x) for x in hi - lo], "palette": [hex_color(c) for c in m.palette], "bodies": bodies,
            "mesh": {"unit": unit, "v": _b64(q(V)), "f": _b64(np.vstack(F).astype("<u4")), "e": _b64(q(E))}}, hi - lo


def _edges(s, lo, angle=32):
    """Lines along the sharp edges of a piece."""
    v, f = to_arrays(s)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    face = np.tile(np.arange(len(f)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face = key[order], face[order]
    same = np.flatnonzero((key[1:] == key[:-1]).all(1))
    sharp = (n[face[same]] * n[face[same + 1]]).sum(1) < np.cos(np.radians(angle))
    return v[key[same[sharp]]].reshape(-1, 3) - lo


def _outline_svg(m, names, new, same, under, hang=(), crop=False):
    C = 16
    cells = {i: sorted({(x, y) for x, y, z in m.pieces[i].cells}) for i in {*new, *same, *under, *hang}}
    if crop:
        xs = [c for i in new for c in cells[i]]
        x0, y0 = min(c[0] for c in xs), min(c[1] for c in xs)
        x1, y1 = max(c[0] for c in xs) + 1, max(c[1] for c in xs) + 1
    else:
        x0, y0, (x1, y1) = 0, 0, m.shape[:2]
    W, H = (x1 - x0) * C + 4, (y1 - y0) * C + 4
    out = [f'<svg class="map" viewBox="0 0 {W} {H}" style="width:{W}px" role="img" aria-label="Top view of this layer">']
    if not crop:
        out.append(f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" class="bed"/>')

    def shape(i, cls, fill=None):
        s = set(cells[i])
        px = lambda x, y: f"{(x - x0) * C + 2} {(y1 - y) * C + 2}"
        body = "".join(f"M{px(x, y)}h{C}v-{C}h-{C}z" for x, y in s)
        rim = "".join(f"M{px(*a)}L{px(*b)}" for x, y in s for (dx, dy), a, b in
                      (((-1, 0), (x, y), (x, y + 1)), ((1, 0), (x + 1, y), (x + 1, y + 1)),
                       ((0, -1), (x, y), (x + 1, y)), ((0, 1), (x, y + 1), (x + 1, y + 1))) if (x + dx, y + dy) not in s)
        st = f' style="fill:{fill};stroke:none"' if fill else ' style="stroke:none"'
        return (f'<path d="{body}" class="{cls}"{st}/>' if cls != "hung" else "") + f'<path d="{rim}" class="{cls}" style="fill:none"/>'
    for i in under:
        out.append(shape(i, "under"))
    for i in same:
        out.append(shape(i, "same"))
    for i in new:
        out.append(shape(i, "new", hex_color(m.palette[m.pieces[i].color])))
    for i in hang:
        out.append(shape(i, "hung"))
    for i in new:                       # numbers last, on the cell nearest the middle of the piece
        c = np.array(cells[i])
        q = c[np.abs(c - c.mean(0)).sum(1).argmin()]
        x, y = (q[0] - x0 + .5) * C + 2, (y1 - q[1] - .5) * C + 2
        out.append(f'<text x="{x}" y="{y}" fill="{_text_on(m.palette[m.pieces[i].color])}">{names[i]}</text>')
    return "".join(out) + "</svg>"


def _plate_svg(m, names, items, bed):
    out = [f'<svg class="plate" viewBox="0 0 {bed[0]} {bed[1]}" role="img" aria-label="Where each piece is on this plate">']
    for i, x, y in items:
        p = m.pieces[i]
        polys = p.print_solid.project().simplify(0.4).to_polygons()
        d = "".join("M" + "L".join(f"{x + a:.1f} {bed[1] - y - b:.1f}" for a, b in q) + "z" for q in polys)
        out.append(f'<path d="{d}" fill="{hex_color(m.palette[p.color])}" stroke="#0006" stroke-width=".5" fill-rule="evenodd"/>')
        b = p.print_solid.bounding_box()
        if p.kind not in ("rim", "tyre", "rod"):
            out.append(f'<text x="{x + b[3] / 2:.1f}" y="{bed[1] - y - b[4] / 2:.1f}" fill="{_text_on(m.palette[p.color])}" '
                       f'style="font-size:7px">{names[i]}</text>')
    return "".join(out) + "</svg>"


def export(m: Model, out: Path, title: str, fit: Fit, bed):
    names = label_pieces(m)
    cname = color_names(m.palette)
    for d in ("parts", "plates", "plates_multicolour"):
        (out / d).mkdir(parents=True, exist_ok=True)
    seen = {}
    for i, p in enumerate(m.pieces):
        file = f"{'brick_' if p.kind == 'brick' else 'piece_' if names[i].isdigit() else ''}{names[i].zfill(3) if names[i].isdigit() else names[i]}.stl"
        if file not in seen:
            write_stl(out / "parts" / file, p.print_solid)
            seen[file] = i
    grams = defaultdict(float)
    for p in m.pieces:
        grams[p.color] += p.print_solid.volume() * DENSITY

    def shown(i):
        return names[i] if not names[i].isdigit() else f"piece_{names[i]}"
    sets = {}
    has_skins = any(p.skins for p in m.pieces)
    for multi in ([False, True] if has_skins else [False]):
        done = []
        for n, (c, sup, items) in enumerate(plan_plates(m, names, bed, multi), 1):
            tag = "colours" if c < 0 else cname[c].replace(" ", "_")
            fn = f"plate_{n:02d}_{tag}{'_supports' if sup else ''}.3mf"
            if multi:
                write_color_3mf(out / "plates_multicolour" / fn, [(shown(i), split_colors(m.pieces[i]), x, y) for i, x, y in items])
            else:
                write_3mf(out / "plates" / fn, {i + 1: (shown(i), m.pieces[i].print_solid) for i, _, _ in items},
                          [(i + 1, x, y) for i, x, y in items])
            done.append((fn, c, sup, items))
        sets[multi] = done
    write_fit_test(out / "fit_test.3mf", m, fit)

    step_of = {i: n for n, s in enumerate(m.steps, 1) for i in s.parts + s.sub}
    plate_of = {i: n for n, (_, _, _, items) in enumerate(sets[False], 1) for i, _, _ in items}
    color_plate = {i: n for n, (_, _, _, items) in enumerate(sets.get(True, []), 1) for i, _, _ in items}
    with open(out / "parts_list.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["piece", "kind", "main colour", "build step", "plate", "multi-colour plate", "needs supports"])
        for i in sorted(step_of, key=lambda i: (step_of[i], names[i].zfill(4))):
            p = m.pieces[i]
            w.writerow([names[i], p.kind, cname[p.color], step_of[i], plate_of[i], color_plate.get(i, ""), "yes" if p.supports else "no"])
    view, size = view_model(m, step_of)
    cards = _cards(m, names, cname, plate_of, color_plate)
    _page(out / "instructions.html", m, title, fit, bed, size, grams, cname, names, sets, cards, view)
    return {"plates": len(sets[False]), "grams": {cname[c]: round(g) for c, g in sorted(grams.items())}, "model": view}


def _cards(m, names, cname, plate_of, color_plate):
    cards, placed = [], []
    for n, s in enumerate(m.steps, 1):
        ids = s.sub + s.parts
        kinds = {m.pieces[i].kind for i in ids}
        cnt = Counter((names[i], m.pieces[i].color, plate_of[i], color_plate.get(i)) for i in ids)
        word = lambda nm: f"piece {nm}" if nm.isdigit() else (f"{nm.replace('x', '×')} brick" if nm[0].isdigit() else nm)
        chips = "".join(f'<li><i style="background:{hex_color(m.palette[c])}"></i><b>{(str(k) + "× ") if k > 1 else ""}{word(nm)}</b> '
                        f"<span>{cname[c]}, plate {pl}{f' or multi-colour {mp}' if mp else ''}</span></li>" for (nm, c, pl, mp), k in cnt.items())
        if kinds == {"rod"}:
            sub, body = "Axles", ("<p>Slide a rod sideways through the hole in each chassis block, front and rear, until it sticks out "
                                  "equally on both sides. It must spin freely. If it is stiff, turn it back and forth a few times or sand it lightly.</p>")
        elif kinds == {"rim", "tyre"}:
            sub, body = "Wheels", ("<p>Push each tyre over a rim from the back until it meets the lip. Then line up the flat sides of the rod with the "
                                   "hole in the rim and press the wheels on, spokes facing out. Leave a hair of play so they roll. "
                                   "Once they roll well, a tiny drop of glue inside the rim keeps them on for rough play.</p>")
        else:
            z = m.pieces[s.parts[0]].z
            layers = lambda i: {c[2] for c in m.pieces[i].cells}
            same = [i for i in placed if z in layers(i)]
            under = [i for i in placed if z - 1 in layers(i) and i not in set(same)]
            sub, body = f"Layer {z + 1} of {m.shape[2]}", ""
            if "chassis" in kinds:
                body += "<p>This step has a chassis block: the piece with a round hole through it. An axle goes in at the end.</p>"
            if s.sub:
                maps = "".join(f"<figure>{_outline_svg(m, names, [i for i in s.sub if m.pieces[i].z == zz], [], [], crop=True)}"
                               f"<figcaption>{'Bottom' if k == 0 else 'Then on top'}</figcaption></figure>"
                               for k, zz in enumerate(sorted({m.pieces[i].z for i in s.sub})))
                how = ("They cannot be lowered in from above, so clip them on from underneath after placing the main piece."
                       if s.blocked else "Then place it all together.")
                body += (f'<p class="hang"><b>These hang from underneath.</b> Clip them under the piece in the main map, where the '
                         f'dashed outline is. {how}</p><div class="subs">{maps}</div>')
            body += _outline_svg(m, names, s.parts, same, under, hang=s.sub)
        cards.append(f'<article class="step" id="s{n}" data-n="{n}"><header><h3>{n}</h3><span>{sub}</span>'
                     f'<button type="button" data-go="{n}">Show in 3D</button></header><ul class="chips">{chips}</ul>{body}</article>')
        placed += ids
    return cards


def _page(path, m, title, fit, bed, size, grams, cname, names, sets, cards, view):
    def table(done, folder):
        return "".join(f'<tr><td><label><input type="checkbox" data-k="{folder}{html.escape(fn)}"> {html.escape(fn)}</label></td>'
                       f"<td>{'your multi-colour filaments' if c < 0 else cname[c]}</td><td>{'On' if sup else 'Off'}</td>"
                       f'<td class="num">{len(items)}</td></tr>' for fn, c, sup, items in done)
    head = '<tr><th>File</th><th>Filament</th><th>Supports</th><th class="num">Pieces</th></tr>'
    text = ("<p>Print the <code>plates</code> folder with one filament per plate. Tick them off here:</p>"
            f'<div class="scroll"><table>{head}{table(sets[False], "plates/")}</table></div>')
    if True in sets:
        order = ", ".join(f"{i + 1} = {n}" for i, n in enumerate(cname))
        text += (f"<h3>With a multi-colour printer (AMS)</h3><p>Print the <code>plates_multicolour</code> folder <b>instead</b>. Windows, lights and vents "
                 f"then get their exact shape. In the slicer, add {len(cname)} filaments in this order <b>before</b> opening a plate: {order}. "
                 "The empty strip at the back of each plate is for the purge tower: put it there, clear of the pieces. If the pieces open in one colour, "
                 "use the <code>plates</code> folder.</p>"
                 f'<div class="scroll"><table>{head}{table(sets[True], "multi/")}</table></div>')
    def maps(done):
        return '<div class="plates">' + "".join(
            f"<figure>{_plate_svg(m, names, items, bed)}<figcaption>Plate {n}: {html.escape(fn)}</figcaption></figure>"
            for n, (fn, _, _, items) in enumerate(done, 1)) + "</div>"
    parts = ('<h2 id="parts">Which piece is which</h2><p>Every sculpted piece is different, so <b>keep each plate\'s pieces together</b> and use these '
             "maps to find their numbers. They show the plates from above with the front of the bed at the bottom. "
             'A broken piece can be reprinted from <code>parts/piece_NNN.stl</code>.</p>'
             + (f'<h3>One filament per plate</h3>{maps(sets[False])}<h3>Multi-colour plates</h3>{maps(sets[True])}' if True in sets else maps(sets[False])))
    fil = "about " + ", ".join(f"{max(1, round(g))} g {cname[c]}" for c, g in sorted(grams.items())) + " if printed solid"
    test = "It has five test bricks marked with one to five notches and one plain brick."
    if m.axles:
        test += " It also has a rod, a bearing, a rim and a tyre, so you can check that a wheel turns."
    tog = ('<div class="bar2"><label><input type="checkbox" id="plain"> Show one filament per piece</label></div>' if True in sets else "")
    render_page(path, title, m.notes, fit, bed, size, fil, len(m.pieces), len(sets[False]), cards, view, {
        "PLATESECTION": text, "PARTSECTION": parts, "TOGGLE": tog, "BUILDINTRO": "<p>Place the pieces of a step in the order they are listed: a few reach over the edge of a neighbour, which has to go in first.</p>", "TESTINTRO": test,
        "SUPPORTS": "Only for plates marked “supports”: tree supports, on build plate only. No brim",
        "MATERIAL": "PLA or PETG. TPU for the tyres if you have it, they grip better"})
