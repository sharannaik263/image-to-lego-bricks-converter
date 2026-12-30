"""The instructions page: how to print the parts, then how to build the model."""
from __future__ import annotations

from collections import Counter
import html
import json
from pathlib import Path

from .export import FIT_VALUES, color_names, hex_color, part_key
from .geometry import PITCH, PLATE_H, STUD_H, part_name

HERE = Path(__file__).parent


def _label(k):
    return f"{k[1]}×{k[0]} {'brick' if k[2] == 3 else 'plate'}"


def _text_on(c):
    return "#111" if 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 0.5 else "#fff"


def _map_svg(layout, new, old_same, under, shape, hexes, palette, crop=False, hang=()):
    """Top view of one layer. Low x is on the left."""
    ps = layout.parts
    if crop:
        x0, y0 = min(ps[i].x for i in new), min(ps[i].y for i in new)
        x1, y1 = max(ps[i].x + ps[i].w for i in new), max(ps[i].y + ps[i].d for i in new)
    else:
        x0, y0, x1, y1 = 0, 0, shape[0], shape[1]
    C = 14
    W, H = (x1 - x0) * C + 4, (y1 - y0) * C + 4
    out = [f'<svg class="map" viewBox="0 0 {W} {H}" style="width:{W}px" role="img" aria-label="Top view of this layer">']
    if not crop:
        out.append(f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" class="bed"/>')

    def rect(p, cls, fill=None):
        X, Y = (p.x - x0) * C + 2, (y1 - p.y - p.d) * C + 2
        st = f' style="fill:{fill}"' if fill else ""
        return X, Y, f'<rect x="{X + .5}" y="{Y + .5}" width="{p.w * C - 1}" height="{p.d * C - 1}" rx="1.5" class="{cls}"{st}/>'
    for i in under:
        out.append(rect(ps[i], "under")[2])
    for i in old_same:
        out.append(rect(ps[i], "same")[2])
    for i in new:
        p = ps[i]
        X, Y, r = rect(p, "new", hexes[p.color])
        out.append(r)
        ink = _text_on(palette[p.color])
        for a in range(p.w):
            for b in range(p.d):
                out.append(f'<circle cx="{X + a * C + C / 2}" cy="{Y + b * C + C / 2}" r="3.6" fill="none" stroke="{ink}" stroke-opacity=".45"/>')
    for i in hang:
        out.append(rect(ps[i], "hung")[2])
    out.append("</svg>")
    return "".join(out)


def _chips(layout, ids, hexes, names):
    lp = layout.layer_plates
    cnt = Counter((part_key(layout.parts[i], lp), layout.parts[i].color) for i in ids)
    return "".join(
        f'<li><i style="background:{hexes[c]}"></i><b>{n}×</b> {_label(k)} <span>{names[c]}</span></li>'
        for (k, c), n in sorted(cnt.items(), key=lambda kv: (-kv[0][0][2], -kv[0][0][0] * kv[0][0][1])))


def write_instructions(path, title, layout, counts, plates, grams, fit, bed):
    hexes = [hex_color(c) for c in layout.palette]
    names = color_names(layout.palette)
    ps, lp = layout.parts, layout.layer_plates
    step_of = {}
    for n, s in enumerate(layout.steps, 1):
        for i in s.parts + s.sub:
            step_of[i] = n
    model = {"shape": layout.shape, "zscale": PLATE_H * lp / PITCH, "palette": hexes,
             "parts": [[p.x, p.y, p.z, p.w, p.d, p.h, p.color, step_of[i]] for i, p in enumerate(ps)]}
    mm = [layout.shape[0] * PITCH * fit.scale, layout.shape[1] * PITCH * fit.scale,
          (layout.shape[2] * lp * PLATE_H + STUD_H) * fit.scale]

    # ---- build steps
    cards = []
    placed = set()
    for n, s in enumerate(layout.steps, 1):
        z = ps[s.parts[0]].z
        same = [i for i in placed if ps[i].z <= z < ps[i].z + ps[i].h]
        under = [i for i in placed if ps[i].z <= z - 1 < ps[i].z + ps[i].h and i not in set(same)]
        body = ""
        if s.sub:
            maps = "".join(
                f'<figure>{_map_svg(layout, [i for i in s.sub if ps[i].z == zz], [], [], layout.shape, hexes, layout.palette, crop=True)}'
                f"<figcaption>{'Bottom' if k == 0 else 'Then on top'}</figcaption></figure>"
                for k, zz in enumerate(sorted({ps[i].z for i in s.sub})))
            how = ("It cannot be lowered in from above, so clip it on from underneath or from the side after placing the main part."
                   if s.blocked else "Place the two together.")
            many = len(s.sub) > 1
            body += (f'<p class="hang"><b>These hang from underneath.</b> '
                     f'{"Put this small piece together first, then clip it" if many else "Clip this part"} '
                     f'under the part shown in the main map, where the dashed outline is. {how}</p><div class="subs">{maps}</div>')
        body += _map_svg(layout, s.parts, same, under, layout.shape, hexes, layout.palette, hang=s.sub)
        cards.append(f'<article class="step" id="s{n}" data-n="{n}"><header><h3>{n}</h3><span>Layer {z + 1} of {layout.shape[2]}</span>'
                     f'<button type="button" data-go="{n}">Show in 3D</button></header>'
                     f'<ul class="chips">{_chips(layout, s.sub + s.parts, hexes, names)}</ul>{body}</article>')
        placed.update(s.parts + s.sub)

    # ---- printing
    rows = "".join(
        f'<tr><td><label><input type="checkbox" data-k="{html.escape(p.file)}"> {html.escape(p.file)}</label></td>'
        f'<td><i class="sw" style="background:{hexes[p.color]}"></i> {names[p.color]}</td><td class="num">{len(p.items)}</td></tr>'
        for p in plates)
    types = sorted({k for k, _ in counts}, key=lambda k: (-k[2], -k[0] * k[1]))
    head = "".join(f'<th class="num"><i class="sw" style="background:{h}"></i> {n}</th>' for h, n in zip(hexes, names))
    prow = "".join(f"<tr><td>{_label(k)}</td>" + "".join(f'<td class="num">{counts.get((k, c), 0) or "–"}</td>' for c in range(len(hexes)))
                   + f"<td><code>parts/{part_name(*k)}.stl</code></td></tr>" for k in types)
    fil = ", ".join(f"about {max(1, round(g))} g {names[c]}" for c, g in sorted(grams.items()))

    plate_section = ("<p>Open each file from the <code>plates</code> folder in your slicer, choose the filament colour, slice and print. "
                     "Tick them off here:</p><div class=\"scroll\"><table><tr><th>File</th><th>Colour</th><th class=\"num\">Parts</th></tr>"
                     f"{rows}</table></div>")
    part_section = (f'<h2 id="parts">Parts list</h2><div class="scroll"><table><tr><th>Part</th>{head}'
                    f"<th>Single file, for reprints</th></tr>{prow}</table></div>")
    render_page(path, title, layout.notes, fit, bed, mm, fil, len(ps), len(plates), cards, model, {
        "PLATESECTION": plate_section, "PARTSECTION": part_section, "SUPPORTS": "Off", "TOGGLE": "", "BUILDINTRO": "",
        "TESTINTRO": "It has five test bricks marked with one to five notches, plus one plain brick.",
        "MATERIAL": "PLA or PETG. Use the same material as your fit test"})
    return model


def render_page(path, title, note_list, fit, bed, mm, fil, n_parts, n_plates, cards, model, slots):
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in note_list)
    fits = "".join(f"<tr><td>{'▮' * (i + 1)} ({i + 1})</td><td class='num'>{v:.2f}</td></tr>" for i, v in enumerate(FIT_VALUES))
    page = (HERE / "instructions.html").read_text(encoding="utf-8")
    sub = {
        "TITLE": html.escape(title), "NPARTS": str(n_parts), "NSTEPS": str(len(cards)),
        "NPLATES": str(n_plates), "SIZE": " × ".join(f"{v / 10:.1f}" for v in mm) + " cm", "FILAMENT": fil,
        "NOTES": f'<ul class="notes">{notes}</ul>' if notes else "",
        "FITS": fits, "CLEAR": f"{fit.clearance:.2f}", "SCALE": f"{fit.scale:g}", "BED": f"{bed[0]:g} × {bed[1]:g} mm",
        **slots,
        "STEPS": "".join(cards), "MODEL": json.dumps(model, separators=(",", ":")).replace("</", "<\\/"),
        "VIEWER": (HERE / "viewer.js").read_text(encoding="utf-8"),
    }
    for k, v in sub.items():
        page = page.replace("{{" + k + "}}", v)
    Path(path).write_text(page, encoding="utf-8")
