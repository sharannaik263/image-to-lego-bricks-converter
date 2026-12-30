"""File in, folder of printable parts and instructions out."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile

import numpy as np

from . import images, photo
from .export import color_names, export_fit_test, export_parts
from .geometry import Fit
from .instructions import write_instructions
from .layout import make_layout
from .voxelize import InputError, flat_base, hollow, load_mesh, voxelize

MESH_EXT = {".stl", ".obj", ".glb", ".gltf", ".ply", ".3mf", ".off"}


@dataclass
class Options:
    studs: int = 24            # length of the longest side
    style: str = "bricks"      # bricks, or detailed = sculpted pieces with rolling wheels
    rolling: bool = True       # detailed only
    wheels: tuple | None = None      # front, rear, diameter in % of the length, when not found automatically
    detail: str = "fine"       # fine = plates and bricks, chunky = bricks only
    colors: int = 1
    hollow: bool = False
    max_len: int = 8           # longest part, in studs
    clearance: float = 0.05
    scale: float = 1.0         # 1.0 = fits store-bought bricks
    bed: tuple = (256.0, 256.0)
    up: str = "auto"
    turn: int = 0
    flat: bool = False         # single picture: flat figure even if the photo model is installed
    mirror: bool = True        # single picture: make left and right match
    real_size: tuple | None = None   # true (length, width, height) in any unit, corrects proportions
    depth: float = 0.25        # flat figure thickness, as a fraction of its longest side
    seed: int = 0

    def check(self):
        def need(ok, msg):
            if not ok:
                raise InputError(msg)
        need(4 <= self.studs <= 80, "Length must be between 4 and 80 studs.")
        need(self.detail in ("fine", "chunky"), "Detail must be fine or chunky.")
        need(self.style in ("bricks", "detailed"), "Style must be bricks or detailed.")
        need(self.style == "bricks" or self.scale == 1, "The detailed style only comes in the standard brick size.")
        need(self.style == "bricks" or self.studs >= 16, "The detailed style needs a length of at least 16 studs.")
        need(self.wheels is None or (len(self.wheels) == 3 and 0 < self.wheels[0] < self.wheels[1] < 100 and 4 <= self.wheels[2] <= 35),
             "Wheel positions need three numbers in percent of the length: front, rear and diameter, such as 18 78 15.")
        need(1 <= self.colors <= 8, "Colours must be between 1 and 8.")
        need(self.max_len in (2, 3, 4, 6, 8), "The longest part must be 2, 3, 4, 6 or 8 studs.")
        need(0 <= self.clearance <= 0.4, "Clearance must be between 0 and 0.4 mm.")
        need(0.75 <= self.scale <= 4, "Scale must be between 0.75 and 4.")
        need(all(100 <= b <= 1000 for b in self.bed), "Bed size must be between 100 and 1000 mm.")
        need(self.real_size is None or (len(self.real_size) == 3 and all(0 < s < 1e9 for s in self.real_size)
                                        and max(self.real_size) / min(self.real_size) <= 50),
             "Real size needs three positive numbers: length, width and height.")
        need(self.up in ("auto", "x", "y", "z"), "Up axis must be auto, x, y or z.")


def _clear(out: Path):
    """Files from an earlier run would be printed by mistake."""
    out.mkdir(parents=True, exist_ok=True)
    for pattern in ("parts/*.stl", "plates/plate_*.3mf", "plates_multicolour/plate_*.3mf"):
        for f in out.glob(pattern):
            f.unlink()
    if (out / "plates_multicolour").is_dir():
        (out / "plates_multicolour").rmdir()


def _detailed(parts, out, slug, title, opt, guessed, generated, log):
    from .detailed import export
    from .sculpt import make_model
    fit = Fit(opt.clearance)
    m = make_model(parts, opt.studs, opt.colors, fit, min(opt.max_len, 6), opt.rolling, guessed, opt.wheels, log=log)
    log("Writing print files and instructions")
    _clear(out)
    try:
        r = export(m, out, title.replace("_", " "), fit, opt.bed)
    except ValueError as e:
        raise InputError(str(e)) from e
    if generated is not None:
        generated.export(out / "generated_shape.glb")
    return {"folder": str(out.resolve()), "slug": slug, "parts": len(m.pieces),
            "types": len({p.size if p.kind == "brick" else p.kind if p.kind in ("rod", "rim", "tyre") else i for i, p in enumerate(m.pieces)}),
            "plates": r["plates"], "steps": len(m.steps), "loose": m.loose, "fragile": m.fragile, "grams": r["grams"],
            "rolls": m.axles is not None, "notes": m.notes, "model": r["model"]}


def set_proportions(parts, real):
    """Stretch the shape to the true length : width : height. The longer of the
    first two numbers goes along the longer horizontal side."""
    v = np.vstack([p[0] for p in parts])
    ext = np.ptp(v, axis=0)
    length, width = max(real[:2]), min(real[:2])
    want = np.array([length, width, real[2]] if ext[0] >= ext[1] else [width, length, real[2]], float)
    k = want / ext
    return [(p[0] * k / k[0], p[1], p[2]) for p in parts]


def convert(source, out_root, opt: Options = Options(), front=None, top=None, name=None, log=print) -> dict:
    opt.check()
    source = Path(source)
    ext = source.suffix.lower()
    title = name or source.stem
    generated = None
    log("Reading the shape")
    is_picture = ext in images.IMAGE_EXT
    guessed = False
    if is_picture:
        if front or top:
            parts = images.from_views(source, front, top)
        elif opt.flat or not photo.available():
            parts = images.from_single(source, opt.depth)
        else:
            with tempfile.TemporaryDirectory(prefix="brickforge_photo_") as tmp:
                parts = photo.from_photo(source, tmp, opt.mirror, log)
            guessed = True
    elif ext in MESH_EXT:
        parts = load_mesh(source, opt.up, opt.turn)
    else:
        raise InputError(f"{ext or 'This file type'} is not supported. Use {', '.join(sorted(MESH_EXT | images.IMAGE_EXT))}.")

    if opt.real_size:
        parts = set_proportions(parts, opt.real_size)
    if is_picture:
        generated = images.parts_to_mesh(parts)

    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_") or "model"
    out = Path(out_root) / slug
    if opt.style == "detailed":
        return _detailed(parts, out, slug, title, opt, guessed, generated, log)

    log("Cutting it into cells")
    grid = voxelize(parts, opt.studs, 1 if opt.detail == "fine" else 3, opt.colors)
    if guessed:
        grid = flat_base(grid)
    if opt.hollow:
        grid = hollow(grid)
    log("Choosing bricks and checking that they hold together")
    layout = make_layout(grid, opt.max_len, seed=opt.seed)

    log("Writing print files")
    _clear(out)
    fit = Fit(opt.clearance, opt.scale)
    try:
        counts, plates, grams = export_parts(layout, out, fit, opt.bed)
    except ValueError as e:
        raise InputError(str(e)) from e
    export_fit_test(out / "fit_test.3mf", opt.scale)
    if generated is not None:
        generated.export(out / "generated_shape.glb")
    log("Writing instructions")
    model = write_instructions(out / "instructions.html", title.replace("_", " "), layout, counts, plates, grams, fit, opt.bed)
    return {"folder": str(out.resolve()), "slug": slug, "parts": len(layout.parts), "types": len({k for k, _ in counts}),
            "plates": len(plates), "steps": len(layout.steps), "loose": layout.loose, "fragile": layout.fragile,
            "grams": {color_names(layout.palette)[c]: round(g) for c, g in grams.items()},
            "notes": layout.notes, "model": model}
