"""python -m brickforge model.stl            convert a file
python -m brickforge side.png --front f.png --top t.png
python -m brickforge                      open the app"""
import argparse
import sys

from .pipeline import Options, convert
from .voxelize import InputError


def main():
    a = argparse.ArgumentParser(prog="brickforge", description="Turn a 3D model or pictures into printable toy bricks.")
    a.add_argument("source", nargs="?", help="STL, OBJ, GLB, PLY, 3MF, or a picture. Leave out to open the app.")
    a.add_argument("--front", help="front picture (source is then the side picture, front facing left)")
    a.add_argument("--top", help="top picture, front facing left")
    a.add_argument("--real-size", type=float, nargs=3, metavar=("L", "W", "H"),
                   help="true length, width and height in any unit; corrects the proportions")
    a.add_argument("--flat", action="store_true", help="one picture: make a flat figure instead of a full 3D shape")
    a.add_argument("--no-mirror", action="store_true", help="one picture: do not make left and right match")
    a.add_argument("--out", default="output")
    a.add_argument("--name")
    a.add_argument("--studs", type=int, default=24, help="longest side in studs (8 mm each at scale 1)")
    a.add_argument("--style", choices=["bricks", "detailed"], default="bricks",
                   help="detailed = sculpted pieces with rolling wheels")
    a.add_argument("--no-wheels", action="store_true", help="detailed: do not add rolling wheels")
    a.add_argument("--wheels", type=float, nargs=3, metavar=("FRONT", "REAR", "DIAMETER"),
                   help="detailed: wheel positions in percent of the length")
    a.add_argument("--detail", choices=["fine", "chunky"], default="fine")
    a.add_argument("--colors", type=int, default=1)
    a.add_argument("--hollow", action="store_true")
    a.add_argument("--max-len", type=int, default=8)
    a.add_argument("--clearance", type=float, default=0.05)
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--bed", type=float, nargs=2, default=(256, 256), metavar=("X", "Y"))
    a.add_argument("--up", choices=["auto", "x", "y", "z"], default="auto")
    a.add_argument("--turn", type=int, default=0, help="extra rotation about the vertical, degrees")
    a.add_argument("--port", type=int, default=8765)
    n = a.parse_args()
    if not n.source:
        from .app import serve
        return serve(n.out, n.port)
    opt = Options(studs=n.studs, detail=n.detail, colors=n.colors, hollow=n.hollow, max_len=n.max_len, clearance=n.clearance,
                  scale=n.scale, bed=tuple(n.bed), up=n.up, turn=n.turn,
                  flat=n.flat, mirror=not n.no_mirror,
                  real_size=tuple(n.real_size) if n.real_size else None,
                  style=n.style, rolling=not n.no_wheels, wheels=tuple(n.wheels) if n.wheels else None)
    try:
        r = convert(n.source, n.out, opt, n.front, n.top, n.name)
    except InputError as e:
        sys.exit(f"Problem: {e}")
    print(f"\n{r['parts']} parts of {r['types']} types on {r['plates']} plates, {r['steps']} steps. Filament (g): {r['grams']}")
    for x in r["notes"]:
        print(" -", x)
    print("Open:", r["folder"] + "\\instructions.html")


if __name__ == "__main__":
    main()
