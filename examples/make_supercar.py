"""Builds a generic wedge-shaped supercar as a coloured GLB and a plain STL,
so the converter can be tried without downloading anything."""
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold

HERE = Path(__file__).parent


def outline(pts):
    """Cross-section from a point loop in either direction."""
    a = np.asarray(pts, float)
    x, y = a.T
    area = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return CrossSection([a if area > 0 else a[::-1]])


def side_extrude(pts, half_width):
    """Extrude an (x, z) outline across the car's width."""
    m = Manifold.extrude(outline(pts), 2 * half_width)
    return m.rotate((90, 0, 0)).translate((0, half_width, 0))


def build():
    # Units: cm. Length 478, width 203, height 114.
    body = side_extrude([(0, 22), (6, 40), (60, 58), (140, 74), (215, 80), (350, 86), (440, 88),
                         (478, 80), (476, 40), (460, 20), (60, 14), (12, 14)], 100)
    # Narrow the nose in plan view.
    plan = Manifold.extrude(outline([(0, -72), (50, -92), (130, -98), (330, -101.5), (440, -100),
                                           (478, -88), (478, 88), (440, 100), (330, 101.5), (130, 98),
                                           (50, 92), (0, 72)]), 200)
    body = body ^ plan
    cabin = Manifold.hull_points([(x, s * w, z) for x, w, z in
                                  [(130, 78, 72), (215, 60, 113), (290, 58, 114), (440, 62, 87), (400, 80, 80)]
                                  for s in (-1, 1)])
    wing = Manifold.cube((38, 190, 9)).translate((440, -95, 106))
    for s in (-1, 1):
        wing += Manifold.cube((20, 9, 30)).translate((448, s * 55 - 4.5, 80))
    wheels = Manifold()
    arches = Manifold()
    for cx, r in ((88, 33), (372, 35)):
        for s in (-1, 1):
            cyl = Manifold.cylinder(30, r, r, 64).rotate((90, 0, 0))
            y = 100 if s > 0 else -70
            wheels += cyl.translate((cx, y, r))
            arches += Manifold.cylinder(34, r + 5, r + 5, 64).rotate((90, 0, 0)).translate(
                (cx, 104 if s > 0 else -70, r))
    body = body - arches
    glass = cabin - body
    # Keep the roof and engine cover in body colour, the rest is glass.
    roof = glass ^ Manifold.cube((150, 100, 60)).translate((222, -50, 100))
    glass = glass - roof
    return [("body", body + roof, (245, 178, 20)), ("wing", wing - body, (30, 30, 32)),
            ("glass", glass, (30, 30, 32)), ("wheels", wheels - body, (30, 30, 32))]


def main():
    scene = trimesh.Scene()
    whole = Manifold()
    for name, m, rgb in build():
        whole += m
        mesh = m.to_mesh()
        t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts))
        t.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, 255]))
        t.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))  # GLB is y-up
        scene.add_geometry(t, node_name=name)
    scene.export(HERE / "supercar.glb")
    mesh = whole.to_mesh()
    trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)).export(HERE / "supercar.stl")


if __name__ == "__main__":
    main()
