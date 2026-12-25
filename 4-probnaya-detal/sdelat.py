"""Две пробы на отрыв от стола: дно 40x40 и 20x20 мм, сверху ушко под крючок безмена."""
import pathlib, math
import numpy as np, trimesh
from manifold3d import Manifold
HERE = pathlib.Path(__file__).parent
def sample(a):
    b = Manifold.cube([a, a, 5], False).translate([-a / 2, -a / 2, 0])
    ear = Manifold.cube([18, 7, 21]).translate([-9, -3.5, 4.9])
    hole = Manifold.cylinder(9, 5, 5, 64, True).rotate([90, 0, 0])
    drop = Manifold.cube([5, 9, 5], True).rotate([0, 45, 0]).translate([0, 0, 0])
    tip = Manifold.hull_points(np.array([[x, y, z] for y in (-4.5, 4.5) for x, z in ((-5 * math.sin(math.pi/4), 5 * math.cos(math.pi/4)), (5 * math.sin(math.pi/4), 5 * math.cos(math.pi/4)), (0, 5 * math.sqrt(2)))]))
    return b + ear - (hole + drop + tip).translate([0, 0, 15])
for a in (40, 20):
    g = sample(a).to_mesh(); t = trimesh.Trimesh(g.vert_properties[:, :3], g.tri_verts)
    down = (t.face_normals[:, 2] < -math.cos(math.radians(44))) & (t.triangles_center[:, 2] > .05)
    print(a, "замкнута", t.is_watertight, np.round(t.extents, 1), "нависания", round(t.area_faces[down].sum(), 1), "мм2")
    t.export(HERE / f"proba-{a}x{a}.stl")
