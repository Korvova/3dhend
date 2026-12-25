"""Сборный маятник из трёх деталей. Все печатаются без поддержек, собираются сверху вниз."""
import json, math, pathlib
import numpy as np, trimesh
from manifold3d import Manifold, CrossSection

HERE = pathlib.Path(__file__).parent

def box(x, y, z0, z1):
    return Manifold.cube([2 * x, 2 * y, z1 - z0]).translate([-x, -y, z0])

def prism(points, y):
    """Контур в плоскости XZ, вытянутый вдоль Y на +-y."""
    return CrossSection([points]).extrude(2 * y).rotate([90, 0, 0]).translate([0, y, 0])

def taper(x0, y0, x1, y1, z0, z1):
    pts = [[sx * x, sy * y, z] for x, y, z in ((x0, y0, z0), (x1, y1, z1)) for sx in (-1, 1) for sy in (-1, 1)]
    return Manifold.hull_points(np.array(pts, float))

# 1. Основание с гнездом
base = box(23, 20, 0, 14) - box(19.3, 6.3, 6, 15) - taper(19.3, 6.3, 21.3, 8.3, 12.5, 14.51)

# 2. Стойка: две ножки, сверху ножи, на которых качается маятник
KNIFE = 56.0
FLAT = 0.2   # половина ширины ножа сверху, одна линия сопла
SEAT = FLAT / (1 - math.tan(math.radians(30)))   # настолько выше садится маятник
def post(sign):
    p = Manifold.cube([7, 10, KNIFE - 8.0]).translate([12, -5, 8])
    t = math.tan(math.radians(30))
    for s in (-1, 1):
        cut = np.array([[x, s * y, z] for x in (11, 20) for y, z in ((FLAT, KNIFE + .01), (FLAT + 12 * t, KNIFE - 12), (20, KNIFE - 12), (20, KNIFE + .01))])
        p -= Manifold.hull_points(cut)
    return p if sign > 0 else p.mirror([1, 0, 0])
stand = taper(18, 5, 19, 6, 0, 1) + box(19, 6, 1, 8) + post(1) + post(-1)

# 3. Маятник: груз, стержень, голова с канавками под ножи, ручка для щипцов
APEX = 45.0
half = [(4, 14), (4, 30.25), (19, 45.25), (19, 50)]
head = prism([(x, z) for x, z in half] + [(-x, z) for x, z in reversed(half)], 8)
bob = taper(8.5, 9.5, 10, 11, 0, 1.5) + box(10, 11, 1.5, 16)
pend = bob + head + box(2, 8, 49.9, 64)
for s in (-1, 1):
    x0, x1 = (11, 20) if s > 0 else (-20, -11)
    pend -= Manifold.hull_points(np.array([[x, y, z] for x in (x0, x1) for y, z in ((0, APEX), (-20, APEX - 20), (20, APEX - 20))], float))

parts = [("1-osnovanie", base, 0.0), ("2-stojka", stand, 6.0), ("3-mayatnik", pend, 6.0 + KNIFE - APEX + SEAT)]
rec, meshes = [], []
for name, m, z in parts:
    g = m.to_mesh()
    t = trimesh.Trimesh(g.vert_properties[:, :3], g.tri_verts)
    n, c = t.face_normals, t.triangles_center
    down = (n[:, 2] < -math.cos(math.radians(44))) & (c[:, 2] > 0.05)
    print(f"{name}: замкнута={t.is_watertight} тел={len(m.decompose())} габарит={np.round(t.extents,1)} объём={t.volume/1000:.1f} см3 нависания={t.area_faces[down].sum():.1f} мм2 центр масс={np.round(t.center_mass,1)}")
    t.export(HERE / f"{name}.stl")
    rec.append({"file": f"{name}.stl", "assembled_mm": [0, 0, z], "order": len(rec) + 1})
    meshes.append(m.translate([0, 0, z]))
for i in range(3):
    for j in range(i):
        print("пересечение", i + 1, j + 1, round((meshes[i] ^ meshes[j]).volume(), 4), "мм3")
(HERE / "sborka.json").write_text(json.dumps({"name": "Маятник", "units": "mm", "material": "PLA", "parts": rec}, ensure_ascii=False, indent=1), encoding="utf-8")
