"""Роняем маятник на ножи с высоты 1 мм, толкаем и смотрим, качается ли и не слетает ли (MuJoCo)."""
import json, pathlib, numpy as np, trimesh, mujoco
from manifold3d import Manifold, Mesh
H = pathlib.Path(__file__).parent
rec = json.loads((H / "sborka.json").read_text(encoding="utf-8"))["parts"]
def load(i):
    t = trimesh.load(H / rec[i]["file"]); return Manifold(Mesh(np.array(t.vertices, np.float32), np.array(t.faces, np.uint32)))
def cut(m, lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float); return m ^ Manifold.cube(hi - lo).translate(lo)
B = 100
stand = [cut(load(1), a, b) for a, b in (([11, -B, 44.1], [B, B, B]), ([-B, -B, 44.1], [-11, B, B]), ([11, -B, 8], [B, B, 44]), ([-B, -B, 8], [-11, B, 44]), ([-B, -B, 0], [B, B, 8]))]
pend = [cut(load(2), a, b) for a, b in (([-10, -B, 0], [10, B, 16]), ([-4, -B, 16], [4, B, 64]), ([-2, -B, 50], [2, B, B]),
        ([11, 0, 0], [B, B, B]), ([11, -B, 0], [B, 0, B]), ([-B, 0, 0], [-11, B, B]), ([-B, -B, 0], [-11, 0, B]), ([4, -B, 30], [11, B, 50]), ([-11, -B, 30], [-4, B, 50]))]
assets, geoms = {}, {"s": "", "p": ""}; ms = ""
for k, L in (("s", stand), ("p", pend)):
    for i, m in enumerate(L):
        g = m.to_mesh(); t = trimesh.Trimesh(g.vert_properties[:, :3] / 1000, g.tri_verts).convex_hull
        assets[f"{k}{i}.stl"] = t.export(file_type="stl")
        ms += f'<mesh name="{k}{i}" file="{k}{i}.stl"/>'
        geoms[k] += f'<geom type="mesh" mesh="{k}{i}" density="1000" friction="0.3 0.002 0.0001"/>'
z = (rec[2]["assembled_mm"][2] - rec[1]["assembled_mm"][2] + 1) / 1000
xml = f'''<mujoco><compiler angle="degree"/><option timestep="0.0002" integrator="implicitfast" cone="elliptic"/><asset>{ms}</asset>
<worldbody><body name="s">{geoms["s"]}</body><body name="p" pos="0 0 {z}"><freejoint/>{geoms["p"]}</body></worldbody></mujoco>'''
m = mujoco.MjModel.from_xml_string(xml, assets); d = mujoco.MjData(m)
def tilt():
    r = d.body("p").xmat.reshape(3, 3); return np.degrees(np.arctan2(r[2, 1], r[2, 2]))
while d.time < 0.5: mujoco.mj_step(m, d)
print("после посадки: сдвиг мм", np.round((d.body("p").xpos - [0, 0, z - .001]) * 1000, 2), "наклон", round(float(tilt()), 2))
w = 2.0; d.qvel[3] = w; d.qvel[1] = w * 0.045   # поворот вокруг ножа
a = []; t0 = d.time
while d.time < t0 + 4: mujoco.mj_step(m, d); a.append(tilt())
a = np.array(a); up = np.where((a[:-1] < 0) & (a[1:] >= 0))[0] * m.opt.timestep
print("размах", np.round([a.min(), a.max()], 1), "период с", np.round(np.diff(up)[:6], 3), "качаний", len(up), "размах в конце", round(float(np.abs(a[-2500:]).max()), 1), "сдвиг мм", np.round((d.body("p").xpos - [0, 0, z - .001]) * 1000, 2))
