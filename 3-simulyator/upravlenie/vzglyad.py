"""Куда поставить камеру на руке, чтобы увидеть нужное место, и что при этом закроет вид."""
import numpy as np
from .bezopasno import body_mesh, inv, turn_pose
from .kinematika import CAM_H, CAM_W, KEYS, META, SIDE, pose
from .zrenie import project

_CACHE = {}


def _part(name):
    if name not in _CACHE:
        _CACHE[name] = body_mesh(name)
    return _CACHE[name]


LINKS = {"roll": ("tube", "cam_clip", "cam_cap", "wrist_base"), "pitch": ("wrist_link", "jaw_pin"), "a": ("jaws[0]",), "b": ("jaws[1]",)}


def arm_meshes(st, s, pos, own=False):
    """Сетки руки в осях станции при этих показаниях моторов (чтобы знать, что она заслоняет)."""
    T = st.arms[s].chain({k: pos[f"{s}.{k}"] for k in KEYS})
    out = []
    for link, names in LINKS.items():
        for n in names + (("hand_camera",) if link == "roll" and not own else ()):
            V, F = _part(f"{SIDE[s]}.{n}")
            out.append((V @ T[link][:3, :3].T + T[link][:3, 3], F))
    return out


def vise_meshes(st, pos):
    """Губки тисков при этом повороте платформы и растворе."""
    t0 = META["joints"]["turntable.turn"]["value"]
    v0 = META["joints"]["turntable.clamp"]["value"]
    T = turn_pose(pos["turn"] - st.turn_zero) @ inv(turn_pose(t0))
    out = []
    for i, cad in ((0, "turntable.clamp"), (1, "turntable.clamp_far")):
        ax = np.array(META["joints"][cad]["axis"])
        for n in ("jaws", "pads"):
            V, F = _part(f"turntable.{n}[{i}]")
            V = V + ax * (pos["vise"] - v0)
            out.append((V @ T[:3, :3].T + T[:3, 3], F))
    return out


def find_view(st, s, targets, pos, near=(100, 240), extra=None, other_pts=None, want=None, markers=None, held=None, min_gap=10.0, count=1, avoid=None, spread=False, world=None):
    """Перебрать позы руки s и выбрать те, из которых все точки targets видны ближе и свободнее всего.

    other_pts: точки другой руки (чтобы не столкнуться); want: направление, с которого хочется смотреть (от цели к камере).
    """
    arm, guard = st.arms[s], st.guard[s]
    K = st.K[s]
    c = targets.mean(0)
    sx = -1 if s == "L" else 1
    out = []
    for lean in (56, 60, 64, 68, 72, 76, 80, 85, 90):
        for yaw in range(-9, 61, 6):
            q = dict(slide=0.0, yaw=float(yaw), shoulder=float(lean), roll=0.0, pitch=0.0, a=5.0, b=5.0)
            C0 = arm.camera(q)
            f = C0[:3, 2]
            for dist in (120, 150, 185, 225, 270, 315):
                # подобрать каретку, чтобы цель была на расстоянии dist вдоль взгляда
                ride = c[1] - (C0[:3, 3][1] + f[1] * dist)
                if not -503 < ride < -32:
                    continue
                for roll in (-125, -90, -60, -30, 0, 30, 60, 90, 125):
                    q2 = dict(q, slide=float(ride), roll=float(roll))
                    Tc = arm.camera(q2)
                    uv, z = project(K, Tc, targets)
                    if z.min() < near[0] * 0.7 or uv[:, 0].min() < 30 or uv[:, 1].min() < 30 or uv[:, 0].max() > CAM_W - 30 or uv[:, 1].max() > CAM_H - 30:
                        continue
                    d = np.linalg.norm(Tc[:3, 3] - c)
                    if not near[0] <= d <= near[1]:
                        continue
                    # запястье стоит посреди кадра на расстоянии 60..125 мм: держать цель подальше от него
                    R = arm.chain(q2)["roll"]
                    w, _ = project(K, Tc, (R[:3, :3] @ (arm.pivot - arm.fwd * 10) + R[:3, 3])[None])
                    off = np.linalg.norm(uv - w[0], axis=1).min()
                    score = -d / 40 + min(off, 330) / 60 - np.linalg.norm(uv.mean(0) - [CAM_W / 2, CAM_H / 2]) / 400
                    if want is not None:
                        score += 3.0 * float((Tc[:3, 3] - c) / d @ want)
                    if avoid is not None:
                        score += min(2.5, min(np.linalg.norm(Tc[:3, 3] - a) for a in avoid) / 25)
                    out.append((score, q2))
    out.sort(key=lambda o: -o[0])
    good = []
    for score, q in out[:1500 if spread else 400]:
        if spread and any(abs(q["yaw"] - g["yaw"]) < 7 and abs(q["shoulder"] - g["shoulder"]) < 5 and abs(q["roll"] - g["roll"]) < 40 and abs(q["slide"] - g["slide"]) < 30 for g in good):
            continue
        for bend in ((0, 0), (70, 0), (-70, 0)):
            q3 = dict(q, pitch=float(bend[0]))
            gap = guard.clearance(q3, st.dock, turn=pos["turn"], vise=pos["vise"], extra=extra, world=world)
            if gap < min_gap:
                continue
            P, r = guard.points(q3)
            if other_pts is not None:
                D = np.linalg.norm(P[:, None] - other_pts[None], axis=2) - r[:, None]
                if D.min() < min_gap + 6:
                    continue
            if held is not None and (np.linalg.norm(P[:, None] - held[None], axis=2) - r[:, None]).min() < min_gap + 2:
                continue
            if targets is not None and (np.linalg.norm(P[:, None] - targets[None], axis=2) - r[:, None]).min() < min_gap + 4:
                continue
            good.append(q3)
            break
        if len(good) >= count:
            break
    return good
