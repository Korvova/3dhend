"""Калибровка по наклеенным меткам: где камеры, где пластина принтера и насколько сбиты нули моторов."""
import numpy as np
from scipy.optimize import least_squares
from .bezopasno import Guard
from .kinematika import CAM_H, CAM_W, METKI, Arm, KEYS, K_nominal, camera_seat, exp6, inv, pose, turn_pose
from .zrenie import find_markers, marker_points, project

ZK = ("slide", "yaw", "shoulder", "roll")


class Station:
    """Что программа знает о станции после калибровки."""

    def __init__(self):
        self.arms = {s: Arm(s) for s in "LR"}
        self.guard = {s: Guard(a) for s, a in self.arms.items()}
        self.K = {c: K_nominal() for c in "TLR"}
        self.top0 = camera_seat("top_camera")
        self.top = self.top0.copy()
        self.seat0 = {s: a.cam0.copy() for s, a in self.arms.items()}
        self.dock = np.eye(4)
        self.turn_zero = 0.0

    def camera(self, cam, pos):
        """Место камеры в осях станции по показаниям моторов."""
        if cam == "T":
            return self.top
        return self.arms[cam].camera({k: pos[f"{cam}.{k}"] for k in KEYS})

    def frame(self, where, pos):
        if where == "stol":
            return np.eye(4)
        if where == "plastina":
            return self.dock
        return turn_pose(pos["turn"] - self.turn_zero)

    # --- параметры одним вектором
    def pack(self, arms):
        n = 7 + 5 + 11 * len(arms)
        return np.zeros(n), np.r_[[0.02] * 3, [2.0] * 3, 0.006, [2.0, 2.0, 2.0, 0.6, 0.7],
                                  np.tile(np.r_[1.0, 0.6, 0.6, 1.0, [0.025] * 3, [1.5] * 3, 0.006], len(arms))]

    def apply(self, x, arms):
        d = exp6(np.r_[x[:3], 0, 0, 0])
        self.top = pose(d[:3, :3] @ self.top0[:3, :3], self.top0[:3, 3] + x[3:6])
        self.K["T"] = K_nominal()
        self.K["T"][0, 0] *= 1 + x[6]
        self.K["T"][1, 1] *= 1 + x[6]
        self.dock = exp6(np.r_[0, 0, np.radians(x[10]), x[7:10]])
        self.turn_zero = x[11]
        for i, s in enumerate(arms):
            y = x[12 + 11 * i:23 + 11 * i]
            a = self.arms[s]
            for k, v in zip(ZK, y[:4]):
                a.zero[k] = v
            d = exp6(np.r_[y[4:7], 0, 0, 0])
            a.cam0 = pose(d[:3, :3] @ self.seat0[s][:3, :3], self.seat0[s][:3, 3] + y[7:10])
            self.K[s] = K_nominal()
            self.K[s][0, 0] *= 1 + y[10]
            self.K[s][1, 1] *= 1 + y[10]


def residuals(st, shots):
    out = []
    for cam, pos, found in shots:
        Tc = st.camera(cam, pos)
        for i, uv in found.items():
            F = st.frame(METKI[i][0], pos)
            P = marker_points(i) @ F[:3, :3].T + F[:3, 3]
            out.append((project(st.K[cam], Tc, P)[0] - uv).ravel())
    return np.concatenate(out) if out else np.zeros(0)


def view_poses(st, s, count, places, vise=36.0):
    """Подобрать безопасные позы руки, из которых видно побольше меток под разными углами."""
    arm, g = st.arms[s], st.guard[s]
    K = K_nominal()
    cand = []
    M = [(i, marker_points(i)) for i in METKI if METKI[i][0] in places]
    rides = range(-500, -30, 50)
    for ride in rides:
        for yaw in (-5, 10, 25, 40):
            for lean in (62, 70, 78):
                for roll in (-120, -60, 0, 60, 120):
                    q = dict(slide=ride, yaw=yaw, shoulder=lean, roll=roll, pitch=0, a=0, b=0)
                    Tc = arm.camera(q)
                    seen = []
                    for i, P in M:
                        F = st.frame(METKI[i][0], {"turn": 0.0})
                        uv, z = project(K, Tc, P @ F[:3, :3].T + F[:3, 3])
                        if z.min() < 60 or z.max() > 420 or uv.min() < 25 or uv[:, 0].max() > CAM_W - 25 or uv[:, 1].max() > CAM_H - 25:
                            continue
                        e = uv - np.roll(uv, 1, 0)
                        area = abs(0.5 * np.sum(uv[:, 0] * np.roll(uv[:, 1], 1) - uv[:, 1] * np.roll(uv[:, 0], 1)))
                        # запястье закрывает середину снизу
                        if area < 900 or np.linalg.norm(e, axis=1).min() < 14:
                            continue
                        u = arm.cam0[:3, :3].T @ (arm.fwd * 90 + (np.array(arm.j["roll"]["point"]) + arm.fwd * 285 - arm.cam0[:3, 3]))
                        w = K @ u
                        w = w[:2] / w[2]
                        if np.linalg.norm(uv.mean(0) - w) < 230:
                            continue
                        seen.append(i)
                    if seen:
                        cand.append((q, seen))
    cand.sort(key=lambda c: -len(c[1]))
    picked, count_i = [], {}
    pool = cand[:]
    while len(picked) < count and pool:
        def gain(c):
            q, seen = c
            new = sum(1.0 / (1 + count_i.get(i, 0)) for i in seen)
            far = min([1.0] + [np.linalg.norm(np.array([(q[k] - p[k]) / w for k, w in (("slide", 80), ("yaw", 20), ("shoulder", 10), ("roll", 60))])) for p, _ in picked])
            return new * (0.2 + far)
        pool.sort(key=gain)
        q, seen = pool.pop()
        if g.clearance(q, st.dock, vise=vise) < 12:
            continue
        picked.append((q, seen))
        for i in seen:
            count_i[i] = count_i.get(i, 0) + 1
    picked.sort(key=lambda c: c[0]["slide"])
    return [p[0] for p in picked]


def solve(st, shots, arms):
    x0, sig = st.pack(arms)

    def fun(z):
        st.apply(z * sig, arms)
        return np.r_[residuals(st, shots) / 2.0, z]
    r = least_squares(fun, x0 / sig, loss="soft_l1", method="trf", max_nfev=60)
    st.apply(r.x * sig, arms)
    e = residuals(st, shots).reshape(-1, 2)
    return float(np.sqrt((np.median(np.sum(e ** 2, 1))))), len(e) // 4


def localize(st, cam, pos, found, prior=(0.35, 1.2), allow=("stol", "plastina", "platforma")):
    """Уточнить место камеры на руке по меткам, которые видны прямо сейчас (моторы врут на люфт)."""
    T0 = st.camera(cam, pos)
    use = [(i, uv) for i, uv in found.items() if METKI[i][0] in allow]
    if not use:
        return T0, 0
    Ps = [marker_points(i) @ st.frame(METKI[i][0], pos)[:3, :3].T + st.frame(METKI[i][0], pos)[:3, 3] for i, _ in use]
    s = np.r_[[np.radians(prior[0])] * 3, [prior[1]] * 3]

    def mk(z):
        d = exp6(z * s)
        return pose(d[:3, :3] @ T0[:3, :3], T0[:3, 3] + d[:3, 3])

    def fun(z):
        T = mk(z)
        return np.concatenate([(project(st.K[cam], T, P)[0] - uv).ravel() / 1.5 for P, (_, uv) in zip(Ps, use)] + [z])
    r = least_squares(fun, np.zeros(6), loss="soft_l1", max_nfev=30)
    return mk(r.x), len(use)
