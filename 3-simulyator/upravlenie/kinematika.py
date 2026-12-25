"""Геометрия станции из чертежа: где окажется каждая часть руки при данных углах, и обратная задача. Мм, градусы.

Только чертёж: к симулятору этот файл доступа не имеет.
"""
import json, pathlib
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "dannye"
META = json.loads((DATA / "stanciya.json").read_text(encoding="utf-8"))
METKI = {int(k): v for k, v in json.loads((DATA / "metki.json").read_text(encoding="utf-8")).items()}
KEYS = ("slide", "yaw", "shoulder", "roll", "pitch", "a", "b")
SIDE = {"L": "left", "R": "right"}
CAD = {"a": "jaw_a", "b": "jaw_b"}
FINGER = 24.0           # от оси губок до середины хвата
LENS = 16.0             # мм от платы камеры до оптического центра, объектив М12
CAM_W, CAM_H = 1280, 960
CAMERA = dict(obzor=74.0)  # паспорт камеры: угол обзора по диагонали, градусы. Приходит вместе с заданием
PIVOT_XY = np.array([0.0, -110.0])   # ось платформы


def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rot(axis, deg):
    a = np.radians(deg)
    K = hat(np.asarray(axis, float))
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def pose(R=None, p=(0, 0, 0)):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv(T):
    R = T[:3, :3].T
    return pose(R, -R @ T[:3, 3])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s = np.linalg.norm(w)
    if s < 1e-9:
        return np.zeros(3) if c > 0 else np.array([np.pi, 0, 0])
    return w / s * np.arctan2(s, c)


def exp6(x):
    """(поворот радианы, сдвиг мм) -> 4x4, поворот на месте."""
    a = np.linalg.norm(x[:3])
    return pose(rot(np.asarray(x[:3]) / a, np.degrees(a)) if a > 1e-12 else np.eye(3), x[3:])


def camera_seat(name):
    m = np.array(next(b for b in META["bodies"] if b["name"] == name)["matrix"])
    R = m[:3, :3].copy()
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    return pose(R, m[:3, 3] + R[:, 2] * LENS)


def K_nominal():
    f = np.hypot(CAM_W, CAM_H) / 2 / np.tan(np.radians(CAMERA["obzor"] / 2))
    return np.array([[f, 0, CAM_W / 2], [0, f, CAM_H / 2], [0, 0, 1.0]])


class Arm:
    """Рука по чертежу. zero это поправки нулей, найденные калибровкой."""

    def __init__(self, s):
        self.s = s
        side = SIDE[s]
        self.j = {k: META["joints"][f"{side}.{CAD.get(k, k)}"] for k in KEYS}
        self.lim = {k: self.j[k]["limits"] for k in KEYS}
        self.zero = dict.fromkeys(KEYS, 0.0)
        self.cam0 = camera_seat(f"{side}.hand_camera")
        self.pivot = np.array(self.j["a"]["point"])
        self.ax_a = np.array(self.j["a"]["axis"])        # ось губки a, у b она обратная
        ax = np.array(self.j["roll"]["axis"])
        self.fwd = ax * np.sign(ax @ (self.pivot - np.array(self.j["roll"]["point"])))   # трубка вперёд, при pitch=0 туда же звено
        # средний угол губок m = (b - a) / 2: при нём пальцы смотрят по mean_dir
        self.sgn = 1.0 if (rot(-self.ax_a, self.j["b"]["value"] - 5) @ self.fwd)[2] < -0.99 else -1.0

    def screw(self, k, q):
        j = self.j[k]
        x = q - self.zero[k] - j["value"]
        ax, pt = np.array(j["axis"], float), np.array(j["point"], float)
        if j["slides"]:
            return pose(None, ax * x)
        R = rot(ax, x)
        return pose(R, pt - R @ pt)

    def chain(self, q):
        """Положения звеньев. q: словарь или список в порядке slide yaw shoulder roll pitch a b."""
        q = q if isinstance(q, dict) else dict(zip(KEYS, q))
        T, out = np.eye(4), {}
        for k in ("slide", "yaw", "shoulder", "roll", "pitch"):
            T = T @ self.screw(k, q[k])
            out[k] = T
        for k in ("a", "b"):
            if k in q:
                out[k] = T @ self.screw(k, q[k])
        return out

    def tool0(self, m):
        """Хват в чертёжном положении: x в сторону раскрытия к губке b, y вдоль оси губок, z от пальцев вверх."""
        d = rot(-self.ax_a * self.sgn, m) @ self.fwd
        y = self.ax_a
        z = -d
        x = np.cross(y, z)
        return pose(np.stack([x, y, z], 1), self.pivot + d * FINGER)

    def tool(self, q6):
        """q6 = slide yaw shoulder roll pitch m -> положение хвата."""
        q = dict(zip(KEYS[:5], q6[:5]))
        return self.chain(q)["pitch"] @ self.tool0(q6[5])

    def camera(self, q):
        return self.chain(q)["roll"] @ self.cam0

    def jaws(self, m, g):
        """Средний угол и половина раскрытия -> углы губок."""
        s = self.sgn
        return {"a": g - s * m, "b": g + s * m}

    def mean(self, a, b):
        return (b - a) / 2 * self.sgn, (a + b) / 2

    def jac(self, q6):
        q = dict(zip(KEYS[:5], q6[:5]))
        T, cols = np.eye(4), []
        tip = self.tool(q6)[:3, 3]
        for k in KEYS[:5]:
            j = self.j[k]
            ax = T[:3, :3] @ np.array(j["axis"], float)
            if j["slides"]:
                cols.append(np.r_[ax, 0, 0, 0])
            else:
                pt = T[:3, :3] @ np.array(j["point"], float) + T[:3, 3]
                cols.append(np.r_[np.cross(ax, tip - pt), ax] * np.pi / 180)
            T = T @ self.screw(k, q[k])
        ax = T[:3, :3] @ (-self.ax_a * self.sgn)
        pt = T[:3, :3] @ self.pivot + T[:3, 3]
        cols.append(np.r_[np.cross(ax, tip - pt), ax] * np.pi / 180)
        return np.array(cols).T

    def solve(self, target, start, iters=60, tol=0.02):
        """Обратная задача от начального приближения. Возвращает q6 или None."""
        q = np.array(start, float)
        W = np.r_[1, 1, 1, [100.0] * 3]
        lam = 1e-2
        best = None
        for _ in range(iters):
            T = self.tool(q)
            e = np.r_[target[:3, 3] - T[:3, 3], rotvec(target[:3, :3] @ T[:3, :3].T)]
            err = np.linalg.norm(e * W)
            if best is None or err < best[0]:
                best = (err, q.copy())
                lam = max(lam * 0.5, 1e-6)
            else:
                lam = min(lam * 4, 10)
                q = best[1].copy()
                T = self.tool(q)
                e = np.r_[target[:3, 3] - T[:3, 3], rotvec(target[:3, :3] @ T[:3, :3].T)]
            if best[0] < tol:
                break
            J = self.jac(q) * W[:, None]
            dq = np.linalg.solve(J.T @ J + lam * np.diag(np.diag(J.T @ J) + 1e-6), J.T @ (e * W))
            q = q + np.clip(dq, -25, 25)
        return best[1] if best[0] < max(tol, 0.05) else None

    def ok(self, q6, open_deg=8.0, margin=2.0):
        """Все суставы внутри пределов, с раскрытыми на open_deg губками."""
        for k, v in zip(KEYS[:5], q6[:5]):
            lo, hi = self.lim[k]
            if not lo + margin <= v <= hi - margin:
                return False
        return all(self.lim[k][0] + margin <= v <= self.lim[k][1] - margin for k, v in self.jaws(q6[5], open_deg).items())

    def solutions(self, target, open_deg=8.0):
        """Все разные решения в пределах суставов."""
        out = []
        x, y, z = target[:3, 3]
        s = -1 if self.s == "L" else 1
        down = np.clip((290 - z - 30) / 392, -0.3, 0.9)
        lean = np.degrees(np.arccos(down))
        inward = np.clip(np.degrees(np.arcsin(np.clip((115 - s * x) / (392 * np.sin(np.radians(lean))), -1, 1))), -10, 70)
        ride = y - 392 * np.sin(np.radians(lean)) * np.cos(np.radians(inward))
        for r in (-120, -60, 0, 60, 120):
            for p in (-50, 0, 50):
                for m in (0, 45):
                    q = self.solve(target, [ride, inward, lean, r, p, m])
                    if q is None:
                        continue
                    q[3:6] = (q[3:6] + 180) % 360 - 180
                    if self.ok(q, open_deg) and not any(np.abs(q - o).max() < 1 for o in out):
                        out.append(q)
        return out


def turn_pose(deg):
    """Платформа, повёрнутая на deg: из осей платформы (ноль в её центре на высоте 74) в оси станции."""
    return pose(rot([0, 0, 1], deg), [*PIVOT_XY, 74.0])
