"""Чтобы рука ни во что не въехала: коробки препятствий из чертежа и точки руки. Мм."""
import numpy as np
from .kinematika import KEYS, META, SIDE, inv, turn_pose, DATA

_ARR = np.load(DATA / "stanciya.npz")
_BODY = {b["name"]: b for b in META["bodies"]}


def body_mesh(name):
    b = _BODY[name]
    return _ARR[b["key"] + "v"].astype(float), _ARR[b["key"] + "f"].astype(np.int64)


# станция (в её осях)
STOL = [((-89, -535, 0), (89, -10, 74.0)), ((-90, -59, 74), (-58, -21, 107)), ((-10, -560, 74), (10, -540, 520)), ((-10, -560, 500), (10, -120, 520)),
        ((-21, -206, 468), (21, -114, 500)), ((-85, -210, 377), (290, -157, 420)), ((171, -160, 128), (335, -49, 480)), ((250, -240, 0), (312, -170, 400)),
        # кожухи проводов и нижние ветки кабельных цепей
        ((55, -235, 74), (88, -207, 91)), ((-88, -235, 74), (-55, -207, 91)), ((11, -521, 74), (44, -493, 91)), ((66, -537, 74), (87, -240, 88)), ((-87, -537, 74), (-66, -240, 88))]
# принтер (в его осях, сдвиг находит калибровка)
PRINTER = [((-260, 0, 0), (-152, 406, 478)), ((152, 0, 0), (260, 406, 478)), ((-152, 0, 0), (152, 366, 42)), ((-128, 60, 0), (128, 323, 74)),
           ((-152, 366, 0), (152, 406, 478)), ((-152, 0, 407), (152, 366, 478)), ((-181, -330, 33), (-163, 0, 416)), ((-135, 293, 330), (-75, 347, 400))]


def box_dist(P, boxes):
    """Наименьшее расстояние от каждой точки до коробок (0 если внутри)."""
    d = np.full(len(P), 1e9)
    for lo, hi in boxes:
        q = np.maximum(np.maximum(np.array(lo) - P, P - np.array(hi)), 0)
        d = np.minimum(d, np.linalg.norm(q, axis=1))
    return d


def arm_points(arm):
    """Точки руки в чертёжном положении: (звено, точки, радиусы)."""
    side = SIDE[arm.s]
    ax, p0 = arm.fwd, np.array(arm.j["roll"]["point"])
    out = [("roll", np.array([p0 + ax * t for t in range(70, 360, 15)]), 6.5)]
    for n in ("cam_clip", "cam_cap", "hand_camera"):
        V = body_mesh(f"{side}.{n}")[0]
        T = np.linalg.svd(V - V.mean(0), full_matrices=False)[2]
        q = (V - V.mean(0)) @ T.T
        lo, hi = q.min(0), q.max(0)
        c = np.array([[a, b, d] for a in (lo[0], 0, hi[0]) for b in (lo[1], 0, hi[1]) for d in (lo[2], hi[2])])
        out.append(("roll", c @ T + V.mean(0), 1.0))
    out.append(("roll", np.array([p0 + ax * t for t in (354, 362, 370, 378)]), 9.0))
    # верхняя ветка кабельной цепи и её полка едут вместе с кареткой
    x, y0 = (76.5 if arm.s == "R" else -76.5), arm.j["slide"]["value"] + 25
    out.append(("slide", np.array([[x, y0 - t, 131] for t in range(0, 263, 12)]), 12.5))
    piv = arm.pivot
    out.append(("pitch", np.array([piv - arm.fwd * t for t in (0, 5, 11)]), 8.5))
    y = arm.ax_a
    for k, sg in (("a", 1), ("b", -1)):
        V = body_mesh(f"{side}.jaws[{0 if k == 'a' else 1}]")[0]
        far = V[np.linalg.norm(V - piv, axis=1) > 5]
        out.append((k, far[:: max(1, len(far) // 60)], 0.0))
    return out


class Guard:
    def __init__(self, arm):
        self.arm, self.pts = arm, arm_points(arm)

    def points(self, q):
        T = self.arm.chain(q)
        P, r = [], []
        for link, p, rad in self.pts:
            M = T[link]
            P.append(p @ M[:3, :3].T + M[:3, 3])
            r.append(np.full(len(p), rad))
        return np.concatenate(P), np.concatenate(r)

    def clearance(self, q, dock, turn=0.0, vise=36.0, extra=None, held=None, jaws=True, world=None):
        """Зазор руки до станции, принтера, тисков и лишних коробок в осях платформы, мм (меньше нуля: удар)."""
        P, r = self.points(q)
        if not jaws:
            n = sum(len(p) for l, p, _ in self.pts if l not in "ab")
            P, r = P[:n], r[:n]
        if held is not None:
            P, r = np.concatenate([P, held]), np.r_[r, np.zeros(len(held))]
        d = box_dist(P, STOL + list(world or []))
        M = inv(dock)
        d = np.minimum(d, box_dist(P @ M[:3, :3].T + M[:3, 3], PRINTER))
        M = inv(turn_pose(turn))
        L = P @ M[:3, :3].T + M[:3, 3]
        jawbox = [((vise - 0.5, -30.5, 0), (vise + 21, 30.5, 18.5)), ((-vise - 21, -30.5, 0), (-vise + 0.5, 30.5, 18.5))]
        d = np.minimum(d, box_dist(L, jawbox + list(extra or [])))
        return float((d - r).min())
