"""План по чертежам: за что взять, как зажать, как разложить на пластине. Тут же проверка, что станция вообще может."""
import functools, json, pathlib
import numpy as np, trimesh
from manifold3d import Manifold, Mesh
from .bezopasno import Guard, body_mesh
from .kinematika import DATA, FINGER, KEYS, SIDE, Arm, inv, pose, rot, turn_pose
from .zrenie import Model, _raster

VISE_MIN, VISE_MAX = 16.0, 72.0          # раствор тисков, мм
VISE_TALL = 18.3
MAX_GRAMS = 200.0
BOK = 1.5                                # запас губки вбок, чтобы войти в паз при ошибке зрения, мм
GRIP_MIN, GRIP_MAX = 1.5, 10.0           # толщина под губки, мм: губки параллельны только на 4 мм, на толстом встают клином и выдавливают деталь
PLA = 1.24e-3                            # г/мм3
FULL = 0.6                               # доля пластика внутри, как у слайсера с 3 стенками и 15 %
REACH_X, REACH_Y = 58.0, (112.0, 255.0)  # докуда достают руки на пластине, мм (чертёж)
Z0 = 74.0


def solid(V, F):
    return Manifold(Mesh(np.asarray(V, np.float32), np.asarray(F, np.uint32)))


def move(m, T):
    return m.transform(np.asarray(T, float)[:3, :4])


class Hand:
    """Пальцы и вилка в осях хвата при раскрытии g градусов на губку."""

    def __init__(self, s="R"):
        arm = Arm(s)
        self.arm = arm
        side = SIDE[s]
        self.q = {k: arm.j[k]["value"] for k in KEYS[:5]}
        self.V = {}
        piv, ax, fwd = arm.pivot, arm.ax_a, arm.fwd
        for k, n in (("a", "jaws[0]"), ("b", "jaws[1]"), ("pitch", "wrist_link")):
            V, _ = body_mesh(f"{side}.{n}")
            self.V[k] = V
        self.cache = {}

    def shapes(self, g):
        g = round(float(g), 1)
        if g not in self.cache:
            arm = self.arm
            j = arm.jaws(0.0, g)
            T = arm.chain({**self.q, **j})
            To = inv(T["pitch"] @ arm.tool0(0.0))
            out = []
            for k in ("a", "b"):
                P = self.V[k] @ (To @ T[k])[:3, :3].T + (To @ T[k])[:3, 3]
                z = P[:, 2]
                for lo, hi in ((-9, 9.5), (6, 20), (17, 32)):
                    q = P[(z > lo) & (z < hi)]
                    if len(q) > 3:
                        out.append(Manifold.hull_points(q))
            P = self.V["pitch"] @ (To @ T["pitch"])[:3, :3].T + (To @ T["pitch"])[:3, 3]
            out.append(Manifold.hull_points(P))
            self.cache[g] = out
        return self.cache[g]


def opening(w):
    """Угол губки, при котором между серединами хвата w мм (5 градусов это 4 мм, чертёж губки)."""
    return 5 + np.degrees(np.arcsin(np.clip((w / 2 - 2) / FINGER, -0.2, 0.9)))


class Part:
    def __init__(self, name, V, F, asm, color, order=0):
        t = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
        self.name, self.color, self.order = name, color, order
        self.mesh, self.asm = t, np.asarray(asm, float)
        self.model = Model(t.vertices, t.faces)
        self.man = solid(t.vertices, t.faces)
        self.grams = t.volume * PLA * FULL
        self.com = t.center_mass
        self.plate = None


def _vertical_faces(t):
    """Плоские боковые грани: (нормаль, отступ, номера треугольников)."""
    n, a = t.face_normals, t.area_faces
    side = np.where((np.abs(n[:, 2]) < 0.05) & (a > 1e-6))[0]
    d = np.einsum("ij,ij->i", n, t.triangles_center)
    groups = {}
    for f in side:
        k = (*np.round(n[f], 2), round(d[f], 1))
        groups.setdefault(k, []).append(f)
    out = []
    for fs in groups.values():
        fs = np.array(fs)
        if a[fs].sum() > 12:
            out.append((n[fs[0]] / np.linalg.norm(n[fs[0]]), float(np.median(d[fs])), fs))
    return out


def _mask(t, fs, u, lo, shape, px):
    """Силуэт грани в осях (вдоль грани, высота)."""
    P = t.vertices
    uv = np.stack([(P @ u - lo[0]) / px, (P[:, 2] - lo[1]) / px], 1)
    z = np.full(shape, 1e9, np.float32)
    ids = np.zeros(shape, np.int32)
    _raster(uv, np.full(len(P), 10.0), t.faces[fs].astype(np.int64), np.zeros(len(fs), np.int32), z, ids, 1, 0, 0)
    return ids > 0


def grasps(part, hand, busy_plate=(), busy_asm=(), limit=12, px=0.5, need=3):
    """За какие две стороны можно взять сверху. busy_*: чем занято место рядом на пластине и в сборке (в осях детали)."""
    t = part.mesh
    faces = _vertical_faces(t)
    cand, seen_pairs = [], 0
    floor = Manifold.cube([400, 400, 50]).translate([-200, -200, -50.0])
    for i, (n1, d1, f1) in enumerate(faces):
        for n2, d2, f2 in faces[i + 1:]:
            w = d1 + d2
            if n1 @ n2 > -0.9986 or not GRIP_MIN <= w <= GRIP_MAX:
                continue
            seen_pairs += 1
            u = np.array([-n1[1], n1[0], 0])
            u /= np.linalg.norm(u)
            pu = t.vertices[np.unique(t.faces[np.r_[f1, f2]])] @ u
            lo = np.array([pu.min() - 6, -1.0])
            shape = (int((t.bounds[1, 2] + 34 - lo[1]) / px), int((pu.max() + 6 - lo[0]) / px))
            m = _mask(t, f1, u, lo, shape, px) & _mask(t, f2, u, lo, shape, px)
            if m.sum() * px * px < 12:
                continue
            c0 = n1 * (d1 - d2) / 2
            I = np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            half, tall = int(4.2 / px), int(14 / px)
            ztops = np.where(m.any(1))[0]
            for tip in range(max(ztops.min() - 2, int((0.8 - lo[1]) / px)), ztops.max() - int(need / px), 2):
                r0, r1 = tip, min(tip + tall, shape[0])
                cnt = np.array([I[r1, min(c + half, shape[1])] - I[r0, min(c + half, shape[1])] - I[r1, max(c - half, 0)] + I[r0, max(c - half, 0)] for c in range(shape[1])])
                if cnt.max() * px * px < 14:
                    continue
                best = np.where(cnt >= cnt.max() - 2)[0]
                c = best[np.argmin(np.abs(best * px + lo[0] - part.com @ u))]
                area = cnt[c] * px * px
                rows = m[r0:r1, max(c - half, 0):c + half].any(1).sum() * px
                if rows < need:
                    continue
                z = tip * px + lo[1] + 6.0
                p = c0 + u * (c * px + lo[0]) + np.array([0, 0, z])
                arm_len = np.hypot(*(p - part.com)[:2])
                skew = abs(w - 4) * 0.6
                score = min(area, 90) / 10 + min(rows, 10) * 0.5 - arm_len * 0.10 * part.grams / 20 - skew - max(0, part.com[2] - z) * 0.05
                cand.append((score, w, n1, p, area))
    cand.sort(key=lambda c: -c[0])
    out, tried = [], 0
    pts = trimesh.sample.sample_surface(t, 4000, seed=0)[0]
    for score, w, n, p, area in cand:
        rel = pts - p
        if ((np.abs(rel @ n) < 1.5 + w / 4) & (np.abs(rel @ np.array([-n[1], n[0], 0])) < 4.5) & (rel[:, 2] > 10 + max(0, w - 4) * 0.8)).any():
            continue          # деталь торчит выше, чем есть места между губками
        if len(out) >= limit or tried > 250:
            break
        if any(np.linalg.norm(p - o["T"][:3, 3]) < 4 and abs(abs(n @ o["T"][:3, 0]) - 1) < 0.01 for o in out):
            continue
        tried += 1
        x = n
        T = pose(np.stack([x, np.cross([0, 0, 1], x), [0, 0, 1]], 1), p)
        g = opening(w)
        good = True
        for extra, raises, busy in ((2.5, (-0.7, 0, 6, 14), busy_plate), (2.0, (-0.7, 0, 6, 14), busy_asm)):
            wide = opening(w + 2 * extra)
            for up in raises:
                for s in hand.shapes(wide):
                    s = [move(s, T @ pose(None, [0, dy, up])) for dy in (0, -BOK, BOK)]
                    if any((q ^ part.man).volume() > 0.3 or any((q ^ b).volume() > 0.3 for b in busy) for q in s) or (busy is busy_plate and (s[0] ^ floor).volume() > 0.05):
                        good = False
                        break
                if not good:
                    break
            if not good:
                break
        if good:
            out.append(dict(T=T, w=float(w), g=float(g), wide=float(opening(w + 5)), wide_asm=float(opening(w + 4)), score=float(score), area=float(area)))
    return out, seen_pairs


def clamp_ways(part):
    """Как зажать нижнюю деталь в тисках: угол оси тисков в осях сборки и ширина."""
    t = part.mesh
    out = []
    for i, (n1, d1, f1) in enumerate(_vertical_faces(t)):
        for n2, d2, f2 in _vertical_faces(t)[i + 1:]:
            if n1 @ n2 > -0.9986:
                continue
            w = d1 + d2
            ext = t.vertices @ n1
            if abs(ext.max() - d1) > 0.1 or abs(ext.min() + d2) > 0.1 or not VISE_MIN + 1 <= w <= VISE_MAX - 6:
                continue
            u = np.array([-n1[1], n1[0], 0])
            low = [t.triangles_center[f][:, 2].min() for f in (f1, f2)]
            area = min(t.area_faces[f1].sum(), t.area_faces[f2].sum())
            if max(t.triangles[f1][..., 2].min(), t.triangles[f2][..., 2].min()) > 10 or area < 40:
                continue
            # тиски сводят деталь к середине: на сколько грани не посередине
            out.append(dict(angle=float(np.degrees(np.arctan2(n1[1], n1[0]))), w=float(w), shift=float((d1 - d2) / 2), area=float(area)))
    out.sort(key=lambda c: -c["area"])
    return out


def tool_at(psi, p):
    R = rot([0, 0, 1], psi)
    return pose(R, p)


_TABLE = DATA / "dosyag.json"
PSI = (0, -8, 8, -15, 15, -30, 25)


def make_table(arm_name="R"):
    """Один раз посчитать, на каких высотах рука держит щипцы отвесно, и запас по суставам. python -m upravlenie.plan"""
    arm, out = Arm(arm_name), {}
    for psi in PSI:
        for z in range(80, 226, 5):
            best = None
            for q in arm.solutions(tool_at(psi, [0, -110, z]), 10):
                j = arm.jaws(q[5], 10)
                mar = min(80 - abs(q[4]), 80 - abs(j["a"]), 80 - abs(j["b"]), 135 - abs(q[3]), 100 - q[2], q[1] + 10)
                if best is None or mar > best[0]:
                    best = (float(mar), q.tolist())
            if best:
                out[f"{psi}/{z}"] = best
    _TABLE.write_text(json.dumps(out), encoding="utf-8")


def reach_score(psi, heights):
    """Самый маленький запас по суставам на этих высотах хвата, градусы. None: не достать."""
    t = _table()
    m = []
    for z in heights:
        k = [t.get(f"{psi}/{int(5 * f(z / 5))}") for f in (np.floor, np.ceil)]
        if None in k:
            return None
        m.append(min(v[0] for v in k))
    return min(m)


@functools.lru_cache(1)
def _table():
    return json.loads(_TABLE.read_text(encoding="utf-8"))


class CannotError(Exception):
    """Станция такую сборку не может, текст объясняет почему."""


def order_parts(parts):
    """Порядок сборки: заданный или снизу вверх."""
    return sorted(parts, key=lambda p: (p.order, p.asm[2, 3] + p.mesh.bounds[0, 2]))


def make_plan(parts, arm_name="R"):
    """Полный план сборки. Бросает CannotError с понятной причиной."""
    parts = order_parts(parts)
    hand = Hand(arm_name)
    arm = hand.arm
    notes, problems = [], []
    for p in parts:
        e = p.mesh.extents
        if not p.mesh.is_watertight:
            problems.append(f"«{p.name}»: сетка с дырами, непонятно, где внутри, а где снаружи")
        if max(e[0], e[1]) > 110 or e[2] > 130:
            problems.append(f"«{p.name}»: {e[0]:.0f}×{e[1]:.0f}×{e[2]:.0f} мм, великовата (нужно не больше 110×110×130)")
        if p.grams > MAX_GRAMS:
            problems.append(f"«{p.name}»: примерно {p.grams:.0f} г, щипцы держат до {MAX_GRAMS:.0f} г")
    if len(parts) < 2:
        problems.append("в сборке одна деталь, собирать нечего")
    if len(parts) > 8:
        problems.append(f"в сборке {len(parts)} деталей, симулятор берёт до 8")
    if problems:
        raise CannotError(problems)
    asm_man = [move(p.man, p.asm) for p in parts]
    for i, p in enumerate(parts):
        for j in range(i):
            v = (asm_man[i] ^ asm_man[j]).volume()
            if v > 1.0:
                problems.append(f"«{p.name}» и «{parts[j].name}» в сборке пересекаются ({v:.0f} мм³): сдвинуть или добавить зазор 0,2–0,3 мм")
    if problems:
        raise CannotError(problems)
    # вставка только сверху
    for i, p in enumerate(parts[1:], 1):
        for up in (1, 3, 6, 10, 16, 24, 34, 46, 60, 80):
            hit = [parts[j].name for j in range(i) if (move(asm_man[i], pose(None, [0, 0, up])) ^ asm_man[j]).volume() > 1.0]
            if hit:
                problems.append(f"«{p.name}» нельзя вставить прямо сверху: мешает «{hit[0]}»")
                break
    base = parts[0]
    ways = clamp_ways(base)
    if not ways:
        problems.append(f"«{base.name}» не зажать в тисках: нужны две параллельные боковые стенки на расстоянии от {VISE_MIN + 1:.0f} до {VISE_MAX - 6:.0f} мм")
    if problems:
        raise CannotError(problems)

    # раствор тисков и чем они мешают щипцам
    steps, best_plan = [], None
    grips = []
    for i, p in enumerate(parts):
        M = inv(p.asm)
        busy = [move(m, M) for m in asm_man[:i]]
        gs, pairs = grasps(p, hand, busy_asm=busy)
        if not gs:
            why = "нет места с двумя параллельными стенками на расстоянии 2–10 мм (на более толстом губки встают клином и выдавливают деталь)" if not pairs else "есть стенки нужной толщины, но губкам шириной 8,4 мм к ним не подойти сверху: нужно ещё по 1,5 мм с боков"
            problems.append(f"«{p.name}» не взять щипцами: {why}")
        grips.append(gs)
    if problems:
        raise CannotError(problems)
    tops = [float((p.mesh.vertices @ p.asm[:3, :3].T + p.asm[:3, 3])[:, 2].max()) for p in parts]
    bottoms = [float((p.mesh.vertices @ p.asm[:3, :3].T + p.asm[:3, 3])[:, 2].min()) for p in parts]

    def heights(i, g):
        """Высоты хвата над столом комнаты: на пластине, при подъёме, над сборкой и на месте."""
        up = max([VISE_TALL] + tops[:i]) - bottoms[i] + 6 if i else 26.0
        z_part = g["T"][2, 3]
        place = Z0 + parts[i].asm[2, 3] + z_part
        carry = max(place + up, Z0 + z_part + max(24.0, 0))
        return Z0 + z_part, place, carry, up

    vbest = None
    for way in ways[:3]:
        jaw = []
        for sg in (1, -1):
            a = np.radians(way["angle"])
            box = Manifold.cube([21.5, 61, VISE_TALL + .3]).translate([way["w"] / 2 - 0.5, -30.5, 0]).rotate([0, 0, way["angle"] + (0 if sg > 0 else 180)])
            jaw.append(box.translate([*(np.array([np.cos(a), np.sin(a)]) * way["shift"]), 0]))
        openj = []
        for sg in (1, -1):
            box = Manifold.cube([21.5, 61, VISE_TALL + .3]).translate([35.5, -30.5, 0]).rotate([0, 0, way["angle"] + (0 if sg > 0 else 180)])
            a = np.radians(way["angle"])
            openj.append(box.translate([*(np.array([np.cos(a), np.sin(a)]) * way["shift"]), 0]))
        if any((m ^ j).volume() > 1 for m in asm_man[1:] for j in jaw):
            continue
        rows, total = [], 0
        for i, p in enumerate(parts):
            block = [move(j, inv(p.asm)) for j in (jaw if i else openj)]
            good = None
            for g in grips[i]:
                bad = False
                for s in hand.shapes(g["wide_asm"]):
                    for up in (0, 6, 14):
                        q = move(move(s, pose(None, [0, 0, up])), g["T"])
                        if any((q ^ b).volume() > 0.3 for b in block):
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    continue
                z_plate, place, carry, up = heights(i, g)
                for flip in (0, 180):
                    for psi in PSI:
                        r = reach_score(psi, (min(z_plate, place), place, carry))
                        if r is None or r < 2:
                            continue
                        val = g["score"] + min(r, 14) * 0.5
                        if good is None or val > good["val"]:
                            good = dict(val=val, g=g, psi=psi, flip=flip, margin=r, z_plate=z_plate, place=place, carry=carry, up=up)
                    break
                if good and good["margin"] > 9 and good["g"] is not g:
                    break
            if good is None:
                rows = None
                hi = min(heights(i, g)[2] for g in grips[i])
                problems.append(f"«{p.name}»: рука не дотягивается. Щипцы отвесно поднимаются только до 215 мм над столом, а для вставки нужно {hi:.0f} мм" if hi > 205 else f"«{p.name}»: щипцам мешают тиски")
                break
            rows.append(good)
            total += good["val"]
        if rows and (vbest is None or total > vbest[0]):
            vbest = (total, way, rows)
    if vbest is None:
        raise CannotError(problems or ["не нашёл, как зажать нижнюю деталь, чтобы губки тисков не мешали остальным"])
    _, way, rows = vbest

    # углы: деталь на пластине и сборка на платформе повёрнуты так, чтобы щипцам было удобно
    plan_parts = []
    for i, (p, r) in enumerate(zip(parts, rows)):
        T = r["g"]["T"]
        own = np.degrees(np.arctan2(T[1, 0], T[0, 0]))                     # куда смотрит раскрытие в осях детали
        asm_yaw = np.degrees(np.arctan2(p.asm[1, 0], p.asm[0, 0]))
        plate_yaw = r["psi"] - own
        asm_world = r["psi"] - own - asm_yaw                               # поворот всей сборки, при котором хват удобен
        plan_parts.append(dict(index=i, name=p.name, grip=T.tolist(), w=r["g"]["w"], g=r["g"]["g"], wide=r["g"]["wide"], wide_asm=r["g"]["wide_asm"], psi=r["psi"],
                               plate_yaw=float((plate_yaw + 180) % 360 - 180), asm_yaw=float((asm_world + 180) % 360 - 180), up=r["up"], margin=r["margin"], grams=p.grams))
    layout(parts, plan_parts, hand)
    return parts, dict(arm=arm_name, vise=way, steps=plan_parts, notes=notes)


def arm_at(guard, Tg, wide):
    """Точки руки в позе хвата Tg на пластине, тем же решением, каким её возьмёт сборщик."""
    arm, near = guard.arm, np.array([Tg[1, 3] - 335, 18, 66, -48, 60, 36])
    q = arm.solve(Tg, near)
    if q is None or not arm.ok(q, min(wide, 14), 0.5) or np.abs(q[3:] - near[3:]).max() >= 70:
        S = arm.solutions(Tg, min(wide, 14))
        if not S:
            return None
        q = min(S, key=lambda x: np.abs(x[3:] - near[3:]).max() + abs(x[1] - near[1]))
    return guard.points({**dict(zip(KEYS[:5], q[:5])), **arm.jaws(q[5], wide)})


def layout(parts, steps, hand, gap=14.0, jaw_gap=6.0):
    """Разложить по пластине там, куда достают руки. Высокие дальше от дверцы, чтобы трубка руки прошла над низкими.

    Раскрытым губкам нужно место: они не должны задеть соседей, которых берут позже (jaw_gap: запас на случайный сдвиг).
    """
    guard = Guard(hand.arm)
    boxes = []
    put = {}                             # номер -> (низ, верх коробки детали, коробки щипцов при хвате)
    top = [float(p.mesh.extents[2]) for p in parts]

    def jaws(i, R, c):
        T = pose(R, [*c, 0]) @ np.array(steps[i]["grip"])
        return [np.array(m.bounding_box()) for m in (move(q, T) for q in hand.shapes(steps[i]["wide"]))]

    def meshayut(i, a, b, J):
        for j, (a2, b2, J2) in put.items():
            first, lo2, hi2, h = (J, a2, b2, top[j]) if i < j else (J2, a, b, top[i])
            for q in first:
                if q[2] < h + 3 and (q[:2] < hi2 + jaw_gap).all() and (q[3:5] > lo2 - jaw_gap).all():
                    return True
        return False
    arms = {}

    def svobodno(i, c, a, b, R):
        """Рука целиком, а не только губки, не заденет соседа, когда берёт деталь."""
        Ji = None
        for j, (a2, b2, _) in put.items():
            if i < j:
                if Ji is None:
                    Ji = arm_at(guard, pose(R, [*c, Z0]) @ np.array(steps[i]["grip"]), steps[i]["wide"])
                got, lo2, hi2, h = Ji, a2, b2, top[j]
            else:
                got, lo2, hi2, h = arms[j], a, b, top[i]
            if got is None:
                return False
            P, r = got
            d = np.maximum(np.maximum(np.array([*lo2, Z0]) - P, P - np.array([*hi2, Z0 + h])), 0)
            if (np.linalg.norm(d, axis=1) - r).min() < jaw_gap:
                return False
        return True

    for i in sorted(range(len(parts)), key=lambda i: -parts[i].mesh.extents[2]):
        s = steps[i]
        R = rot([0, 0, 1], s["plate_yaw"])
        V = (parts[i].mesh.vertices @ R.T)[:, :2]
        lo, hi = V.min(0), V.max(0)
        g = (R @ np.array(s["grip"])[:3, 3])[:2]
        J0 = jaws(i, R, np.zeros(2))
        good = []
        for y in np.arange(REACH_Y[1], REACH_Y[0] - 1, -4.0):
            for x in np.arange(-REACH_X, REACH_X + 1, 4.0):
                c = np.array([x, y]) - g
                a, b = c + lo, c + hi
                if a[0] < -92 or b[0] > 92 or a[1] < 75 or b[1] > 300:
                    continue
                if any((a < q1 + gap).all() and (b > q0 - gap).all() for q0, q1 in boxes):
                    continue
                d = np.array([x, y, 0, x, y, 0]) - [*g, 0, *g, 0]
                if meshayut(i, a, b, [q + d for q in J0]):
                    continue
                cost = abs(x) * 0.05 + abs(y - 190) * 0.1 - sum(0.02 * np.linalg.norm((a + b - q0 - q1) / 2) for q0, q1 in boxes)
                # руки смотрят вдоль стола: детали друг за другом заслоняют друг друга
                cost += sum(0.6 * max(0, min(b[0], q1[0]) - max(a[0], q0[0]) + 6) for q0, q1 in boxes)
                good.append((cost, c, a, b))
        best = None
        for cand in sorted(good, key=lambda v: v[0]):
            if svobodno(i, *cand[1:], R):
                best = cand
                break
        if best is None:
            raise CannotError(["детали не помещаются на той части пластины, куда достают руки (примерно 120×145 мм)"])
        boxes.append((best[2], best[3]))
        d = np.array([*best[1], 0, *best[1], 0])
        put[i] = (best[2], best[3], [q + d for q in J0])
        s["plate"] = pose(R, [*best[1], Z0]).tolist()
        arms[i] = arm_at(guard, np.array(s["plate"]) @ np.array(s["grip"]), s["wide"])


COLORS = ["#ff6a13"] * 8


def load_folder(folder, colors=None):
    """Пример с диска: sborka.json и STL рядом."""
    folder = pathlib.Path(folder)
    d = json.loads((folder / "sborka.json").read_text(encoding="utf-8"))
    out = []
    for i, p in enumerate(d["parts"]):
        t = trimesh.load(folder / p["file"], process=True)
        out.append(Part(pathlib.Path(p["file"]).stem, t.vertices, t.faces, pose(None, p["assembled_mm"]), (colors or COLORS)[i], p.get("order", i)))
    return d.get("name", folder.name), out


if __name__ == "__main__":
    make_table()
