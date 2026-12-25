"""Сборщик: сам смотрит, находит детали, берёт, ставит, проверяет, при промахе повторяет.

Знает только: чертежи деталей и станции, примерную раскладку из слайсера, снимки камер и показания моторов.
"""
import time
import numpy as np
from .bezopasno import Guard
from .kalibrovka import Station, localize, solve, view_poses
from .kinematika import KEYS, inv, pose, rot, rotvec, turn_pose, exp6
from .vzglyad import arm_meshes, find_view, vise_meshes
from .zrenie import Blind, View, color_mask, edge_points, find_markers, fit, prior_axis, search_plane

HOLD_A, HOLD_B = 0.75, 0.27        # пределы усилия губок: a опора, b жмёт с силой 3.7 Н
G_ZERO = 0.2                       # раскрытие, при котором губки должны сойтись, градусы (чертёж)
UP = dict(slide=-500.0, yaw=0.0, shoulder=92.0, roll=0.0, pitch=0.0, a=5.0, b=5.0)


class Fail(Exception):
    """Не получилось, текст говорит что именно."""


class Sborshchik:
    def __init__(self, robot, parts, plan, tune=None):
        self.r, self.parts, self.plan = robot, parts, plan
        self.steps = plan["steps"]
        self.st = Station()
        self.A = plan["arm"]
        self.O = "L" if self.A == "R" else "R"
        self.pos = robot.read()["pos"]
        self.load = {}
        self.bias = np.eye(4)            # поправка: где рука на самом деле, если верить камерам
        self.plate = [np.array(s["plate"]) for s in self.steps]     # где деталь лежит (сначала как в слайсере)
        self.found = [False] * len(parts)
        self.guess = {}                    # где деталь показалась, пока ещё не поверили
        self.done = []                   # (номер, место в станции) поставленные детали
        self.skin = {}
        self.near = None                 # деталь, к которой щипцы сейчас подходят вплотную
        self.held = None                 # (номер, место детали в осях хвата)
        self.log = []
        self.stat = dict(grasp_tries=0, place_tries=0, looks=0)

    # ---------- простые действия
    def say(self, text, **k):
        self.log.append(text)
        self.r.say(text, **k)

    def upd(self, r):
        self.pos, self.load = r["pos"], r["load"]
        return r

    def go(self, s, q, sec=0.8, exact=True, stop=None, jaws=True):
        """Вести руку s; потом дожать остаток, который видят датчики (мотор слегка не доходит под весом)."""
        q = {k: float(v) for k, v in q.items() if jaws or k not in "ab"}
        r = self.upd(self.r.move({f"{s}.{k}": v for k, v in q.items()}, sec, stop))
        if r.get("stopped") or not exact:
            return r
        cmd = dict(q)
        for _ in range(2):
            e = {k: q[k] - self.pos[f"{s}.{k}"] for k in q if k not in "ab"}
            if max([abs(v) for v in e.values()] or [0]) < 0.12:
                break
            for k, v in e.items():
                cmd[k] += float(np.clip(v, -3, 3))
            r = self.upd(self.r.move({f"{s}.{k}": cmd[k] for k in e}, 0.35))
        return r

    def q(self, s):
        return {k: self.pos[f"{s}.{k}"] for k in KEYS}

    def q6(self):
        q = self.q(self.A)
        return np.array([q[k] for k in KEYS[:5]] + [self.mid(q)])

    def mid(self, q):
        """Куда смотрят щипцы. С деталью верим только губке a: она держит место, а b прижимает и уходит на разную глубину."""
        if self.held is None:
            return self.arm.mean(q["a"], q["b"])[0]
        return self.arm.sgn * (self.g_hold - q["a"])

    @property
    def arm(self):
        return self.st.arms[self.A]

    def tool(self):
        """Где хват, с поправкой по камерам."""
        return self.bias @ self.arm.tool(self.q6())

    def look(self, cam):
        self.stat["looks"] += 1
        return self.r.look(cam)

    # ---------- безопасные перемещения
    def held_points(self, tool):
        if self.held is None:
            return None
        i, H = self.held
        if i not in self.skin:             # не только углы, но и точки на гранях: у больших плоских стенок углов мало
            m = self.parts[i].mesh
            t = np.array([[a, b, 1 - a - b] for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1, 5) if a + b <= 1])
            P = np.einsum("ka,nad->nkd", t, m.triangles).reshape(-1, 3)
            self.skin[i] = np.unique(np.round(P / 4) * 4, axis=0) if len(P) > 1500 else P
        V = self.skin[i]
        T = tool @ H
        return V @ T[:3, :3].T + T[:3, 3]

    def placed_boxes(self):
        """Поставленные детали коробками в осях платформы."""
        out = []
        M = inv(turn_pose(self.pos["turn"] - self.st.turn_zero))
        for i, T in self.done:
            V = self.parts[i].mesh.vertices
            W = M @ T
            L = V @ W[:3, :3].T + W[:3, 3]
            out.append((L.min(0), L.max(0)))
        return out

    def plate_boxes(self):
        """Детали, которые ещё лежат на пластине: коробки в осях станции, с запасом, пока место известно только по слайсеру."""
        out = []
        for j, p in enumerate(self.parts):
            if j in [d[0] for d in self.done] or j == self.near or (self.held and self.held[0] == j):
                continue
            V = p.mesh.vertices @ self.plate[j][:3, :3].T + self.plate[j][:3, 3]
            m = 1.0 if self.found[j] else 4.0
            out.append((V.min(0) - m, V.max(0) + [m, m, 1.0]))
        return out

    def gap(self, s, q, extra=True):
        tool = None
        held = None
        if s == self.A and self.held is not None:
            tool = self.bias @ self.arm.tool(np.array([q[k] for k in KEYS[:5]] + [self.mid(q)]))
            held = self.held_points(tool)
        g = self.st.guard[s].clearance(q, self.st.dock, turn=self.pos["turn"] - self.st.turn_zero, vise=self.pos["vise"], extra=self.placed_boxes() if extra else None, held=held, world=self.plate_boxes())
        o = self.O if s == self.A else self.A
        P, r = self.st.guard[s].points(q)
        if held is not None:
            P, r = np.concatenate([P, held]), np.r_[r, np.zeros(len(held))]
        P2, r2 = self.st.guard[o].points(self.q(o))
        if s == self.O and self.held is not None:         # вторая рука держит деталь: её тоже не задеть
            H = self.held_points(self.tool())
            P2, r2 = np.concatenate([P2, H]), np.r_[r2, np.zeros(len(H))]
        g2 = (np.linalg.norm(P[:, None] - P2[None], axis=2) - r[:, None] - r2[None]).min()
        return min(g, g2)

    def path_gap(self, s, q0, q1, n=14):
        """Зазор на всём отрезке. Где тесно, шаг мельче: на вылете 400 мм один градус это уже 7 мм."""
        at = lambda x: self.gap(s, {k: q0[k] + (q1[k] - q0[k]) * x for k in KEYS})
        xs = np.linspace(0, 1, n)
        g = [at(x) for x in xs]
        low = min(g)
        for a, b, ga, gb in zip(xs, xs[1:], g, g[1:]):
            if min(ga, gb) < 45:
                low = min(low, *(at(a + (b - a) * t) for t in (0.2, 0.4, 0.6, 0.8)))
            if low < 0:
                break
        return low

    def ways(self, s, q):
        """Возможные пути в q: напрямую, через подъём, через отъезд назад. Лучший по зазору."""
        q0 = self.q(s)
        q = {**q0, **q}
        back = dict(slide=-500.0, shoulder=92.0)
        out = []
        for via in ([], [dict(q0, shoulder=92.0), dict(q, shoulder=92.0)], [{**q0, **back}, {**q, **back}, dict(q, slide=-500.0)],
                    [{**q0, **back}, {**q, **back}, dict(q, shoulder=92.0)], [dict(q0, yaw=55.0), dict(q, yaw=55.0)], [dict(q0, shoulder=92.0, yaw=55.0), dict(q, yaw=55.0)]):
            pts = [q0, *via, q]
            g = min(self.path_gap(s, a, b, 4 + int(max(abs(a[k] - b[k]) / (12 if k == "slide" else 6) for k in KEYS))) for a, b in zip(pts, pts[1:]))
            out.append((g, via))
            if g >= 8:
                break
        ends = min(self.gap(s, q0), self.gap(s, q))
        for g, via in out:                   # первый путь, который не хуже своих концов
            if g >= min(6.0, ends - 0.5):
                return g, via
        return max(out, key=lambda x: x[0])

    def travel(self, s, q, sec=0.8, exact=True):
        """Пустой рукой куда угодно, выбирая путь, где ни за что не задеть."""
        q = {**self.q(s), **q}
        _, via = self.ways(s, q)
        for v in via:
            self.go(s, v, 0.6, exact=False)
        return self.go(s, q, sec, exact)

    def solve_tool(self, T, near=None, open_deg=8.0):
        """Углы руки, чтобы хват встал в T (с учётом поправки камер)."""
        want = inv(self.bias) @ T
        near = self.q6() if near is None else near
        q = self.arm.solve(want, near)
        if q is not None and self.arm.ok(q, open_deg, 0.5) and np.abs(q[3:] - near[3:]).max() < 70:
            return q
        S = self.arm.solutions(want, open_deg)
        if not S:
            return None
        return min(S, key=lambda x: np.abs(x[3:] - near[3:]).max() + abs(x[1] - near[1]))

    def full(self, q6, g):
        return {**dict(zip(KEYS[:5], q6[:5])), **self.arm.jaws(q6[5], g)}

    def go_tool(self, T, g, sec=0.8, stop=None, exact=True, hold=False):
        q = self.solve_tool(T, open_deg=min(g, 14))
        if q is None:
            raise Fail("рука не дотягивается до нужного места")
        return self.go(self.A, self.hold_cmd(q) if hold else self.full(q, g), sec, exact, stop)

    def hold_cmd(self, q6):
        """Углы губок, когда деталь зажата: a опора, b давит дальше детали."""
        i, _ = self.held
        g = self.g_hold
        j = self.arm.jaws(q6[5], g)
        return {**dict(zip(KEYS[:5], q6[:5])), "a": j["a"] + self.a_push, "b": j["b"] - 14.0}

    def carry(self, T0, T1, n, g, hold):
        """Прямой путь хвата из T0 в T1, пальцы всё время в заданном направлении."""
        D = rotvec(T1[:3, :3] @ T0[:3, :3].T)
        near = self.q6()
        for x in np.linspace(0, 1, n + 1)[1:]:
            T = pose(rot(D / (np.linalg.norm(D) + 1e-12), np.degrees(np.linalg.norm(D)) * x) @ T0[:3, :3], T0[:3, 3] * (1 - x) + T1[:3, 3] * x)
            q = self.solve_tool(T, near, 6.0)
            if q is None:
                raise Fail("рука не дотягивается по дороге")
            near = q
            c = self.hold_cmd(q) if hold else self.full(q, g)
            self.go(self.A, c, 0.35 if n > 1 else 0.8, exact=(x == 1))

    # ---------- калибровка
    def calibrate(self):
        self.say("Калибруюсь по меткам: ищу, где камеры, пластина и нули моторов")
        self.upd(self.r.move({"turn": 0, "vise": 36}, 1.0))
        for s in "LR":
            self.go(s, UP, 0.8, exact=False)
        # сжать пустые губки: запомнить, что показывают моторы, когда детали нет
        j = self.arm.jaws(0.0, G_ZERO)
        self.r.set_limit(f"{self.A}.a", HOLD_A)
        self.r.set_limit(f"{self.A}.b", HOLD_B)
        self.upd(self.r.move({f"{self.A}.a": j["a"], f"{self.A}.b": j["b"] - 14}, 0.8))
        self.upd(self.r.wait(0.3))
        self.g_empty = self.arm.mean(self.pos[f"{self.A}.a"], self.pos[f"{self.A}.b"])[1]
        for k in "ab":
            self.r.set_limit(f"{self.A}.{k}", 0.75)
        self.go(self.A, UP, 0.6, exact=False)
        shots = [("T", self.pos, find_markers(self.look("T")))]
        arms = [self.A, self.O]
        for s, n in ((self.A, 12), (self.O, 8)):
            for q in view_poses(self.st, s, n, ("stol", "platforma", "plastina")):
                self.travel(s, q, 0.6, exact=False)
                self.upd(self.r.wait(0.15))
                shots.append((s, self.pos, find_markers(self.look(s))))
            self.go(s, dict(shoulder=92.0), 0.6, exact=False)
            self.go(s, UP, 0.6, exact=False)
        rms, n = solve(self.st, shots, arms)
        self.say(f"Калибровка: меток {n}, средний промах {rms:.1f} пикселя")
        if n < 12 or rms > 12:
            raise Fail("не вижу меток, калибровка не удалась")
        for i, s in enumerate(self.steps):
            self.plate[i] = self.st.dock @ np.array(s["plate"])

    # ---------- зрение
    def view(self, cam, img=None, extra_occ=()):
        """Снимок с уточнённым по меткам местом камеры."""
        img = self.look(cam) if img is None else img
        found = find_markers(img)
        if cam == "T":
            Tc = self.st.top
        else:
            Tc, n = localize(self.st, cam, self.pos, found)
            if cam == self.A and n:
                fk = self.st.camera(cam, self.pos)
                self.bias = Tc @ inv(fk)
        occ = arm_meshes(self.st, "L", self.pos, cam == "L") + arm_meshes(self.st, "R", self.pos, cam == "R") + vise_meshes(self.st, self.pos) + list(extra_occ)
        if cam == self.A and self.bias is not None:
            pass
        return View(img, self.st.K[cam], Tc, occ)

    def mesh_at(self, i, T):
        m = self.parts[i].model
        return (m.V @ T[:3, :3].T + T[:3, 3], m.F)

    def locate_on_plate(self, i, t=0):
        """Найти деталь i на пластине камерой рабочей руки. t: какой раз смотрим, каждый раз с новых мест."""
        p = self.parts[i]
        T0 = self.guess.get(i, self.plate[i])
        others = [self.mesh_at(j, self.plate[j]) for j in range(len(self.parts)) if j != i and j not in [d[0] for d in self.done]]
        V = p.mesh.vertices
        box = np.array([[x, y, z] for x in p.mesh.bounds[:, 0] for y in p.mesh.bounds[:, 1] for z in p.mesh.bounds[:, 2]]) * [1.15, 1.15, 1.0]
        targets = box @ T0[:3, :3].T + T0[:3, 3]
        P2 = self.st.guard[self.O].points(self.q(self.O))[0]
        boxes = None
        near = max(115.0, p.model.size * 1.35)
        qs = find_view(self.st, self.A, targets, self.pos, near=(near, near + 150), other_pts=P2, count=14, min_gap=9, spread=True, world=self.plate_boxes())
        if not qs:
            raise Fail(f"не нашёл, откуда рассмотреть «{p.name}» на пластине")
        qs = self.best_views(self.A, i, T0, qs, others, 2 * t + 2)
        qs = qs[2 * t:] or qs[-2:]
        views, masks = [], []
        for q in qs:
            self.travel(self.A, q)
            self.upd(self.r.wait(0.15))
            v = self.view(self.A, extra_occ=others)
            views.append(v)
            masks.append(color_mask(v.img, p.color))
        T1, score = search_plane(p.model, T0, views, masks)
        flat = np.zeros((6, 3))
        flat[2, 0] = flat[3, 1] = flat[4, 2] = 1
        T, info = fit(p.model, T1, views, prior=(0.5, 0.5, 6, 3, 3, 0.3), dof=flat)
        off = T[:3, 3] - T0[:3, 3]
        a = np.degrees(rotvec(T[:3, :3] @ T0[:3, :3].T))[2]
        ok = score > 0.45 and info["found"] > 0.45 and info["rms"] < 2.5
        if not ok and i in self.guess and score > 0.35 and info["found"] > 0.35 and info["rms"] < 2.5:
            # видно плоховато, но с других мест вышло то же самое: значит, правда там
            D = inv(self.guess[i]) @ T
            ok = np.hypot(*D[:2, 3]) < 1.5 and np.degrees(np.linalg.norm(rotvec(D[:3, :3]))) < 2
        self.say(f"«{p.name}»: сдвиг от слайсера {np.hypot(*off[:2]):.1f} мм, поворот {a:+.1f}°, видно {info['found'] * 100:.0f} % краёв", est=dict(part=i, T=T.tolist(), where="plate"))
        if not ok:
            if score > 0.35 and info["found"] > 0.35:
                self.guess[i] = T
            return None
        self.plate[i] = T
        self.found[i] = True
        return T

    def best_views(self, s, i, T0, qs, others, n):
        """Из возможных поз камеры выбрать те, где деталь меньше всего заслонена (рисуем заранее по чертежам)."""
        m, out = self.parts[i].model, []
        for q in qs:
            pos = {**self.pos, **{f"{s}.{k}": v for k, v in q.items()}}
            occ = arm_meshes(self.st, s, pos, True) + vise_meshes(self.st, pos) + list(others)
            Tc = self.st.arms[s].camera(q)
            v = Blind(self.st.K[s], Tc, occ)
            seen = len(edge_points(v, m, T0)[0])
            whole = max(1, len(edge_points(Blind(self.st.K[s], Tc, []), m, T0)[0]))
            d = np.linalg.norm(Tc[:3, 3] - T0[:3, 3])
            out.append((seen / whole + 0.25 * min(seen / 400, 1) - d / 1500, q, Tc))
        out.sort(key=lambda o: -o[0])
        pick = [out[0]]
        while len(pick) < min(n, len(out)):
            rest = [o for o in out if not any(o is x for x in pick)]
            pick.append(max(rest, key=lambda o: o[0] + 0.004 * min(60, min(np.linalg.norm(o[2][:3, 3] - x[2][:3, 3]) for x in pick))))
        return [o[1] for o in pick]

    # ---------- взять
    def grasp(self, i):
        s, p = self.steps[i], self.parts[i]
        G = np.array(s["grip"])
        for t in range(4):
            self.near = None
            self.stat["grasp_tries"] += 1
            T = self.locate_on_plate(i, min(t, 2)) if not (t and self.found[i] == "again") else self.plate[i]
            if T is None:
                self.say(f"«{p.name}» не разглядел, смотрю ещё раз")
                if t >= 2:
                    raise Fail(f"не могу найти «{p.name}» на пластине")
                continue
            Tg = T @ G
            Tg[:3, :3] = _upright(Tg[:3, :3])
            if self.pick(i, Tg, T, s["wide"]):
                return
            self.say(f"«{p.name}»: не взял: губки раскрыты на {self.last_g:.1f}° (жду {s['g']:.1f}°), нажим {abs(self.load.get(self.A + '.b', 0)) / HOLD_B * 100:.0f} %. Повторяю")
            self.release(20)
            self.lift(40)
        raise Fail(f"«{p.name}» не удалось взять за 4 попытки")

    def lift(self, mm):
        T = self.arm.tool(self.q6())
        want = self.bias @ T
        want = pose(None, [0, 0, mm]) @ want
        q = self.solve_tool(want, open_deg=5.0)
        if q is None:
            self.go(self.A, dict(shoulder=min(98.0, self.pos[f"{self.A}.shoulder"] + mm / 5)), 0.6, exact=False)
        else:
            self.go(self.A, self.full(q, 12.0), 0.6, exact=False)

    def release(self, g):
        for k in "ab":
            self.r.set_limit(f"{self.A}.{k}", 0.75)
        q = self.q6()
        self.held = None
        self.upd(self.r.move({f"{self.A}.{k}": v for k, v in self.arm.jaws(q[5], g).items()}, 0.8))

    def pick(self, i, Tg, Tpart, wide):
        """Опуститься на деталь, сжать, проверить по губкам, приподнять."""
        s = self.steps[i]
        self.near = i
        for k in "ab":
            self.r.set_limit(f"{self.A}.{k}", 0.75)
        above = pose(None, [0, 0, 30]) @ Tg
        q = self.solve_tool(above, near=np.array([Tg[1, 3] - 335, 18, 66, -48, 60, 36]), open_deg=wide)
        if q is None:
            raise Fail("не достаю до детали на пластине")
        self.travel(self.A, self.full(q, wide))
        self.go_tool(above, wide)
        self.go_tool(pose(None, [0, 0, 8]) @ Tg, wide, 0.6)
        self.go_tool(Tg, wide, 0.6)
        # сжать: a встаёт по чертежу, b давит
        q6 = self.solve_tool(Tg, open_deg=wide)
        self.g_hold, self.a_push = s["g"], 0.0
        self.held = (i, inv(Tg) @ Tpart)
        self.r.set_limit(f"{self.A}.a", HOLD_A)
        self.r.set_limit(f"{self.A}.b", HOLD_B)
        j = self.arm.jaws(q6[5], s["g"])
        self.upd(self.r.move({f"{self.A}.a": j["a"], f"{self.A}.b": j["b"] - 14}, 1.0))
        r = self.upd(self.r.wait(0.25))
        # держать губку a на месте: мотор под нагрузкой проседает
        self.a_push = float(np.clip(j["a"] - self.pos[f"{self.A}.a"], -4, 4))
        self.upd(self.r.move({f"{self.A}.a": j["a"] + self.a_push}, 0.4))
        if not self.gripped():
            self.held = None
            return False
        T0 = self.tool()
        self.carry(T0, pose(None, [0, 0, 4]) @ T0, 1, s["g"], True)
        T0 = self.tool()
        self.carry(T0, pose(None, [0, 0, 22]) @ T0, 1, s["g"], True)
        if not self.gripped():
            self.held = None
            return False
        self.say(f"«{self.parts[i].name}» в щипцах")
        return True

    def gripped(self):
        """Есть ли деталь в губках: мотор b упёрся, а раскрытие как у детали, а не ноль."""
        _, g = self.arm.mean(self.pos[f"{self.A}.a"], self.pos[f"{self.A}.b"])
        want = self.g_hold
        # пустые губки под той же силой сошлись при калибровке до self.g_empty: с деталью должно остаться заметно больше
        ok = abs(self.load[f"{self.A}.b"]) > 0.6 * HOLD_B and self.g_empty + 0.25 * (want - G_ZERO) < g < want + 4.0
        self.last_g = g
        return ok

    # ---------- смотреть на сборку
    def observe(self, targets, held=None, want=None, part=None, others=(), skip=()):
        """Второй рукой встать так, чтобы видеть место сборки сбоку. skip: откуда уже смотрели и было плохо видно."""
        return any(self._observe(targets, held, want, part, others, skip, near) for near in ((120, 260), (200, 340)))

    def _observe(self, targets, held, want, part, others, skip, near):
        P2, r2 = self.st.guard[self.A].points(self.q(self.A))
        qs = find_view(self.st, self.O, targets, self.pos, near=near, extra=self.placed_boxes(), other_pts=P2, held=held, want=want, count=14, min_gap=9, spread=True)
        qs = [q for q in qs if all(np.linalg.norm(self.st.arms[self.O].camera(q)[:3, 3] - c) > 40 for c in skip)]
        if not qs:
            return False
        if part:
            occ = arm_meshes(self.st, self.A, self.pos) + [self.mesh_at(j, T) for j, T in others]
            qs = self.best_views(self.O, part[0], part[1], qs, occ, min(6, len(qs)))
        # из лучших видов первый, к которому можно подъехать с запасом: люфт и прогиб съедают несколько миллиметров
        room = []
        for q in qs[:6]:
            room.append((self.ways(self.O, q)[0], q))
            if room[-1][0] >= 6:
                break
        g, q = max(room, key=lambda x: min(6.0, x[0]))
        if g < 4:
            return False
        self.travel(self.O, q)
        self.upd(self.r.wait(0.15))
        return True

    def part_pose(self, i, T0, cams, prior, others=(), dof=None, wide=False):
        occ = [self.mesh_at(j, T) for j, T in others]
        views = [self.view(c, extra_occ=occ) for c in cams]
        m = self.parts[i].model
        T, info = fit(m, T0, views, prior=prior, dof=dof)
        if wide and info["found"] < 0.7:
            # деталь могла сползти в губках дальше, чем ищут края: пробуем начать с других мест
            free = prior if np.ndim(prior) == 2 else (*prior[:3], 9, 9, 12)
            for d in ((0, 0, -5), (0, 0, -9), (0, 0, 5), (4, 0, -3), (-4, 0, -3), (0, 4, -3), (0, -4, -3)):
                T1, i1 = fit(m, pose(None, d) @ T0, views, prior=free, dof=dof)
                if i1["found"] - 0.03 * i1["rms"] > info["found"] - 0.03 * info["rms"] + 0.03:
                    T, info = T1, i1
                if info["found"] > 0.85:
                    break
        return T, info, views

    def asm_frame(self):
        """Где сейчас сборка: по нижней детали."""
        return self.base_T @ inv(self.parts[0].asm)

    def park(self, s):
        self.go(s, dict(shoulder=92.0), 0.5, exact=False)
        self.go(s, UP, 0.6, exact=False)

    # ---------- поставить
    def place_base(self):
        """Нижняя деталь: поставить между открытых губок и зажать."""
        i, s, p = 0, self.steps[0], self.parts[0]
        vise = self.plan["vise"]
        turn = s["asm_yaw"] + vise["angle"]
        turn = (turn + 90) % 180 - 90
        self.upd(self.r.move({"turn": turn + self.st.turn_zero, "vise": 36}, 1.0))
        a = np.radians(vise["angle"])
        c = -np.array([np.cos(a), np.sin(a), 0]) * vise["shift"]
        frame = turn_pose(0)
        frame = pose(rot([0, 0, 1], s["asm_yaw"]), frame[:3, 3]) @ pose(None, c)
        goal = frame @ p.asm
        self.to_hover(i, goal, s["up"])
        for _ in range(2):
            if not self.correct(i, goal, s["up"], cams=("T",), prior=(4, 4, 6, 3, 3, 2)):
                break
        T0 = self.tool()
        self.carry(T0, pose(None, [0, 0, -s["up"] + 0.6]) @ T0, 2, s["g"], True)
        self.release(s["wide_asm"])
        self.retreat()
        self.say("Зажимаю нижнюю деталь в тисках")
        self.upd(self.r.move({"vise": max(8.0, vise["w"] / 2 - 4)}, 2.5))
        self.upd(self.r.wait(0.3))
        half = self.pos["vise"]
        self.park(self.A)
        flat = np.zeros((6, 3))
        flat[2, 0] = flat[3, 1] = flat[4, 2] = 1
        v = self.view("T")
        T, score = search_plane(p.model, goal, [v], [color_mask(v.img, p.color)], span=(8, 8, 8), down=2)
        # тиски сводят деталь к своей середине: вдоль их оси место известно лучше, чем видно камере
        ax = rot([0, 0, 1], self.pos["turn"] - self.st.turn_zero)[:, 0]
        T[:3, 3] += ax * (ax @ (goal[:3, 3] - T[:3, 3]))
        W = prior_axis((0.5, 0.5, 1.0), 0.12, 1.5, 0.3, ax)
        T, info = fit(p.model, T, [v], prior=W, dof=flat, radii=(7, 5, 4, 3, 3))
        self.say("Нижняя деталь сверху", est=dict(part=0, T=T.tolist(), where="asm"))
        if self.observe(self.box_points(0, T), part=(0, T)):
            T, info, _ = self.part_pose(0, T, ("T", self.O), prior_axis((0.5, 0.5, 1.0), 0.12, 1.5, 0.3, ax))
        self.say(f"Нижняя деталь: тиски сошлись до {2 * half:.1f} мм (по чертежу {vise['w']:.1f}), видно {info['found'] * 100:.0f} % краёв", est=dict(part=0, T=T.tolist(), where="asm"))
        off = inv(goal) @ T
        if abs(2 * half - vise["w"]) > 3.0 or np.hypot(*off[:2, 3]) > 9 or abs(T[2, 3] - goal[2, 3]) > 2.5:
            raise Fail("нижняя деталь встала в тиски криво")
        self.base_T = T
        self.done.append((0, T))

    def box_points(self, i, T):
        b = self.parts[i].mesh.bounds
        c = np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
        return c @ T[:3, :3].T + T[:3, 3]

    def to_hover(self, i, goal, up):
        """Перенести деталь из принтера и повиснуть над местом."""
        self.last_e, self.gain, self.fixes = None, 1.0, 0
        _, H = self.held
        T0 = self.tool()
        end = pose(None, [0, 0, up]) @ goal @ inv(H)
        low = self.steps[i]["grip"][2][3]
        # пронести над соседями на пластине
        top = max([T0[2, 3], end[2, 3], 110 + low] + [b[1][2] + 6 + low for b in self.plate_boxes()])
        a = T0.copy()
        a[2, 3] = min(top, max(T0[2, 3], 212))
        if a[2, 3] - T0[2, 3] > 1:
            self.carry(T0, a, 2, 0, True)
        b = end.copy()
        b[2, 3] = max(a[2, 3], end[2, 3])
        self.carry(a, b, 5, 0, True)
        if b[2, 3] - end[2, 3] > 0.5:
            self.carry(b, end, 1, 0, True)
        if not self.gripped():
            raise Fail(f"«{self.parts[i].name}» выпала по дороге")

    def correct(self, i, goal, up, cams, prior, first=None):
        """Посмотреть на висящую деталь и сдвинуть руку на промах. Возвращает True, если промах ещё был большой."""
        tool = self.tool()
        T0 = tool @ (first or self.held)[1]
        T, info, _ = self.part_pose(i, T0, cams, prior, others=self.done, wide=first is None)
        want = pose(None, [0, 0, up]) @ goal
        e = want[:3, 3] - T[:3, 3]
        ang = np.degrees(rotvec(want[:3, :3] @ T[:3, :3].T))
        self.say(f"«{self.parts[i].name}» висит мимо на {np.hypot(*e[:2]):.1f} мм, наклон {np.hypot(*ang[:2]):.1f}°, видно {info['found'] * 100:.0f} %", est=dict(part=i, T=T.tolist(), where="held"))
        if info["found"] < 0.5 or info["rms"] > 3.5:
            self.blind = True
            return False
        self.held = (i, inv(tool) @ T)
        self.last = (T, info)
        if np.hypot(*e[:2]) < 0.35 + 0.05 * self.fixes and abs(ang[2]) < 1.0 and (self.fixes or np.abs(ang[:2]).max() < 1.0):
            return False
        # люфт съедает маленькие движения: если прошлая поправка не подействовала, толкнуть сильнее
        if self.last_e is not None and np.linalg.norm(e - self.last_e) < 0.5 * np.linalg.norm(self.last_e):
            self.gain = min(self.gain * 1.5, 2.2)
        else:
            self.gain = 1.0
        self.last_e = e
        # наклон правим один раз: деталь прижата то к одной губке, то к другой и на вторую правку только переваливается
        self.fixes += 1
        c = self.parts[i].model.center
        goal_R = want[:3, :3] if self.fixes == 1 else rot([0, 0, 1], ang[2]) @ T[:3, :3]
        want = pose(goal_R, want[:3, :3] @ c + want[:3, 3] + e * (self.gain - 1) - goal_R @ c) if self.fixes == 1 else pose(goal_R, want[:3, 3] + e * (self.gain - 1))
        q = self.solve_tool(want @ inv(self.held[1]), open_deg=5.0)
        if q is None:                       # наклон не исправить: хотя бы сдвинуть
            fix = tool.copy()
            fix[:3, 3] += e
            q = self.solve_tool(fix, open_deg=5.0)
            if q is None:
                raise Fail("рука не дотягивается, чтобы поправить деталь")
        self.go(self.A, self.hold_cmd(q), 0.6)
        return True

    def retreat(self):
        T = self.tool()
        for up in (12, 45):
            q = self.solve_tool(pose(None, [0, 0, up]) @ T, open_deg=6.0)
            if q is None:
                break
            _, g = self.arm.mean(self.pos[f"{self.A}.a"], self.pos[f"{self.A}.b"])
            self.go(self.A, self.full(q, g), 0.6, exact=False)
        self.go(self.A, dict(shoulder=min(97.0, self.pos[f"{self.A}.shoulder"] + 6)), 0.5, exact=False)

    def place(self, i):
        """Вставить деталь i в то, что уже собрано."""
        s, p = self.steps[i], self.parts[i]
        turn = (self.steps[0]["asm_yaw"] - s["asm_yaw"] + 180) % 360 - 180
        a0 = self.pos["turn"]
        if abs(a0 - turn) > 175:
            turn -= np.sign(turn) * 360
        if abs(turn) > 1:
            self.upd(self.r.move({"turn": a0 - turn}, 1.0))
            D = turn_pose(0) @ pose(rot([0, 0, 1], self.pos["turn"] - a0)) @ inv(turn_pose(0))
            self.base_T = D @ self.base_T
            self.done = [(k, D @ T) for k, T in self.done]
            self.steps = [dict(x, asm_yaw=x["asm_yaw"] - turn) if k == 0 else x for k, x in enumerate(self.steps)]
            self.steps[0]["asm_yaw"] = s["asm_yaw"]
        # место считаем от той детали, в которую вставляем: она сама сидит в сборке с игрой
        n = self.host(i)
        k, seen0 = self.done[n]             # каким видели место, пока его ничто не закрывало
        link = inv(self.parts[k].asm) @ p.asm
        goal = seen0 @ link
        self.to_hover(i, goal, s["up"])
        self.stat["place_tries"] += 1
        T_h = self.tool() @ self.held[1]
        focus = np.concatenate([self.box_points(i, T_h)[[0, 2, 4, 6]], self.box_points(k, seen0)[[1, 3, 5, 7]]])
        cams = ("T", self.O) if self.observe(focus, held=self.held_points(self.tool()), part=(i, T_h), others=self.done) else ("T",)
        if len(cams) == 1:
            self.say("Второй рукой сбоку не подобраться, смотрю только сверху")
        # раз уж новая камера смотрит, уточнить и то, во что вставляем
        Tk = seen0
        ax = rot([0, 0, 1], self.pos["turn"] - self.st.turn_zero)[:, 0]
        W = prior_axis((0.5, 0.5, 0.8), 0.12, 0.8, 0.3, ax) if k == 0 else (1, 1, 1, 0.6, 0.6, 0.5)
        T2, inf, _ = self.part_pose(k, Tk, cams, W, others=[(i, T_h)] + self.done[:n] + self.done[n + 1:])
        if inf["found"] > 0.35 and inf["rms"] < 2.5:
            goal = T2 @ link
            self.done[n] = (k, T2)
            self.say(f"Уточнил, куда вставлять: «{self.parts[k].name}» сдвинулась на {np.hypot(*(T2 - Tk)[:2, 3]):.1f} мм, видно {inf['found'] * 100:.0f} %", est=dict(part=k, T=T2.tolist(), where="asm"))
        # куда опускать: ровно на место, потом вокруг. После трёх неудач поднять и посмотреть: упёршаяся деталь сбивается в губках
        spots = [(0.0, 0.0)] + [(r * np.cos(a), r * np.sin(a)) for r, t in ((0.8, 0), (1.2, 30)) for a in np.radians(t + np.array([0, 180, 60, 240, 120, 300]))]
        for n in range(0, len(spots), 3):
            if n:
                self.say(f"«{p.name}» упёрлась, осталось {left:.0f} мм. Поднимаю и смотрю снова")
                T = self.tool()
                T[2, 3] = (goal @ inv(self.held[1]))[2, 3] + s["up"]
                self.go_hold(T, 0.8)
                self.last_e, self.gain, self.fixes = None, 1.0, 0
            self.aim(i, goal, cams, focus)
            left = self.insert(i, goal, spots[n:n + 3])
            if left < 3.0:                  # иначе стоит на краю: отпускать нельзя, упадёт
                break
        else:
            raise Fail(f"«{p.name}» не входит на место, упирается за {left:.0f} мм")
        self.release(s["wide_asm"])
        self.retreat()
        return self.check(i, goal, cams)

    def aim(self, i, goal, cams, focus):
        """Навести висящую деталь на место. Плохо видно: посмотреть с другой стороны, и только потом верить моторам."""
        s, bad = self.steps[i], []
        prior, first = (5, 5, 6, 3, 3, 3), None
        if self.O not in cams:
            # одна камера сверху: вбок видно хорошо, высоту и наклон почти нет. Их берём из щипцов, иначе ошибка копится
            prior, first = (4, 4, 1.0, 0.8, 0.8, 2.5), self.held
        for _ in range(9):
            self.blind = False
            if first and self.last_e is not None and self.fixes >= 3:
                return
            if self.correct(i, goal, s["up"], cams, prior, first):
                continue
            if not self.blind:
                return
            if self.O in cams and len(bad) < 2:
                bad.append(self.st.arms[self.O].camera(self.q(self.O))[:3, 3])
                T = self.tool() @ self.held[1]
                self.say("Плохо вижу деталь в щипцах, смотрю с другой стороны")
                if self.observe(focus, held=self.held_points(self.tool()), part=(i, T), others=self.done, skip=bad):
                    continue
            self.say("Плохо вижу деталь в щипцах: верю моторам, а не картинке")
            return

    def insert(self, i, goal, spots):
        """Опускать отвесно и слушать мотор плеча. Упёрлось раньше времени: приподнять, сместиться на полмиллиметра, снова."""
        s, p = self.steps[i], self.parts[i]
        grip = inv(self.held[1])
        end = goal @ grip
        R = self.tool()[:3, :3]
        z_top = end[2, 3] + s["up"]
        # отсюда деталь начинает входить: на 2 мм выше первой возможной встречи
        z_near = end[2, 3] + max(2.0, min(s["up"] - 4, self.depth(i) + 2.0))
        shift = self.tool()[:2, 3].copy()
        tries, best = 0, 99.0
        for k, sp in enumerate(spots):
            tries += 1
            T = pose(R, [*(shift + sp), z_near])
            self.go_hold(T, 0.7 if k == 0 else 0.35)
            free = self.load[f"{self.A}.shoulder"]
            low = z_near - end[2, 3]
            z = z_near
            while z > end[2, 3] - 1.2:
                z = max(z - 2.0, end[2, 3] - 1.2)
                T[2, 3] = z
                self.go_hold(T, 0.25, exact=False)
                low = self.tool()[2, 3] - z
                # мотор мягкий: если рука отстала больше чем на 2.5 мм, она на что-то давит (около 0.3 Н на 1 мм)
                if low > 2.5 and z > end[2, 3] + 0.8:
                    break
            left = self.tool()[2, 3] - end[2, 3]
            best = min(best, left)
            if left < 1.2 and z <= end[2, 3] + 0.8:
                break
        self.say(f"Опустил «{p.name}» с {tries}-й попытки, до места осталось {max(0.0, left):.1f} мм")
        self.stat["insert_tries"] = self.stat.get("insert_tries", 0) + tries
        return left

    def host(self, i):
        """В какую из поставленных деталей вставляем: сдвинуть деталь вбок на миллиметр и посмотреть, во что упрётся сильнее."""
        from .plan import move
        me = move(self.parts[i].man, self.parts[i].asm)
        hit = [sum((move(me, pose(None, d)) ^ move(self.parts[j].man, self.parts[j].asm)).volume() for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1))) for j, _ in self.done]
        return int(np.argmax(hit))

    def depth(self, i):
        """На какой высоте над местом деталь ещё ничего не касается (по чертежам, с запасом вбок 1.5 мм)."""
        from .plan import move
        A = [move(self.parts[j].man, self.parts[j].asm) for j in range(i)]
        me = move(self.parts[i].man, self.parts[i].asm)
        for up in np.arange(self.steps[i]["up"], 0, -1.0):
            for d in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)):
                if any((move(me, pose(None, [d[0], d[1], up])) ^ a).volume() > 0.5 for a in A):
                    return float(up)
        return 0.0

    def go_hold(self, T, sec, exact=True):
        q = self.solve_tool(T, open_deg=5.0)
        if q is None:
            raise Fail("рука не дотягивается вниз до места")
        self.go(self.A, self.hold_cmd(q), sec, exact)

    def check(self, i, goal, cams):
        """Проверить камерами, что деталь встала на место."""
        p = self.parts[i]
        self.go(self.A, dict(shoulder=92.0), 0.6, exact=False)
        self.go(self.A, dict(slide=-500.0 if self.pos[f"{self.O}.slide"] > -380 else self.pos[f"{self.A}.slide"], yaw=0.0), 0.6, exact=False)
        self.upd(self.r.wait(3.0))          # подождать, пока деталь перестанет покачиваться
        T, info, _ = self.part_pose(i, goal, cams, (6, 6, 6, 4, 4, 4), others=self.done, wide=True)
        D = inv(goal) @ T
        d, a = D[:3, 3], np.degrees(np.linalg.norm(rotvec(D[:3, :3])))
        ok = info["found"] > 0.4 and np.hypot(*d[:2]) < 1.8 and abs(d[2]) < 1.8 and a < 5
        self.say(f"Проверка «{p.name}»: мимо {np.hypot(*d[:2]):.1f} мм, по высоте {d[2]:+.1f} мм, наклон {a:.1f}° " + ("- на месте" if ok else "- не на месте"), est=dict(part=i, T=T.tolist(), where="asm"))
        self.last_check = (T, info)
        if ok:
            self.done.append((i, T))
        return ok

    def regrasp(self, i):
        """Деталь стоит криво на сборке: взять её там, где её видно, и поставить снова."""
        T, info = self.last_check
        if info["found"] < 0.4:
            raise Fail(f"«{self.parts[i].name}» упала или не видна")
        Tg = T @ np.array(self.steps[i]["grip"])
        if np.degrees(np.arccos(np.clip(Tg[2, 2], -1, 1))) > 25:
            raise Fail(f"«{self.parts[i].name}» завалилась")
        self.stat["grasp_tries"] += 1
        self.park(self.O)
        Tg[:3, :3] = _upright(Tg[:3, :3])
        if not self.pick(i, Tg, T, self.steps[i]["wide_asm"]):
            raise Fail(f"не удалось снова взять «{self.parts[i].name}»")

    # ---------- всё вместе
    def run(self):
        t0 = time.time()
        try:
            self.calibrate()
            for i, p in enumerate(self.parts):
                self.say(f"Деталь {i + 1} из {len(self.parts)}: «{p.name}»", stage=i)
                self.park(self.O)
                self.grasp(i)
                if i == 0:
                    self.place_base()
                    continue
                ok = self.place(i)
                for _ in range(2):
                    if ok:
                        break
                    self.regrasp(i)
                    ok = self.place(i)
                if not ok:
                    raise Fail(f"«{p.name}» не встала на место за 3 попытки")
            self.park(self.A)
            self.park(self.O)
            self.say("Собрал. Камеры видят все детали на местах")
            return dict(ok=True, why="", stat=self.stat, sec=time.time() - t0)
        except Fail as e:
            self.say(f"Не получилось: {e}")
            return dict(ok=False, why=str(e), stat=self.stat, sec=time.time() - t0)


def _upright(R):
    """Пальцы строго вниз, раскрытие в ту же сторону."""
    x = np.array([R[0, 0], R[1, 0], 0.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]], 1)
