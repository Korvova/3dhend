"""«Настоящий мир»: физика, моторы, камеры. Правду о деталях знает только он и судья.

Программе управления отсюда уходит только то, что вернули методы look / read / move / wait / set_limit (см. svyaz.py).
"""
import cv2, mujoco, numpy as np
from . import nastrojki as N
from .stanciya import ARM, SIDES, Builder

JOINTS = [f"{s}.{k}" for s in SIDES for k in ARM] + ["turn", "vise"]
SPEED = dict(slide=60, yaw=60, shoulder=45, roll=120, pitch=120, a=150, b=150, turn=60, vise=15)   # мм/с и градусы/с, предел программы


class Mir:
    def __init__(self, parts, err, seed=0):
        self.err, self.seed = err, seed
        rng = np.random.default_rng([seed, 1])
        self.noise = np.random.default_rng([seed, 2])
        self.builder = Builder(parts, err, rng)
        self.m = self.builder.build()
        self.d = mujoco.MjData(self.m)
        self.parts = parts
        m = self.m
        mm = lambda j: 1000.0 if m.joint(j).type[0] == mujoco.mjtJoint.mjJNT_SLIDE else 180 / np.pi
        self.act = {j: ("vise_a" if j == "vise" else j) for j in JOINTS}
        self.adr = {j: m.joint(a).qposadr[0] for j, a in self.act.items()}
        self.aid = {j: m.actuator(a).id for j, a in self.act.items()}
        self.unit = {j: mm(a) for j, a in self.act.items()}
        self.range = {j: m.joint(a).range * self.unit[j] for j, a in self.act.items()}
        kind = {j: j.split(".")[-1] for j in JOINTS}
        gear = {j: N.RATIO.get(kind[j], 1.0) for j in JOINTS}
        # шаг датчика в единицах сустава
        self.step = {j: (N.SHAG / 360 * 62.832 if kind[j] == "slide" else N.SHAG / 360 * 50.265 if kind[j] == "vise" else N.SHAG / gear[j]) for j in JOINTS}
        zero = {**N.ZERO_ERR, "vise": 0.2}
        self.zero = {j: rng.normal(0, zero[kind[j]]) * err.kreplenie for j in JOINTS}
        self.top = {j: float(m.actuator_forcerange[self.aid[j], 1]) for j in JOINTS}
        self.m.actuator_forcerange[self.aid["vise"]] = [-N.VISE_N, N.VISE_N]
        self.pid = [m.body(f"part{i}").id for i in range(len(parts))]
        self.stuck = [None] * len(parts)
        self.printed = [True] * len(parts)
        self.on_step = None         # окно просмотра: вызывается раз в кадр
        self.frame_dt, self._next = 1 / 25, 0.0
        self.renderers = {}
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[2] = 1
        self.reset()

    # --- старт: руки подняты и убраны, тиски открыты
    def reset(self):
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        home = {"L.slide": -500, "R.slide": -500, "turn": 0, "vise": 36}
        for s in SIDES:
            home.update({f"{s}.yaw": 0, f"{s}.shoulder": 92, f"{s}.roll": 0, f"{s}.pitch": 0, f"{s}.a": 0, f"{s}.b": 0})
        self.cmd = {}
        for j, v in home.items():
            d.qpos[self.adr[j]] = v / self.unit[j]
            self.cmd[j] = v + self.zero[j]
        d.qpos[m.joint("vise_b").qposadr[0]] = home["vise"] / 1000
        self._ctrl()
        mujoco.mj_forward(m, d)
        self.run(0.4)
        for i, b in enumerate(self.pid):
            self.stuck[i] = (d.xpos[b].copy(), d.xmat[b].copy())

    def _ctrl(self):
        for j, v in self.cmd.items():
            s = self.step[j]
            self.d.ctrl[self.aid[j]] = (round(v / s) * s - self.zero[j]) / self.unit[j]

    def _stick(self):
        """Прилипание к пластине: держит вниз и вбок, пока деталь не сдвинули на 0.3 мм."""
        for i, s in enumerate(self.stuck):
            if s is None:
                continue
            b = self.pid[i]
            move = self.d.xpos[b] - s[0]
            if np.linalg.norm(move) > 3e-4 or self.err.prilipanie <= 0:
                self.stuck[i] = None
                self.d.xfrc_applied[b] = 0
            else:
                self.d.xfrc_applied[b, :3] = -move / 3e-4 * self.err.prilipanie - np.array([0, 0, 0.2 * self.err.prilipanie])

    def run(self, sec):
        for _ in range(max(1, round(sec / N.STEP))):
            self._stick()
            mujoco.mj_step(self.m, self.d)
        if self.on_step and self.d.time >= self._next:
            self._next = self.d.time + self.frame_dt
            self.on_step(self)

    # ====== то, что доступно программе управления ======
    def read(self):
        """Показания моторов: положение (градусы, мм) и усилие (доля от предела мотора, со знаком)."""
        pos, load = {}, {}
        for j in JOINTS:
            v = self.d.qpos[self.adr[j]] * self.unit[j] + self.zero[j]
            pos[j] = round(round(v / self.step[j]) * self.step[j], 4)
            f = self.d.actuator_force[self.aid[j]] / self.top[j]
            load[j] = round(float(f + self.noise.normal(0, 0.01)), 3)
        return dict(pos=pos, load=load, time=round(self.d.time, 3))

    def set_limit(self, joint, share):
        """Предел усилия мотора, доля от максимума."""
        f = float(np.clip(share, 0.01, 1)) * self.top[joint]
        self.m.actuator_forcerange[self.aid[joint]] = [-f, f]

    def move(self, target, sec=1.0, stop=None):
        """Плавно вести моторы к целям. stop: {сустав: [обычное усилие, насколько можно отойти]}, иначе встать. Возвращает показания."""
        start = {j: self.cmd[j] for j in target}
        goal = {}
        for j, v in target.items():
            lo, hi = self.range[j]
            goal[j] = float(np.clip(v, lo + self.zero[j], hi + self.zero[j]))
            kind = j.split(".")[-1]
            sec = max(sec, 1.9 * abs(goal[j] - start[j]) / SPEED[kind])
        sec = min(sec, 30.0)
        t0, hits, stopped = self.d.time, 0, None
        while self.d.time < t0 + sec and not stopped:
            x = min(1.0, (self.d.time - t0 + 0.01) / sec)
            x = x * x * x * (10 - 15 * x + 6 * x * x)
            for j in goal:
                self.cmd[j] = start[j] + (goal[j] - start[j]) * x
            self._ctrl()
            self.run(0.01)
            for j, (mid, tol) in (stop or {}).items():
                if abs(self.d.actuator_force[self.aid[j]] / self.top[j] - mid) > tol:
                    hits += 1
                    if hits >= 3:
                        stopped = j
                    break
            else:
                hits = 0
        self.run(0.05) if self.on_step is None else [self.run(0.01) for _ in range(5)]
        out = self.read()
        out["stopped"] = stopped
        return out

    def wait(self, sec):
        for _ in range(round(min(sec, 20) / 0.01)):
            self.run(0.01)
        return self.read()

    def look(self, cam):
        """Снимок одной из трёх камер, как у дешёвой вебкамеры: шум, размытие, сжатие."""
        img = self.render(cam, N.CAM_W, N.CAM_H).astype(np.float32)
        k = self.err.kamera
        if k > 0:
            img = cv2.GaussianBlur(img, (0, 0), N.CAM_BLUR * max(k, 0.3))
            img = img * (1 + self.noise.normal(0, 0.02 * k)) + self.noise.normal(0, N.CAM_NOISE * k, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        jpg = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    def _chains(self):
        """Перерисовать кабельные цепи под то место, где сейчас каретки (только вид; препятствие задано в stanciya.py)."""
        for s in "LR":
            j = self.m.joint(f"{s}.slide")
            ride = float(self.d.qpos[j.qposadr[0]])
            bend = (ride - 0.505) / 2
            for n, y0, y1, z in (("low", bend, -0.240, 0.081), ("high", bend, ride + 0.025, 0.131)):
                g = self.m.geom(f"{s}.chain_{n}")
                g.pos[1:], g.size[1:] = [(y0 + y1) / 2, z], [abs(y1 - y0) / 2, 0.007]
            g = self.m.geom(f"{s}.chain_bend")
            g.pos[1:], g.size[:2] = [bend, 0.106], [0.032, 0.0104]
            for n in ("low", "high", "bend"):          # они в неподвижном мире, поэтому место в сцене то же
                self.d.geom_xpos[self.m.geom(f"{s}.chain_{n}").id] = self.m.geom(f"{s}.chain_{n}").pos

    # ====== дальше только для показа и судьи ======
    def render(self, cam, w, h):
        if (w, h) not in self.renderers:
            self.renderers[w, h] = mujoco.Renderer(self.m, h, w)
        r = self.renderers[w, h]
        self._chains()
        r.update_scene(self.d, cam, self.opt)
        return r.render()

    def show_printed(self, i, frac):
        """Показ печати: видно столько слоёв детали i, сколько уже напечатано (1 = готова)."""
        m = self.m
        full = frac >= 1
        m.geom(f"partvis{i}").rgba[3] = 1.0 if full else 0.0
        for j in range(14):
            m.geom(f"layer{i}.{j}").rgba[3] = 1.0 if (not full and j < frac * 14) else 0.0

    def part_pose(self, i):
        """Правда для судьи: 4x4, мм."""
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.pid[i]].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.pid[i]] * 1000
        return T

    def close(self):
        for r in self.renderers.values():
            r.close()
