"""Модель станции для MuJoCo из чертежа (dannye/) плюс напечатанные детали. Внутри метры, радианы."""
import io, json, pathlib
import cv2, mujoco, numpy as np, trimesh
from . import nastrojki as N
from .detali import offset_piece, split_any, to_manifold, to_trimesh

DATA = pathlib.Path(__file__).resolve().parent.parent / "dannye"
SIDES = {"L": "left", "R": "right"}
ARM = ("slide", "yaw", "shoulder", "roll", "pitch", "a", "b")
CAD = {"a": "jaw_a", "b": "jaw_b"}
BIT_ENV, BIT_L, BIT_R, BIT_PART, BIT_FINGER = 1, 2, 4, 8, 16

# Метки, которые мастер напечатает и наклеит на станцию: номер -> (где, x, y, z, сторона), мм
METKI = json.loads((DATA / "metki.json").read_text(encoding="utf-8"))


def load_cad():
    meta = json.loads((DATA / "stanciya.json").read_text(encoding="utf-8"))
    arrays = np.load(DATA / "stanciya.npz")
    return meta, arrays


def _f(v):
    return " ".join(f"{x:.7g}" for x in np.ravel(v))


def cad_camera(m, rng=None, pos_err=0.0, ang_err=0.0):
    """Матрица посадки камеры из чертежа -> (место мм, поворот; ось z вперёд, x вправо, y вниз)."""
    m = np.array(m, float)
    R = m[:3, :3].copy()
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    p = m[:3, 3] + R[:, 2] * N.CAM_LENS
    if rng is not None:
        p = p + rng.normal(0, pos_err, 3)
        R = R @ cv2.Rodrigues(np.radians(rng.normal(0, ang_err, 3)))[0]
    return p, R


def _marker_obj(side):
    h = side / 2000
    v = [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0), (-h, -h, -1e-4), (h, -h, -1e-4), (h, h, -1e-4), (-h, h, -1e-4)]
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    f = [((1, 1), (2, 2), (3, 3)), ((1, 1), (3, 3), (4, 4)), ((5, 1), (7, 1), (6, 1)), ((5, 1), (8, 1), (7, 1))]
    f += [((a, 1), (b, 1), (c, 1)) for i in range(4) for a, b, c in ((i + 1, i + 5, (i + 1) % 4 + 1), ((i + 1) % 4 + 1, i + 5, (i + 1) % 4 + 5))]
    s = "".join(f"v {_f(p)}\n" for p in v) + "".join(f"vt {_f(p)}\n" for p in uv)
    return s + "".join("f " + " ".join(f"{a}/{t}" for a, t in tri) + "\n" for tri in f)


def marker_png(i, side):
    """Чёрный квадрат ArUco на белой наклейке, поле 1/8 стороны."""
    q = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), int(i), 240)
    img = cv2.copyMakeBorder(q, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return cv2.imencode(".png", img)[1].tobytes()


class Builder:
    def __init__(self, parts, err, rng):
        """parts: список словарей mesh (мм, низ детали на z=0), pose (4x4, мм, на пластине), color, name."""
        self.meta, self.arr = load_cad()
        self.err, self.rng = err, rng
        self.assets, self.mesh_xml, self.mat_xml = {}, [], []
        self.parts = parts
        k = err.kreplenie
        e = rng.normal(size=4) * np.array(N.DOCK_ERR) * k
        # насколько принтер стоит не там, где в чертеже (станцию вдвинули в уголки с ошибкой)
        self.dock = np.eye(4)
        self.dock[:3, :3] = cv2.Rodrigues(np.array([0, 0, np.radians(e[3])]))[0]
        self.dock[:3, 3] = e[:3] / 1000
        self.cams = {}
        self.slack = []

    # --- мелочи
    def mesh(self, name, v_mm, f):
        t = trimesh.Trimesh(np.asarray(v_mm, float) / 1000, f, process=False)
        self.assets[name + ".stl"] = t.export(file_type="stl")
        self.mesh_xml.append(f'<mesh name="{name}" file="{name}.stl" inertia="convex"/>')
        return name

    def bodies_of(self, link):
        return [b for b in self.meta["bodies"] if b["link"] == link]

    def visual(self, link, skip=()):
        out = []
        for b in self.bodies_of(link):
            if b["name"] in skip:
                continue
            c = b["color"].lstrip("#")
            rgb = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
            alpha = 0.18 if b["material"] == "polycarbonate" else 0.25 if b["material"] == "glass" else 1
            n = self.mesh(b["key"], self.arr[b["key"] + "v"], self.arr[b["key"] + "f"])
            out.append(f'<geom type="mesh" mesh="{n}" group="2" contype="0" conaffinity="0" mass="{b["grams"] / 1000:.6g}" rgba="{_f(rgb)} {alpha}"/>')
        return out

    def hull(self, name, v, bits, mu, extra=""):
        h = trimesh.convex.convex_hull(np.asarray(v, float))
        n = self.mesh(name, h.vertices, h.faces)
        return f'<geom name="{name}" type="mesh" mesh="{n}" group="3" mass="0" {self.bits(bits)} friction="{mu} 0.002 0.0001" {extra}/>'

    @staticmethod
    def bits(b):
        con = {BIT_ENV: BIT_L | BIT_R | BIT_PART, BIT_L: BIT_ENV | BIT_R | BIT_PART, BIT_R: BIT_ENV | BIT_L | BIT_PART,
               BIT_PART: BIT_ENV | BIT_L | BIT_R | BIT_PART}
        extra = b & BIT_FINGER
        base = b & ~BIT_FINGER
        return f'contype="{base | extra}" conaffinity="{con[base] | extra}"'

    def box(self, lo, hi, bits=BIT_ENV, mu=None, name="", inner=""):
        lo, hi = np.array(lo, float) / 1000, np.array(hi, float) / 1000
        nm = f'name="{name}"' if name else ""
        return f'<geom {nm} type="box" pos="{_f((lo + hi) / 2)}" size="{_f((hi - lo) / 2)}" group="3" mass="0" {self.bits(bits)} friction="{mu or self.err.trenie} 0.002 0.0001"/>'

    def verts(self, name):
        b = next(b for b in self.meta["bodies"] if b["name"] == name)
        return self.arr[b["key"] + "v"].astype(float)

    # --- суставы с приводом
    def joint(self, jname, cad, slides=False, scale=1.0, limits=None):
        """Два соосных сустава: первый крутит привод, второй это люфт и податливость, привод его не видит."""
        j = self.meta["joints"][cad]
        kind = jname.split(".")[-1]
        u = 0.001 if slides else np.pi / 180
        lim = limits or j["limits"]
        half = N.LYUFT.get(kind, 0) * self.err.lyuft / 2 * u + 1e-7
        k = N.ZHEST.get(kind, 0) / (self.err.trosik if kind in ("pitch", "a", "b", "yaw", "shoulder") else 1)
        t = "slide" if slides else "hinge"
        pos = np.array(j["point"], float) / 1000
        arm, fric, damp = self.drive(kind)[1:4]
        s = (f'<joint name="{jname}" type="{t}" pos="{_f(pos)}" axis="{_f(j["axis"])}" ref="{j["value"] if not slides else j["value"] / 1000}" '
             f'limited="true" range="{lim[0] * (0.001 if slides else 1)} {lim[1] * (0.001 if slides else 1)}" armature="{arm:.6g}" frictionloss="{fric:.6g}" damping="{damp:.6g}"/>')
        if kind in N.LYUFT and k:
            small = kind in ("a", "b", "pitch", "roll")
            I = 0.05 if slides else dict(roll=5e-5, pitch=2e-5, a=1e-5, b=1e-5).get(kind, 1e-4)
            c = 2 * 0.3 * np.sqrt(k * (0.7 if slides else I * 2 if small else 0.01))
            r = 3 * half + 2e-3 if slides else np.degrees(3 * half) + 8
            s += (f'<joint name="{jname}_l" type="{t}" pos="{_f(pos)}" axis="{_f(j["axis"])}" limited="true" range="{-r:.7g} {r:.7g}" '
                  f'armature="{I}" damping="{c * 0.1:.4g}" frictionloss="{0.2 if slides else 3e-4 if small else 2e-3}"/>')
            # мёртвая зона шириной в люфт, за ней пружина: так податливость тросика и трубки не зависит от массы
            self.slack.append(f'<fixed name="{jname}_l" springlength="{-half:.7g} {half:.7g}" stiffness="{k:.6g}" damping="{c:.4g}"><joint joint="{jname}_l" coef="1"/></fixed>')
        return s

    @staticmethod
    def drive(kind):
        """kp, armature, frictionloss, damping, предел усилия в единицах сустава."""
        if kind in ("yaw", "shoulder", "turn"):
            b, g = N.BIG, 1.0
        elif kind == "slide":
            b, g = N.SMALL, 1 / N.R_SLIDE
        elif kind.startswith("vise"):
            b, g = N.SMALL, 1 / N.R_VISE
        else:
            b, g = N.SMALL, N.RATIO[kind]
        rail = {"slide": 2.0, "vise": 1.0}.get(kind, 0)
        return b["kp"] * g * g, b["arm"] * g * g, b["fric"] * g + rail, b["damp"] * g * g, b["max"] * g

    def chain(self, s):
        """Кабельная цепь руки: нижняя ветка лежит на крышке, верхняя едет с кареткой. Форма из чертежа arm_chain."""
        x0, x1 = (66, 87) if s == "R" else (-87, -66)
        bit = BIT_L if s == "L" else BIT_R
        # препятствие с запасом: верхняя ветка всей длины едет с кареткой, нижняя лежит всегда целиком
        y = self.meta["joints"][f"{SIDES[s]}.slide"]["value"] + 25
        ride = self.box((x0, y - 262, 124), (x1, y, 138), bit, name=f"{s}.chain")
        low = self.box((x0, -537, 74), (x1, -240, 88), name=f"e.chain{s}")
        vis = "".join(f'<geom name="{s}.chain_{n}" type="{t}" pos="{(x0 + x1) / 2000} -.3 .1" size=".0105 .007 .007" {q} rgba=".15 .157 .17 1" group="2" contype="0" conaffinity="0" mass="0"/>'
                      for n, t, q in (("low", "box", ""), ("high", "box", ""), ("bend", "cylinder", 'euler="0 90 0"')))
        return ride, low + vis

    def camera(self, name, cad_body, link_scale=1.0):
        b = next(b for b in self.meta["bodies"] if b["name"] == cad_body)
        k = self.err.kreplenie
        p, R = cad_camera(b["matrix"], self.rng, N.CAM_POS_ERR * k, N.CAM_ANG_ERR * k)
        f = 1 + self.rng.normal(0, N.CAM_FOCAL_ERR * k)
        fovy = np.degrees(2 * np.arctan(np.tan(np.radians(N.fovy(self.err.obzor) / 2)) / f))
        self.cams[name] = dict(p=p, R=R, fovy=fovy)
        return f'<camera name="{name}" pos="{_f(p / 1000)}" xyaxes="{_f(R[:, 0])} {_f(-R[:, 1])}" fovy="{fovy:.6g}"/>'

    def markers(self, where):
        out = []
        for i, (w, x, y, z, side) in METKI.items():
            if w != where:
                continue
            full = side * 1.25
            self.assets[f"m{i}.png"] = marker_png(i, side)
            self.assets[f"m{i}.obj"] = _marker_obj(full).encode()
            self.mat_xml.append(f'<texture name="mt{i}" type="2d" file="m{i}.png"/><material name="mm{i}" texture="mt{i}" specular="0" shininess="0"/>')
            self.mesh_xml.append(f'<mesh name="mk{i}" file="m{i}.obj" inertia="shell"/>')
            out.append(f'<geom type="mesh" mesh="mk{i}" material="mm{i}" pos="{x / 1000} {y / 1000} {z / 1000 + 2e-4}" group="2" contype="0" conaffinity="0" mass="0"/>')
        return out

    # --- рука
    def arm(self, s):
        side, bit, mu = SIDES[s], BIT_L if s == "L" else BIT_R, self.err.trenie
        V = lambda n: self.verts(f"{side}.{n}")
        J = lambda k, **kw: self.joint(f"{s}.{k}", f"{side}.{CAD.get(k, k)}", **kw)
        jaws = {}
        for k, i in (("a", 0), ("b", 1)):
            b = next(b for b in self.meta["bodies"] if b["name"] == f"{side}.jaws[{i}]")
            M = np.array(b["matrix"])
            t = trimesh.Trimesh(self.arr[b["key"] + "v"].astype(float), self.arr[b["key"] + "f"]).apply_transform(np.linalg.inv(M))
            t.merge_vertices(digits_vertex=4)
            if t.volume < 0:
                t.invert()
            m = to_manifold(t)
            cut = lambda lo, hi: to_trimesh(m.trim_by_plane([0, 0, 1], lo).trim_by_plane([0, 0, -1], -hi)).apply_transform(M).vertices
            jaws[k] = [self.hull(f"{s}.{k}.tip", cut(-31, -16.12), bit | BIT_FINGER, mu),
                       self.hull(f"{s}.{k}.mid", cut(-16.12, -5.0), bit, mu), self.hull(f"{s}.{k}.hub", cut(-5.0, 6), bit, mu)]
        tube = self.meta["joints"][f"{side}.roll"]
        p0, ax = np.array(tube["point"]), np.array(tube["axis"])
        down = ax * np.sign(ax @ (V("wrist_base").mean(0) - p0))
        tube_geom = (f'<geom type="cylinder" fromto="{_f((p0 + down * 60) / 1000)} {_f((p0 + down * 362) / 1000)}" size="0.006" group="3" mass="0" {self.bits(bit)}/>')
        spring = self.meta["bodies"]
        M1 = np.array(next(b for b in spring if b["name"] == f"{side}.turret_base")["matrix"])
        M2 = np.array(next(b for b in spring if b["name"] == f"{side}.pod")["matrix"])
        h1, h2 = (M1 @ [7, -23, 232, 1])[:3] / 1000, (M2 @ [21, 7.5, 53.5, 1])[:3] / 1000
        vis = lambda l: "".join(self.visual(f"{side}.{l}"))
        hulls = lambda link, names: "".join(self.hull(f"{s}.{link}.{i}", V(n), bit, mu) for i, n in enumerate(names))
        return (
            f'<body name="{s}.slide">{J("slide", slides=True)}{vis("slide")}{hulls("slide", ["post", "chain_shelf"])}{self.chain(s)[0]}'
            f'<body name="{s}.yaw">{J("yaw")}{vis("yaw")}{hulls("yaw", ["turret_base", "turret", "shoulder_servo"])}<site name="{s}.h1" pos="{_f(h1)}"/>'
            f'<body name="{s}.shoulder">{J("shoulder")}{vis("shoulder")}{hulls("shoulder", ["pod", "roll_servo", "drum_servos[0]", "drum_servos[1]", "drum_servos[2]", "cable_pad"])}<site name="{s}.h2" pos="{_f(h2)}"/>'
            f'<body name="{s}.roll">{J("roll")}{vis("roll")}{tube_geom}{hulls("roll", ["cam_clip", "cam_cap", "hand_camera", "wrist_base"])}{self.camera(s, f"{side}.hand_camera")}'
            f'<body name="{s}.pitch">{J("pitch")}{vis("pitch")}{hulls("pitch", ["wrist_link"])}'
            f'<body name="{s}.a">{J("a")}{vis("jaw_a")}{"".join(jaws["a"])}</body>'
            f'<body name="{s}.b">{J("b")}{vis("jaw_b")}{"".join(jaws["b"])}</body>'
            f'</body></body></body></body></body>')

    # --- платформа с тисками
    def table(self):
        mu = self.err.trenie
        vise = ""
        for k, i in (("a", 0), ("b", 1)):
            cad = "turntable.clamp" if k == "a" else "turntable.clamp_far"
            j = dict(self.meta["joints"][cad], limits=[8, 36])
            self.meta["joints"][cad] = j
            V = lambda n: self.verts(f"turntable.{n}[{i}]")
            jaw = V("jaws")
            low = jaw[jaw[:, 2] < 78.4]
            face = trimesh.convex.convex_hull(V("pads")).vertices
            # стенка губки: всё, что стоит у накладки, без пятки и рёбер
            ax = np.array(j["axis"], float)
            d = jaw @ ax
            wall = jaw[d < d.min() + 6.4]
            vise += (f'<body name="vise_{k}">{self.joint(f"vise_{k}", cad, slides=True)}{"".join(self.visual(f"table.clamp_{k}"))}'
                     f'{self.hull(f"vise_{k}.wall", wall, BIT_ENV, mu)}{self.hull(f"vise_{k}.foot", low, BIT_ENV, mu)}{self.hull(f"vise_{k}.pad", face, BIT_ENV, 2 * mu)}</body>')
        cover = f'<geom name="platform" type="cylinder" pos="0 -.110 .0722" size=".075 .0018" group="3" mass="0" {self.bits(BIT_ENV)} friction="{mu} 0.002 0.0001"/>'
        turned = self.meta["joints"]["turntable.turn"]["value"]
        q = np.radians(turned) / 2
        marks = f'<body name="turn_marks" pos="0 -.110 .074" quat="{np.cos(q)} 0 0 {np.sin(q)}">{"".join(self.markers("platforma"))}</body>'
        return (f'<body name="turn">{self.joint("turn", "turntable.turn")}{"".join(self.visual("table.turn"))}{cover}{marks}{vise}</body>')

    # --- неподвижное
    def world(self):
        printer = ("printer", "door", "plate", "head")
        env = "".join(self.visual("world", skip=printer))
        env += self.box((-89, -195, 45), (89, -20, 73.4)) + self.box((-88, -535, 16), (88, -205, 74))
        for n in ("tray", "mast", "boom", "side.beam", "side.post", "side.cross_rail", "side.plate", "side.grav_tool", "side.grav_nose", "side.driver_tool", "side.driver_nose",
                  "side.driver_slide", "side.grav_slide", "side.screen_front", "side.screen_left", "side.screen_right", "top_camera", "cam_plate", "hood_right", "hood_left", "hood_back", "stop_button", "side.esp_box"):
            env += self.hull("e." + n, self.verts(n), BIT_ENV, self.err.trenie)
        for i in range(4):
            env += self.hull(f"e.screw{i}", self.verts(f"screws[{i}]"), BIT_ENV, self.err.trenie)
        env += self.chain("L")[1] + self.chain("R")[1]
        env += "".join(self.markers("stol")) + self.camera("T", "top_camera")
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.dock[:3, :3].ravel())
        pr = "".join(self.visual(l, ()) for l in ()) 
        for b in self.meta["bodies"]:
            if b["name"] in printer:
                b["link"] = "printer"
        pr = "".join(self.visual("printer")) + "".join(self.markers("plastina"))
        pr += self.box((-128, 67, 62), (128, 323, 74), name="plate")
        for lo, hi in (((-196, 0, 0), (-152, 406, 478)), ((152, 0, 0), (196, 406, 478)), ((-152, 0, 0), (152, 366, 42)), ((-152, 366, 0), (152, 406, 478)),
                       ((-152, 0, 407), (152, 366, 478)), ((-180, -326, 33), (-164, 0, 416)), ((-135, 293, 330), (-75, 347, 400))):
            pr += self.box(lo, hi)
        env += f'<body name="printer" pos="{_f(self.dock[:3, 3])}" quat="{_f(q)}">{pr}</body>'
        return env

    # --- детали
    def part(self, i, p):
        t = p["mesh"]
        d = self.rng.uniform(-1, 1) * self.err.razmer / 2      # половина ошибки размера на каждую сторону
        p["size_err"] = 2 * d
        pieces = p.get("pieces") or split_any(t)[0]
        n = self.mesh(f"part{i}", t.vertices, t.faces)
        rgb = [int(p["color"].lstrip("#")[j:j + 2], 16) / 255 for j in (0, 2, 4)]
        rho = N.PLA * 1000 * N.ZAPOLNENIE
        mass = t.volume * 1e-9 * rho
        I = t.moment_inertia * 1e-15 * rho
        I = (I + I.T) / 2 + np.eye(3) * 1e-10
        T = np.array(p["pose"], float)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (self.dock[:3, :3] @ T[:3, :3]).ravel())
        pos = self.dock[:3, :3] @ (T[:3, 3] / 1000) + self.dock[:3, 3]
        geoms = f'<geom name="partvis{i}" type="mesh" mesh="{n}" group="2" contype="0" conaffinity="0" mass="0" rgba="{_f(rgb)} 1"/>'
        for j, q in enumerate(pieces):
            q = offset_piece(q, d)
            geoms += self.hull(f"part{i}.{j}", q.vertices, BIT_PART, self.err.trenie)
        # «печать»: слои, видны только пока деталь растёт
        z0, z1 = t.bounds[:, 2]
        layers, m = 14, to_manifold(t)
        for j in range(layers):
            a, b = z0 + (z1 - z0) * j / layers, z0 + (z1 - z0) * (j + 1) / layers
            s = to_trimesh(m.trim_by_plane([0, 0, 1], a).trim_by_plane([0, 0, -1], -b))
            nm = self.mesh(f"layer{i}.{j}", s.vertices, s.faces)
            geoms += f'<geom name="{nm}" type="mesh" mesh="{nm}" group="2" contype="0" conaffinity="0" mass="0" rgba="{_f(rgb)} 0"/>'
        full = f'{I[0, 0]:.6g} {I[1, 1]:.6g} {I[2, 2]:.6g} {I[0, 1]:.6g} {I[0, 2]:.6g} {I[1, 2]:.6g}'
        return (f'<body name="part{i}" pos="{_f(pos)}" quat="{_f(quat)}"><freejoint name="part{i}"/>'
                f'<inertial pos="{_f(t.center_mass / 1000)}" mass="{mass:.6g}" fullinertia="{full}"/>{geoms}</body>')

    def build(self):
        world = self.world() + self.table() + self.arm("L") + self.arm("R")
        world += "".join(self.part(i, p) for i, p in enumerate(self.parts))
        act = ""
        for name in [f"{s}.{k}" for s in SIDES for k in ARM] + ["turn", "vise_a"]:
            kp, _, _, _, top = self.drive(name.split(".")[-1])
            act += f'<position name="{name}" joint="{name}" kp="{kp:.6g}" forcelimited="true" forcerange="{-top:.6g} {top:.6g}" ctrllimited="false"/>'
        eq = '<joint joint1="vise_b" joint2="vise_a" solref="0.004 1" solimp="0.99 0.999 0.0001"/>'
        ten = "".join(f'<spatial name="{s}.spring" stiffness="100" damping="0.05" springlength="0 0.022" rgba="0 0 0 0"><site site="{s}.h1"/><site site="{s}.h2"/></spatial>' for s in SIDES)
        xml = f'''<mujoco model="stanciya"><compiler angle="degree" autolimits="true" boundmass="1e-6" boundinertia="1e-10"/>
<option timestep="{N.STEP}" integrator="implicitfast" cone="elliptic" impratio="100" noslip_iterations="0" iterations="100" tolerance="1e-10"><flag multiccd="enable" nativeccd="disable"/></option>
<size memory="200M"/>
<default><geom solref="{2 * N.STEP} 1" solimp="0.95 0.99 0.0005" condim="4"/></default>
<visual><headlight ambient="0.42 0.42 0.42" diffuse="0.25 0.25 0.25" specular="0 0 0"/><map znear="0.004" zfar="4" shadowclip="0.8"/><quality shadowsize="4096" offsamples="4"/>
<global offwidth="{N.CAM_W}" offheight="{N.CAM_H}"/></visual>
<asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".78 .8 .83" rgb2=".6 .62 .66" width="64" height="64"/>
<texture name="wood" type="2d" builtin="flat" rgb1=".60 .52 .43" width="32" height="32"/><material name="wood" texture="wood" specular="0"/>{"".join(self.mat_xml)}{"".join(self.mesh_xml)}</asset>
<worldbody><light pos="-.35 -.75 1.3" dir=".3 .55 -1" diffuse=".55 .55 .53" specular=".08 .08 .08" castshadow="true" directional="false" cutoff="70"/>
<light pos="0 .06 .40" dir="0 .5 -1" diffuse=".35 .35 .36" specular="0 0 0" castshadow="false" cutoff="80"/>
<geom name="floor" group="2" type="box" size="1.2 1.2 .01" pos="0 -.2 -.01" material="wood" contype="1" conaffinity="14" friction="{self.err.trenie} 0.002 0.0001"/>
<camera name="obzor" pos=".62 -1.12 .86" xyaxes=".87 .49 0 -.27 .48 .834" fovy="40"/>
{world}</worldbody><tendon>{ten}{"".join(self.slack)}</tendon><equality>{eq}</equality><actuator>{act}</actuator></mujoco>'''
        self.xml = xml
        return mujoco.MjModel.from_xml_string(xml, self.assets)
