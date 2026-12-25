"""Проверка физики на задаче с известным ответом: брусок зажат двумя губками с силой 3,7 Н, трение 0,3.
По закону Кулона его можно вытянуть вверх силой 2 * 0,3 * 3,7 = 2,2 Н. Настройки касаний берём из настоящей модели станции."""
import pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import mujoco, numpy as np  # noqa: E402
from fizika import nastrojki as N  # noqa: E402


def _iz_modeli():
    src = (pathlib.Path(__file__).resolve().parent.parent / "fizika" / "stanciya.py").read_text(encoding="utf-8")
    opt = re.search(r"<option.*?</option>", src)[0].replace("{N.STEP}", str(N.STEP))
    geom = re.search(r"<default>(<geom .*?/>)</default>", src)[1].replace("{2 * N.STEP}", str(2 * N.STEP))
    return opt, geom.replace("/>", ' friction="0.3 0.002 0.0001"/>')


def sryv(naklon):
    """Сила в Н, при которой брусок выскользнул вверх из губок, наклонённых на naklon градусов, и насколько губки в нём утонули (мм)."""
    box = lambda x, y, z: " ".join(f"{a * x} {b * y} {c * z}" for a in (-1, 1) for b in (-1, 1) for c in (-1, 1))  # noqa: E731
    opt, geom = _iz_modeli()
    m = mujoco.MjModel.from_xml_string(f"""<mujoco>{opt}<default>{geom}</default>
<asset><mesh name="p" vertex="{box(.005, .0042, .009)}"/><mesh name="b" vertex="{box(.004, .010, .020)}"/></asset><worldbody>
<body pos="-.0091 0 .0325" euler="0 {naklon} 0"><geom type="mesh" mesh="p" mass=".02"/></body>
<body pos=".0095 0 .0325" euler="0 {-naklon} 0"><joint name="j" type="slide" axis="1 0 0" damping="5"/><geom type="mesh" mesh="p" mass=".02"/></body>
<body name="b" pos="0 0 .02"><freejoint/><geom type="mesh" mesh="b" mass=".0048"/></body></worldbody>
<actuator><motor joint="j"/></actuator></mujoco>""")
    d = mujoco.MjData(m)
    d.ctrl[0] = -3.7
    b = m.body("b").id
    for _ in range(int(0.6 / N.STEP)):
        mujoco.mj_step(m, d)
    p, sunk, f = d.xpos[b].copy(), -min([c.dist for c in d.contact[:d.ncon]] or [0]) * 1000, 0.0
    while f < 5 and np.linalg.norm(d.xpos[b] - p) < 0.002:
        f += 1.5 * N.STEP
        d.xfrc_applied[b, 2] = -f
        mujoco.mj_step(m, d)
    return f, sunk


def test_hvat():
    for naklon in (0, 3, -3):
        f, sunk = sryv(naklon)
        t = np.tan(np.radians(naklon))                # губки клином вниз держат хуже, клином вверх лучше
        zhdu = 2 * 3.7 * (0.3 - max(t, 0))
        print(f"наклон {naklon:+d}: срыв {f:.2f} Н, ждали около {zhdu:.2f}; губка утонула на {sunk:.2f} мм")
        assert abs(f - zhdu) < 0.35 and sunk < 0.1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_hvat()
