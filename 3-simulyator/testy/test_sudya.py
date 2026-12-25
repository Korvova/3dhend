"""Судья на заранее известных случаях: собранный верно маятник принять, упавший или заклинивший нет."""
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mujoco, numpy as np  # noqa: E402
from fizika.nastrojki import Oshibki  # noqa: E402
from fizika.sudya import sudit  # noqa: E402
from progon import postroit_mir  # noqa: E402
from upravlenie.kinematika import pose, rot  # noqa: E402
from upravlenie.plan import load_folder, make_plan  # noqa: E402


def sobrat_rukami_boga(sdvig=(0, 0, 0), naklon=0, trenie=0.3):
    """Только для проверки судьи: сразу поставить детали на места."""
    parts, plan = make_plan(load_folder(ROOT / "primery" / "mayatnik")[1])
    m = postroit_mir(parts, plan, Oshibki(trenie=trenie), 1)
    base = pose(rot([0, 0, 1], -plan["vise"]["angle"]), [0, -110, 74.1])
    for i, p in enumerate(parts):
        T = base @ p.asm
        if i:
            T[2, 3] += 0.6
        if i == 2:
            T = T @ pose(rot([0, 1, 0], naklon), sdvig)
        q = m.m.jnt_qposadr[m.m.body(f"part{i}").jntadr[0]]
        m.d.qpos[q:q + 3] = T[:3, 3] / 1000
        mujoco.mju_mat2Quat(m.d.qpos[q + 3:q + 7], T[:3, :3].ravel())
        m.stuck[i] = None
    m.move({"vise": plan["vise"]["w"] / 2 - 4}, 1.5)
    return m, [p.asm for p in parts]


def test_vernyj():
    for tr in (0.15, 0.3, 0.5):
        m, asm = sobrat_rukami_boga(trenie=tr)
        r = sudit(m, asm, 2)
        print(tr, r)
        assert r["ok"], r["why"]


def test_krivoj():
    m, asm = sobrat_rukami_boga(sdvig=(0, 9, 5), naklon=0)
    r = sudit(m, asm, 2)
    print(r)
    assert not r["ok"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_vernyj()
    test_krivoj()
