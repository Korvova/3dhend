"""Один прогон без окна: напечатать, собрать только по камерам, дать судье проверить.

python progon.py [номер_случая] [--lyuft 1 --kamera 1 --trenie 0.3 ...]     папка с примером: --primer primery/mayatnik
"""
import argparse, os, sys, time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from fizika.mir import Mir  # noqa: E402
from fizika.nastrojki import Oshibki  # noqa: E402
from fizika.sudya import sudit  # noqa: E402
from fizika.svyaz import ROOT, run_program  # noqa: E402
from upravlenie.kinematika import pose, rot  # noqa: E402
from upravlenie.plan import load_folder, make_plan  # noqa: E402


def postroit_mir(parts, plan, err, seed):
    """Мир, где детали лежат не точно там, где в слайсере: случайный сдвиг и поворот."""
    rng = np.random.default_rng([seed, 0])
    world = []
    for p, s in zip(parts, plan["steps"]):
        T = np.array(s["plate"])
        R = rot([0, 0, 1], rng.uniform(-1, 1) * err.povorot) @ T[:3, :3]
        world.append(dict(name=p.name, mesh=p.mesh, color=p.color, pose=pose(R, T[:3, 3] + [rng.uniform(-1, 1) * err.sdvig, rng.uniform(-1, 1) * err.sdvig, 0])))
    return Mir(world, err, seed)


def zadanie(parts, plan, obzor):
    """Всё, что получает программа управления в начале: чертежи деталей, сборка, раскладка слайсера, паспорт камеры."""
    return dict(plan=plan, obzor=obzor, parts=[dict(name=p.name, V=np.asarray(p.mesh.vertices), F=np.asarray(p.mesh.faces), asm=p.asm, color=p.color, order=p.order) for p in parts])


def progon(parts, plan, err=None, seed=0, kachat=None, on_say=None, on_mir=None, stop=lambda: False):
    err = err or Oshibki()
    t0 = time.time()
    mir = postroit_mir(parts, plan, err, seed)
    if on_mir:
        on_mir(mir)
    out = run_program(mir, zadanie(parts, plan, err.obzor), on_say, stop)
    mir_sec = mir.d.time
    sud = sudit(mir, [p.asm for p in parts], kachat)
    return dict(seed=seed, ok=sud["ok"], sudya=sud, programma=out, mir_sec=round(mir_sec, 1), sec=round(time.time() - t0, 1)), mir


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description="Прогон без окна")
    a.add_argument("seed", nargs="?", type=int, default=0)
    a.add_argument("--primer", default="primery/mayatnik")
    for k, v in Oshibki().as_dict().items():
        a.add_argument(f"--{k}", type=float, default=v)
    a = a.parse_args()
    _, parts = load_folder(ROOT / a.primer)
    parts, plan = make_plan(parts)
    kachat = 2 if a.primer.rstrip("/\\").endswith("mayatnik") else None
    r, mir = progon(parts, plan, Oshibki.from_dict(vars(a)), a.seed, kachat, on_say=lambda s: print(s["text"], flush=True))
    print("\nСудья:", "СОБРАНО" if r["ok"] else f"НЕ СОБРАНО: {r['sudya']['why']}")
    for d in r["sudya"]["detali"]:
        print(f"  {d['name']}: мимо {d['mm']:.2f} мм, наклон {d['grad']:.1f}°")
    if "kachanie" in r["sudya"]:
        k = r["sudya"]["kachanie"]
        print(f"  качнулся {k['kachaniy']:.0f} раз, размах от {k['razmah'][0]:.0f}° до {k['razmah'][1]:.0f}°")
    print(f"Время в мире {r['mir_sec']:.0f} с, считалось {r['sec']:.0f} с")
    mir.close()


if __name__ == "__main__":
    main()
