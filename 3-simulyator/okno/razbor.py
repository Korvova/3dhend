"""Разбор файлов пользователя. Всегда отдельный процесс с пределом времени: файл чужой, он может быть битым или вредным.

python -m okno.razbor ПАПКА : в папке лежат 0.stl, 1.step ... (имена придумывает сервер) и imena.json.
Пишет туда же itog.json (план или причины отказа) и detali.npz (сетки).
"""
import json, pathlib, sys, zipfile
import numpy as np, trimesh

VIDY = {".stl", ".3mf", ".step", ".stp"}
MAX_FILE, MAX_ALL, MAX_FILES = 25_000_000, 60_000_000, 8
MAX_TRI = 150_000
COLORS = ["#ff6a13", "#2f80ed", "#27ae60", "#eb5757", "#9b51e0", "#f2c94c", "#56ccf2", "#bb6bd9"]


class Otkaz(Exception):
    """Понятная человеку причина."""


def _3mf(path):
    with zipfile.ZipFile(path) as z:
        info = z.infolist()
        if len(info) > 300 or sum(i.file_size for i in info) > 300_000_000:
            raise Otkaz("файл 3MF подозрительно большой внутри")
        for i in info:
            if i.filename.lower().endswith((".model", ".rels", ".xml")):
                with z.open(i) as f:
                    if b"<!DOCTYPE" in (head := f.read(4096)) or b"<!ENTITY" in head:
                        raise Otkaz("в файле 3MF лишние команды, такой не беру")
    s = trimesh.load(path, file_type="3mf", force="scene")
    return [g for g in s.dump() if isinstance(g, trimesh.Trimesh)]


def _step(path):
    from build123d import import_step
    out = []
    for s in import_step(str(path)).solids():
        v, f = s.tessellate(0.03, 0.15)
        out.append(trimesh.Trimesh([[p.X, p.Y, p.Z] for p in v], f, process=True))
    return out


def prochitat(folder):
    """Все тела изо всех файлов, каждое на своём месте в сборке."""
    names = json.loads((folder / "imena.json").read_text(encoding="utf-8"))
    out = []
    for p in sorted(folder.iterdir()):
        ext = p.suffix.lower()
        if ext not in VIDY:
            continue
        name = names.get(p.stem, p.stem)
        try:
            if ext == ".stl":
                got = [trimesh.load(p, file_type="stl", force="mesh")]
            elif ext == ".3mf":
                got = _3mf(p)
            else:
                got = _step(p)
        except Otkaz:
            raise
        except Exception as e:
            raise Otkaz(f"«{name}» не читается ({type(e).__name__}), проверьте файл") from e
        if not got:
            raise Otkaz(f"в «{name}» нет ни одного тела")
        for k, t in enumerate(got):
            t.merge_vertices()
            if len(t.faces) > MAX_TRI:
                raise Otkaz(f"«{name}»: слишком мелкая сетка, {len(t.faces)} треугольников (нужно не больше {MAX_TRI})")
            if not len(t.faces) or not np.isfinite(t.vertices).all():
                raise Otkaz(f"«{name}»: пустая или испорченная сетка")
            if np.abs(t.vertices).max() > 5000:
                raise Otkaz(f"«{name}»: размеры в метрах? Нужны миллиметры")
            out.append((name if len(got) == 1 else f"{name}, тело {k + 1}", t))
        if len(out) > 8:
            raise Otkaz("в сборке больше 8 деталей, симулятор берёт до 8")
    return out


def poryadok(meshes):
    """В каком порядке собирать: деталь, которая накрывает другую сверху, ставится позже."""
    from upravlenie.plan import move, solid
    from upravlenie.kinematika import pose
    M = [solid(t.vertices, t.faces) for t in meshes]
    n = len(M)
    after = {i: set() for i in range(n)}                 # after[j]: кто должен стоять раньше j
    for i in range(n):
        for j in range(n):
            if i != j and any((move(M[i], pose(None, [0, 0, up])) ^ M[j]).volume() > 1.0 for up in (1, 3, 6, 10, 16, 24, 34, 46, 60, 80)):
                after[j].add(i)
    order, left = [], set(range(n))
    while left:
        free = [i for i in left if not (after[i] & left)] or list(left)
        k = min(free, key=lambda i: (round(float(meshes[i].bounds[0, 2]), 1), -meshes[i].area))
        order.append(k)
        left.remove(k)
    return order


def razobrat(folder):
    from upravlenie.kinematika import pose
    from upravlenie.plan import CannotError, Part, make_plan
    folder = pathlib.Path(folder)
    try:
        got = prochitat(folder)
        meshes = [t for _, t in got]
        lo = np.min([t.bounds[0] for t in meshes], 0)
        order = poryadok(meshes)
        c = np.r_[meshes[order[0]].bounds.mean(0)[:2], lo[2]]
        parts, arr = [], {}
        for n, k in enumerate(order):
            t = meshes[k]
            o = np.r_[t.bounds.mean(0)[:2], t.bounds[0, 2]]       # каждая печатается так, как стоит в сборке
            V = np.asarray(t.vertices) - o
            parts.append(Part(got[k][0], V, np.asarray(t.faces), pose(None, o - c), COLORS[n], n))
            arr[f"v{n}"], arr[f"f{n}"] = V, np.asarray(t.faces)
        ot = [dict(name=p.name, mm=[round(float(x), 1) for x in p.mesh.extents], g=round(float(p.grams), 1), color=p.color, asm=p.asm.tolist()) for p in parts]
        np.savez(folder / "detali.npz", **arr)
        try:
            parts, plan = make_plan(parts)
            return dict(ok=True, detali=ot, plan=plan)
        except CannotError as e:
            return dict(ok=False, detali=ot, prichiny=list(e.args[0]))
    except Otkaz as e:
        return dict(ok=False, detali=[], prichiny=[str(e)])


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    r = razobrat(folder)
    (folder / "itog.json").write_text(json.dumps(r, ensure_ascii=False, default=float), encoding="utf-8")
