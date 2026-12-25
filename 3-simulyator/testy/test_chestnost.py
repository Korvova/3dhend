"""Проверка честности: программа управления не может узнать правду о мире. Падает, если кто-то сделал лазейку."""
import ast, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NELZYA = {"mujoco", "fizika", "progon", "seriya", "server", "gc", "ctypes", "psutil", "importlib", "pickle"}


def _imports(path):
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            yield from (a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            assert n.level < 2, f"{path.name}: импорт выше своей папки"
            if n.level == 0:
                yield n.module.split(".")[0]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            assert n.func.id not in ("eval", "exec", "__import__"), f"{path.name}: {n.func.id} запрещён"


def test_net_zapretnyh_importov():
    files = sorted((ROOT / "upravlenie").glob("*.py"))
    assert len(files) > 5
    for f in files:
        bad = set(_imports(f)) & NELZYA
        assert not bad, f"{f.name} берёт {bad}"


def test_v_processe_net_simulyatora():
    code = "import sys, upravlenie.glavnaya as g; bad=[m for m in sys.modules if m.split('.')[0] in ('mujoco','fizika','progon','seriya','server')]; print(bad); sys.exit(bool(bad))"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_cherez_shchel_tolko_razreshennoe():
    from fizika.svyaz import RAZRESHENO, serve

    assert RAZRESHENO == {"look", "read", "move", "wait", "set_limit"}

    class Mir:
        def __getattr__(self, n):
            raise AssertionError(f"дошло до мира: {n}")

    class Conn:
        def __init__(self, q):
            self.q, self.out = q, []

        def recv(self):
            return self.q.pop(0)

        def send(self, x):
            self.out.append(x)

    c = Conn([(n, {}) for n in ("part_pose", "render", "d", "m", "parts", "__dict__", "err", "zero", "builder")] + [("done", 1)])
    serve(Mir(), c)
    assert all(k == "error" for k, _ in c.out) and len(c.out) == 9


def test_v_zadanii_net_pravdy():
    """В задании только чертежи и раскладка слайсера: от случайного сдвига деталей оно не зависит."""
    from progon import zadanie
    from upravlenie.plan import load_folder, make_plan

    parts, plan = make_plan(load_folder(ROOT / "primery" / "mayatnik")[1])
    job = zadanie(parts, plan, 74.0)
    assert set(job) == {"plan", "parts", "obzor"}
    assert set(plan) == {"arm", "vise", "steps", "notes"}
    assert all(set(p) == {"name", "V", "F", "asm", "color", "order"} for p in job["parts"])


def test_pokazaniya_bez_pravdy():
    from fizika.mir import Mir
    from fizika.nastrojki import Oshibki
    from progon import postroit_mir
    from upravlenie.plan import load_folder, make_plan

    parts, plan = make_plan(load_folder(ROOT / "primery" / "mayatnik")[1])
    m = postroit_mir(parts, plan, Oshibki(), 3)
    r = m.read()
    assert isinstance(m, Mir) and set(r) == {"pos", "load", "time"} and len(r["pos"]) == len(r["load"]) == 16
    assert m.look("T").shape == (960, 1280, 3)
    m.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("прошёл", n)
