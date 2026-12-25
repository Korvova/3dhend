"""Серия прогонов без окна: сколько раз из скольких собралось и где ломается.

python seriya.py --seeds 0-19 --imya obychnyj --potokov 3 [--lyuft 2 ...]
Каждый прогон дописывает строку в dannye/progony.jsonl, уже посчитанные пропускаются. Итог: python seriya.py --itog
"""
import argparse, json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fizika.nastrojki import Oshibki

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "dannye" / "progony.jsonl"

ODIN = """
import json, sys
from progon import *
a = json.loads(sys.argv[1])
_, parts = load_folder(ROOT / a["primer"])
parts, plan = make_plan(parts)
log = []
r, mir = progon(parts, plan, Oshibki.from_dict(a["err"]), a["seed"], 2 if a["primer"].endswith("mayatnik") else None, on_say=lambda s: log.append(s["text"]))
r["log"] = log
print("ITOG" + json.dumps(r, ensure_ascii=True))
"""


def read():
    return [json.loads(x) for x in FILE.read_text(encoding="utf-8").splitlines()] if FILE.exists() else []


def etap(r):
    """На каком шаге сломалось: по последним словам программы и по судье."""
    log = r.get("log", [])
    last = [int(m[1]) for t in log if (m := re.match(r"Деталь (\d+) из", t))]
    why = r["programma"].get("why") or r["sudya"]["why"]
    return f"деталь {last[-1] if last else 0}: {re.sub('[0-9]+[.,][0-9]+', '#', why)}"


def itog():
    groups = {}
    for r in read():
        groups.setdefault(r["imya"], []).append(r)
    for name, rs in groups.items():
        good = sum(r["ok"] for r in rs)
        lie = sum(bool(r["programma"].get("ok")) and not r["ok"] for r in rs)
        miss = sum(not r["programma"].get("ok") and r["ok"] for r in rs)
        print(f"{name}: собрано {good} из {len(rs)}; программа думала, что собрала, а судья не согласен: {lie}; собрала, но сама не поняла: {miss}; в среднем {sum(r['mir_sec'] for r in rs) / len(rs):.0f} с в мире")
        for r in rs:
            if not r["ok"]:
                print(f"    случай {r['seed']}: {etap(r)} | судья: {r['sudya']['why']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", default="0-19")
    a.add_argument("--imya", default="обычный")
    a.add_argument("--potokov", type=int, default=3)
    a.add_argument("--primer", default="primery/mayatnik")
    a.add_argument("--itog", action="store_true")
    base = Oshibki().as_dict()
    for k, v in base.items():
        a.add_argument(f"--{k}", type=float, default=v)
    a = a.parse_args()
    if a.itog:
        return itog()
    lo, _, hi = a.seeds.partition("-")
    done = {(r["imya"], r["seed"]) for r in read()}
    todo = [s for s in range(int(lo), int(hi or lo) + 1) if (a.imya, s) not in done]
    err = {k: getattr(a, k) for k in base}

    def one(seed):
        t = time.time()
        job = json.dumps(dict(seed=seed, err=err, primer=a.primer))
        try:
            p = subprocess.run([sys.executable, "-c", ODIN, job], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=1500)
            line = next((x for x in p.stdout.splitlines() if x.startswith("ITOG")), None)
            tail = p.stderr[-600:]
        except subprocess.TimeoutExpired:
            line, tail = None, "дольше 25 минут"
        r = json.loads(line[4:]) if line else dict(seed=seed, ok=False, sudya=dict(why="прогон упал: " + tail), programma=dict(ok=False, why="прогон упал"), mir_sec=0)
        r.update(imya=a.imya, err=err)
        with FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(a.imya, seed, "СОБРАНО" if r["ok"] else "НЕТ: " + etap(r) + " | " + r["sudya"]["why"], f"{time.time() - t:.0f} с", flush=True)

    with ThreadPoolExecutor(a.potokov) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
