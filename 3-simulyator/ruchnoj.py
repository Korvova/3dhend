"""Ручной режим: управлять станцией командами, глядя только на снимки трёх камер.

Запустить станцию:   python ruchnoj.py start --seed 5 --papka C:/tmp/snimki
Дальше из другого окна (или POST на http://127.0.0.1:8766/имя с JSON):
  python ruchnoj.py chertezhi                       что за детали, куда их ставить
  python ruchnoj.py look                            три снимка в папку и показания моторов
  python ruchnoj.py smotri ruka=R x=0 y=190 z=100   навести камеру руки на место и снять
  python ruchnoj.py tochka kamera=R u=640 v=480 z=88   пиксель снимка в миллиметры на высоте z
  python ruchnoj.py hand ruka=R x=0 y=190 z=140 povorot=30 raskrytie=16
  python ruchnoj.py grip ruka=R szhat=1             сжать;  szhat=0 раскрыть
  python ruchnoj.py turn ugol=45                    python ruchnoj.py vise mm=40
  python ruchnoj.py move R.roll=-90 R.shoulder=80   любой мотор
  python ruchnoj.py konec                           закончить, судья скажет итог
"""
import argparse, json, os, pathlib, sys, tempfile, time, urllib.error, urllib.request

PORT = int(os.environ.get("RUCHNOJ_PORT", 8766))
ITOG = pathlib.Path(tempfile.gettempdir()) / f"sim-ruchnoj-{PORT}.json"


def start(argv):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from fizika.nastrojki import Oshibki
    from fizika.sudya import sudit
    from fizika.svyaz import ROOT, run_program
    from progon import postroit_mir, zadanie
    from upravlenie.plan import load_folder, make_plan
    a = argparse.ArgumentParser(description="Ручной режим")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--papka", default=str(pathlib.Path(tempfile.gettempdir()) / "sim-snimki"))
    a.add_argument("--primer", default="primery/mayatnik")
    for k, v in Oshibki().as_dict().items():
        a.add_argument(f"--{k}", type=float, default=v)
    a = a.parse_args(argv)
    papka = pathlib.Path(a.papka).resolve()
    papka.mkdir(parents=True, exist_ok=True)
    ITOG.unlink(missing_ok=True)
    parts, plan = make_plan(load_folder(ROOT / a.primer)[1])
    mir = postroit_mir(parts, plan, Oshibki.from_dict(vars(a)), a.seed)
    out = run_program(mir, dict(zadanie(parts, plan, a.obzor), papka=str(papka)), lambda s: print(s["text"], flush=True), module="upravlenie.ruchnaya")
    r = sudit(mir, [p.asm for p in parts], 2 if a.primer.rstrip("/\\").endswith("mayatnik") else None)
    r["programma"] = out
    ITOG.write_text(json.dumps(r, ensure_ascii=False, default=float), encoding="utf-8")
    print("Судья:", "СОБРАНО" if r["ok"] else f"НЕ СОБРАНО: {r['why']}")


def chislo(v):
    try:
        return float(v)
    except ValueError:
        return v


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        return print(__doc__)
    name, rest = sys.argv[1], sys.argv[2:]
    if name == "start":
        return start(rest)
    args = {k: chislo(v) for k, _, v in (x.partition("=") for x in rest)}
    if name == "move":
        sec = args.pop("sec", 1.0)
        args = dict(motory=args, sec=sec)
    if "szhat" in args:
        args["szhat"] = bool(args["szhat"])
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/{name}", json.dumps(args).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            print(json.dumps(json.loads(r.read()), ensure_ascii=False, indent=1))
    except urllib.error.HTTPError as e:
        sys.exit(json.loads(e.read()).get("oshibka", "ошибка"))
    except urllib.error.URLError:
        sys.exit("станция не запущена: сначала python ruchnoj.py start")
    if name == "konec":
        for _ in range(120):
            if ITOG.exists():
                r = json.loads(ITOG.read_text(encoding="utf-8"))
                return print("Судья:", "СОБРАНО" if r["ok"] else f"НЕ СОБРАНО: {r['why']}")
            time.sleep(0.5)


if __name__ == "__main__":
    main()
