"""Страница симулятора. Слушает только этот компьютер: http://127.0.0.1:8765"""
import asyncio, json, pathlib, shutil, socket, struct, subprocess, sys, tempfile, threading, webbrowser

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fizika.nastrojki import Oshibki  # noqa: E402
from okno.razbor import MAX_ALL, MAX_FILE, MAX_FILES, VIDY  # noqa: E402

PORT = 8765
SVOI = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}
PREDEL = dict(lyuft=(0, 6), trosik=(0.2, 6), trenie=(0.05, 1), razmer=(0, 0.5), kamera=(0, 8), kreplenie=(0, 6), prilipanie=(0, 20), sdvig=(0, 12), povorot=(0, 20), obzor=(60, 100))
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class Sostoyanie:
    folder = None            # папка с разобранной сборкой
    itog = None
    kachat = None
    proc = None
    clients = set()
    last = {}                # последний кадр каждого вида, для тех, кто открыл страницу позже
    log = []


S = Sostoyanie()


@app.middleware("http")
async def tolko_svoya_stranica(req: Request, call_next):
    if req.method != "GET" and req.headers.get("origin") not in SVOI:
        return JSONResponse({"detail": "чужая страница"}, 403)
    r = await call_next(req)
    r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self' ws://127.0.0.1:8765 ws://localhost:8765"
    r.headers["X-Content-Type-Options"] = "nosniff"
    return r


@app.get("/")
async def glavnaya():
    return FileResponse(ROOT / "okno" / "stranica.html", media_type="text/html; charset=utf-8")


@app.get("/api/nastrojki")
async def nastrojki():
    return dict(obychno=Oshibki().as_dict(), predel=PREDEL, itog=S.itog, idet=rabotaet(), log=S.log)


def rabotaet():
    return S.proc is not None and S.proc.poll() is None


async def razobrat(folder):
    """Разбор в отдельном процессе, не дольше двух минут."""
    p = await asyncio.create_subprocess_exec(sys.executable, "-m", "okno.razbor", str(folder), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        await asyncio.wait_for(p.wait(), 120)
    except asyncio.TimeoutError:
        p.kill()
        return dict(ok=False, detali=[], prichiny=["файл слишком сложный: за две минуты не разобрал"])
    f = folder / "itog.json"
    if p.returncode or not f.exists():
        return dict(ok=False, detali=[], prichiny=["файл не разобрался: возможно, он повреждён"])
    return json.loads(f.read_text(encoding="utf-8"))


async def prinyat(folder, kachat):
    itog = await razobrat(folder)
    if S.folder:
        shutil.rmtree(S.folder, ignore_errors=True)
    S.folder, S.itog, S.kachat = folder, itog, kachat
    return itog


@app.post("/api/primer")
async def primer():
    if rabotaet():
        raise HTTPException(409, "сборка уже идёт")
    folder = pathlib.Path(tempfile.mkdtemp(prefix="sim-"))
    src = ROOT / "primery" / "mayatnik"
    import trimesh
    names = {}
    for i, p in enumerate(json.loads((src / "sborka.json").read_text(encoding="utf-8"))["parts"]):
        t = trimesh.load(src / p["file"])
        t.apply_translation(p["assembled_mm"])
        t.export(str(folder / f"{i}.stl"))
        names[str(i)] = ("основание", "стойка", "маятник")[i]
    (folder / "imena.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return await prinyat(folder, 2)


@app.post("/api/fajly")
async def fajly(req: Request):
    if rabotaet():
        raise HTTPException(409, "сборка уже идёт")
    if int(req.headers.get("content-length") or MAX_ALL + 1) > MAX_ALL:
        raise HTTPException(413, f"файлы больше {MAX_ALL // 1_000_000} МБ")
    form = await req.form(max_files=MAX_FILES, max_fields=2)
    files = form.getlist("f")
    folder, names = pathlib.Path(tempfile.mkdtemp(prefix="sim-")), {}
    try:
        for i, f in enumerate(files):
            orig = pathlib.PurePath(str(getattr(f, "filename", "") or "").replace("\\", "/")).name
            ext = pathlib.PurePath(orig).suffix.lower()
            if ext not in VIDY:
                raise HTTPException(400, "беру только STL, 3MF и STEP")
            data = await f.read(MAX_FILE + 1)
            if len(data) > MAX_FILE:
                raise HTTPException(413, f"файл больше {MAX_FILE // 1_000_000} МБ")
            (folder / f"{i}{ext}").write_bytes(data)       # имя файла придумываем сами, чужое только показываем
            names[str(i)] = "".join(c for c in pathlib.PurePath(orig).stem if c.isalnum() or c in " -_.")[:40] or f"деталь {i + 1}"
        if not files:
            raise HTTPException(400, "нет файлов")
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    (folder / "imena.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return await prinyat(folder, None)


def komanda(**k):
    if rabotaet():
        try:
            S.proc.stdin.write((json.dumps(k) + "\n").encode())
            S.proc.stdin.flush()
        except OSError:
            pass


def chitat(proc, loop):
    """Поток: забирает кадры рабочего процесса и раздаёт открытым страницам."""
    def raz(msg):
        for q in list(S.clients):
            if q.qsize() < 60 or msg[:1] == b"J":      # отставшей странице кадры пропускаем, слова нет
                q.put_nowait(msg)
    while True:
        h = proc.stdout.read(5)
        if len(h) < 5:
            break
        kind, n = h[:1], struct.unpack(">I", h[1:])[0]
        data = proc.stdout.read(n)
        if kind == b"J":
            S.log.append(json.loads(data))
        else:
            S.last[kind] = data
        loop.call_soon_threadsafe(raz, kind + data)
    code = proc.wait()
    if not (S.log and "itog" in S.log[-1]):
        m = dict(text=f"Прогон оборвался (код {code})", oborvalos=True)
        S.log.append(m)
        loop.call_soon_threadsafe(raz, b"J" + json.dumps(m, ensure_ascii=False).encode())


@app.post("/api/start")
async def start(req: Request):
    if rabotaet():
        raise HTTPException(409, "сборка уже идёт")
    if not (S.itog and S.itog.get("ok")):
        raise HTTPException(400, "сначала нужна сборка, которую станция может собрать")
    d = await req.json()
    try:
        err = {k: min(max(float(d.get("err", {}).get(k, v)), PREDEL[k][0]), PREDEL[k][1]) for k, v in Oshibki().as_dict().items()}
        job = dict(err=err, seed=int(d.get("seed", 0)) % 1_000_000, speed=float(d.get("speed", 3)), kachat=S.kachat)
    except (TypeError, ValueError, AttributeError):
        raise HTTPException(400, "непонятные настройки") from None
    S.log, S.last = [], {}
    S.proc = subprocess.Popen([sys.executable, "-m", "okno.rabota", str(S.folder), json.dumps(job)], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    threading.Thread(target=chitat, args=(S.proc, asyncio.get_running_loop()), daemon=True).start()
    return dict(ok=True)


@app.post("/api/skorost")
async def skorost(req: Request):
    try:
        komanda(speed=float((await req.json())["speed"]))
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "непонятная скорость") from None
    return dict(ok=True)


@app.post("/api/stop")
async def stop():
    komanda(stop=True)
    return dict(ok=True)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    if sock.headers.get("origin") not in SVOI:
        await sock.close(1008)
        return
    await sock.accept()
    q = asyncio.Queue()
    for k, d in S.last.items():
        q.put_nowait(k + d)
    S.clients.add(q)
    try:
        while True:
            await sock.send_bytes(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        S.clients.discard(q)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with socket.socket() as t:
        if t.connect_ex(("127.0.0.1", PORT)) == 0:
            print(f"Симулятор уже запущен: http://127.0.0.1:{PORT}")
            if "--bez-okna" not in sys.argv:
                webbrowser.open(f"http://127.0.0.1:{PORT}")
            return
    print(f"Страница симулятора: http://127.0.0.1:{PORT}\nНе закрывайте это окно, пока смотрите.", flush=True)
    if "--bez-okna" not in sys.argv:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{PORT}"]).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", ws_ping_interval=None)   # свой пинг сталкивается с отправкой кадров, а связь и так местная
    finally:
        if rabotaet():
            S.proc.kill()
        if S.folder:
            shutil.rmtree(S.folder, ignore_errors=True)


if __name__ == "__main__":
    main()
