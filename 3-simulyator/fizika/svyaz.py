"""Стена между миром и программой управления.

Программа управления работает отдельным процессом. Через эту щель проходят только команды из RAZRESHENO
и ответы на них: снимок камеры, показания моторов. Правду о деталях отсюда получить нельзя.
"""
import os, secrets, subprocess, sys, pathlib
from multiprocessing.connection import Listener

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAZRESHENO = {"look", "read", "move", "wait", "set_limit"}


def serve(mir, conn, on_say=None, stop=lambda: False):
    """Отвечать на команды, пока программа не закончит. Возвращает её последнее сообщение."""
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, ConnectionError, OSError):
            return dict(ok=False, why="программа управления остановилась")
        if name == "done":
            return args
        if stop():
            conn.send(("error", "остановлено человеком"))
            continue
        if name == "say":
            if on_say:
                on_say(args)
            conn.send(("ok", None))
        elif name in RAZRESHENO:
            try:
                conn.send(("ok", getattr(mir, name)(**args)))
            except (KeyError, TypeError, ValueError) as e:
                conn.send(("error", f"плохая команда {name}: {type(e).__name__}"))
        else:
            conn.send(("error", f"команды {name} нет"))


def run_program(mir, job, on_say=None, stop=lambda: False, module="upravlenie.glavnaya"):
    """Запустить программу управления отдельным процессом и обслуживать её до конца."""
    key = secrets.token_bytes(16)
    with Listener(("127.0.0.1", 0), authkey=key) as srv:
        env = dict(os.environ, SIM_PORT=str(srv.address[1]), SIM_KEY=key.hex(), PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="2", NUMBA_NUM_THREADS="2")
        child = subprocess.Popen([sys.executable, "-m", module], cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        try:
            with srv.accept() as conn:
                conn.send(job)
                return serve(mir, conn, on_say, stop)
        finally:
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
