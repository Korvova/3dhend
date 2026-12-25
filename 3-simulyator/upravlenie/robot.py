"""Всё, что программа управления может делать с роботом: смотреть, читать моторы, двигать."""
import os
from multiprocessing.connection import Client


class RobotError(RuntimeError):
    pass


class Robot:
    def __init__(self, conn):
        self.conn = conn

    def _ask(self, name, **args):
        self.conn.send((name, args))
        kind, value = self.conn.recv()
        if kind == "error":
            raise RobotError(value)
        return value

    def look(self, cam):
        """Снимок камеры: T верхняя, L левая рука, R правая рука. Картинка BGR 1280x960."""
        return self._ask("look", cam=cam)

    def read(self):
        return self._ask("read")

    def move(self, target, sec=1.0, stop=None):
        return self._ask("move", target={k: float(v) for k, v in target.items()}, sec=float(sec), stop=stop)

    def wait(self, sec):
        return self._ask("wait", sec=float(sec))

    def set_limit(self, joint, share):
        return self._ask("set_limit", joint=joint, share=float(share))

    def say(self, text, **extra):
        self.conn.send(("say", dict(text=text, **extra)))
        self.conn.recv()


def connect():
    conn = Client(("127.0.0.1", int(os.environ["SIM_PORT"])), authkey=bytes.fromhex(os.environ["SIM_KEY"]))
    return Robot(conn), conn.recv()
