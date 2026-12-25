"""Вход программы управления: отдельный процесс. Получает чертежи и план, дальше видит только камеры и моторы."""
import traceback
import numpy as np
from .kinematika import CAMERA
from .plan import Part
from .robot import RobotError, connect
from .sborshchik import Sborshchik


def main():
    robot, job = connect()
    CAMERA["obzor"] = job["obzor"]
    try:
        parts = [Part(p["name"], p["V"], p["F"], p["asm"], p["color"], p["order"]) for p in job["parts"]]
        out = Sborshchik(robot, parts, job["plan"]).run()
    except RobotError as e:
        out = dict(ok=False, why=str(e), stat={}, sec=0)
    except (ArithmeticError, LookupError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as e:
        out = dict(ok=False, why=f"ошибка в программе: {type(e).__name__}: {e}", stat={}, sec=0, slom=traceback.format_exc(limit=-3))
    robot.conn.send(("done", out))


if __name__ == "__main__":
    main()
