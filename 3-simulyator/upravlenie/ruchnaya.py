"""Ручной режим: человек или нейросеть сама смотрит на снимки и командует. Доступ к миру тот же, что у программы: камеры и моторы.

Запускается из ruchnoj.py отдельным процессом, слушает только 127.0.0.1. Описание команд в README.md.
"""
import json, os, pathlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2, numpy as np
from .kinematika import CAMERA, KEYS, inv, pose, rot
from .plan import Part, opening
from .robot import RobotError, connect
from .sborshchik import HOLD_A, HOLD_B, Fail, Sborshchik
from .vzglyad import find_view


class Komanda(Exception):
    """Команду нельзя выполнить, текст говорит почему."""


class Ruki:
    def __init__(self, robot, job, papka):
        CAMERA["obzor"] = job["obzor"]
        parts = [Part(p["name"], p["V"], p["F"], p["asm"], p["color"], p["order"]) for p in job["parts"]]
        self.r, self.papka, self.n = robot, papka, 0
        self.s = Sborshchik(robot, parts, job["plan"])
        self.konec = False

    def pokazaniya(self, r=None):
        """Показания моторов и где, по расчёту из них, концы щипцов."""
        r = self.s.upd(r or self.r.read())
        out = dict(motory=r["pos"], usilie=r["load"], vremya=r["time"], shchipcy={})
        for s in "LR":
            q = self.s.q(s)
            m, g = self.s.st.arms[s].mean(q["a"], q["b"])
            T = self.s.st.arms[s].tool(np.array([q[k] for k in KEYS[:5]] + [m]))
            out["shchipcy"][s] = dict(x=round(float(T[0, 3]), 1), y=round(float(T[1, 3]), 1), z=round(float(T[2, 3]), 1),
                                      povorot=round(float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), 1), naklon=round(float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))), 1))
        return out

    def look(self):
        """Три снимка в папку. Имена новые каждый раз, чтобы старые не путались."""
        self.n += 1
        out = {}
        for c in "TLR":
            f = self.papka / f"{self.n:03d}{c}.jpg"
            cv2.imencode(".jpg", self.r.look(c), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(f)
            out[c] = str(f)
        return dict(snimki=out, **self.pokazaniya())

    def move(self, motory, sec=1.0):
        bad = [k for k in motory if k not in self.s.pos]
        if bad:
            raise Komanda(f"нет моторов {', '.join(bad)}. Есть: {', '.join(self.s.pos)}")
        return self.pokazaniya(self.r.move(motory, sec))

    def hand(self, ruka, x, y, z, povorot=0.0, raskrytie=16.0, sec=1.0, prosto=False):
        """Щипцы вниз в точку x y z (мм, оси станции), губки раскрыты на raskrytie мм вдоль направления povorot."""
        if ruka not in ("L", "R"):
            raise Komanda("рука L или R")
        arm = self.s.st.arms[ruka]
        g = float(opening(raskrytie))
        q0 = self.s.q(ruka)
        near = np.array([q0[k] for k in KEYS[:5]] + [arm.mean(q0["a"], q0["b"])[0]])
        S = [q for d in (0, 180) for q in arm.solutions(pose(rot([0, 0, 1], povorot + d), [x, y, z]), g)]
        if not S:
            raise Komanda("рука не достаёт туда щипцами прямо вниз: попробуйте другую высоту или поворот")
        q = min(S, key=lambda v: np.abs(v[3:] - near[3:]).max() + abs(v[1] - near[1]))
        cel = {**dict(zip(KEYS[:5], q[:5])), **arm.jaws(q[5], g)}
        if self.zazhato(ruka):                  # деталь в губках: держать, а не раскрывать
            cel.update(a=arm.jaws(q[5], self.derzhim[ruka])["a"], b=arm.jaws(q[5], 0.2)["b"] - 14)
        zazor = self.s.gap(ruka, {**q0, **cel})
        self.r.move({f"{ruka}.{k}": float(v) for k, v in cel.items()}, sec) if prosto or self.zazhato(ruka) else self.s.travel(ruka, cel, sec)
        return dict(zazor_mm=round(zazor, 1), **self.pokazaniya())

    def smotri(self, ruka, x, y, z, razmer=60.0, vid=0):
        """Поставить камеру руки так, чтобы место x y z (мм) размером razmer мм попало в кадр. vid=1, 2, 3: другие ракурсы."""
        if ruka not in ("L", "R"):
            raise Komanda("рука L или R")
        h = razmer / 2
        box = np.array([[x + a * h, y + b * h, z + c * h] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        o = "L" if ruka == "R" else "R"
        qs = find_view(self.s.st, ruka, box, self.s.pos, near=(max(115.0, razmer * 1.3), razmer * 1.3 + 160), other_pts=self.s.st.guard[o].points(self.s.q(o))[0], count=int(vid) + 1, min_gap=8, spread=True)
        if not qs:
            raise Komanda("этой рукой туда не заглянуть")
        self.s.travel(ruka, qs[min(int(vid), len(qs) - 1)])
        return self.look()

    def tochka(self, kamera, u, v, z):
        """Пиксель u v последнего снимка -> место x y на высоте z мм. Считает по своей калибровке, не по правде мира."""
        if kamera not in ("T", "L", "R"):
            raise Komanda("камера T, L или R")
        K, C = self.s.st.K[kamera], self.s.st.camera(kamera, self.s.pos)
        d = C[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if abs(d[2]) < 0.05 or (t := (z - C[2, 3]) / d[2]) <= 0:
            raise Komanda("этот луч не встречает такую высоту")
        return dict(x=round(float(C[0, 3] + t * d[0]), 1), y=round(float(C[1, 3] + t * d[1]), 1), z=z)

    derzhim = {}

    def zazhato(self, ruka):
        return ruka in self.derzhim

    def grip(self, ruka, szhat=True, raskrytie=16.0):
        """Сжать губки с силой 3,7 Н или раскрыть на raskrytie мм. Есть ли деталь, видно по мотору b и раскрытию."""
        if ruka not in ("L", "R"):
            raise Komanda("рука L или R")
        arm, q = self.s.st.arms[ruka], self.s.q(ruka)
        m, g = arm.mean(q["a"], q["b"])
        if szhat:
            self.r.set_limit(f"{ruka}.a", HOLD_A)
            self.r.set_limit(f"{ruka}.b", HOLD_B)
            j = arm.jaws(m, 0.2)
            r = self.r.move({f"{ruka}.a": q["a"], f"{ruka}.b": j["b"] - 14}, 1.0)
            self.derzhim = {**self.derzhim, ruka: float(g)}
        else:
            for k in "ab":
                self.r.set_limit(f"{ruka}.{k}", 0.75)
            self.derzhim = {k: v for k, v in self.derzhim.items() if k != ruka}
            r = self.r.move({f"{ruka}.{k}": v for k, v in arm.jaws(m, float(opening(raskrytie))).items()}, 0.8)
        out = self.pokazaniya(r)
        out["raskrytie_grad"] = round(arm.mean(self.s.pos[f"{ruka}.a"], self.s.pos[f"{ruka}.b"])[1], 2)
        return out

    def turn(self, ugol):
        return self.move({"turn": ugol}, 1.0)

    def vise(self, mm):
        """Раскрыть или сжать тиски до mm между губками."""
        return self.move({"vise": mm / 2}, 1.5)

    def wait(self, sec=0.5):
        return self.pokazaniya(self.r.wait(sec))

    def kalibrovka(self):
        """Посмотреть на метки и уточнить, где камеры, пластина и нули моторов."""
        self.s.calibrate()
        return dict(plastina=[dict(name=p.name, x=round(float(T[0, 3]), 1), y=round(float(T[1, 3]), 1), povorot=round(float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), 1))
                              for p, T in zip(self.s.parts, self.s.plate)], **self.pokazaniya())

    def chertezhi(self):
        """Что известно с самого начала: детали, как их задумал положить слайсер, как они стоят в сборке."""
        return dict(detali=[dict(name=p.name, razmer_mm=[round(float(x), 1) for x in p.mesh.extents], v_sborke_mm=[round(float(x), 2) for x in p.asm[:3, 3]],
                                 slajser=[round(float(x), 1) for x in np.array(s["plate"])[:3, 3]], hvat_mm=[round(float(x), 1) for x in np.array(s["grip"])[:3, 3]], hvat_tolshchina=round(float(s["w"]), 1),
                                 hvat_povorot=round(float(np.degrees(np.arctan2(s["grip"][1][0], s["grip"][0][0]))), 1))
                            for p, s in zip(self.s.parts, self.s.steps)], platforma=dict(x=0, y=-110, z=74), tiski=self.s.plan["vise"])

    def konec_(self):
        self.konec = True
        return dict(text="Готово, дальше смотрит судья")


KOMANDY = dict(look="look", read="pokazaniya", move="move", hand="hand", smotri="smotri", tochka="tochka", grip="grip", turn="turn", vise="vise", wait="wait", kalibrovka="kalibrovka", chertezhi="chertezhi", konec="konec_")


def main():
    robot, job = connect()
    ruki = Ruki(robot, job, pathlib.Path(job["papka"]))

    class H(BaseHTTPRequestHandler):
        def otvet(self, code, d):
            b = json.dumps(d, ensure_ascii=False, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            # страницы из браузера сюда не пускаем: они всегда шлют Origin
            if self.headers.get("Origin") or self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.otvet(403, dict(oshibka="только с этого компьютера"))
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 100_000:
                    raise Komanda("слишком длинная команда")
                args = json.loads(self.rfile.read(n) or b"{}")
                name = self.path.strip("/")
                if name not in KOMANDY:
                    raise Komanda(f"нет команды {name}. Есть: {', '.join(KOMANDY)}")
                self.otvet(200, getattr(ruki, KOMANDY[name])(**args))
            except (Komanda, Fail, RobotError, TypeError, ValueError, KeyError) as e:
                self.otvet(400, dict(oshibka=str(e) or type(e).__name__))

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", int(os.environ.get("RUCHNOJ_PORT", 8766))), H)
    robot.say("Ручной режим готов")
    while not ruki.konec:
        srv.handle_request()
    srv.server_close()
    robot.conn.send(("done", dict(ok=True, why="", stat={}, sec=0)))


if __name__ == "__main__":
    main()
