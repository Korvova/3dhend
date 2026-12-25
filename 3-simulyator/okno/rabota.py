"""Рабочий процесс показа: мир, программа управления, судья. Картинки и слова отдаёт серверу через stdout, команды берёт из stdin.

Кадр сообщения: 1 байт вид, 4 байта длина, данные. Виды: O общий вид, T L R камеры, J текст (json).
"""
import json, os, pathlib, struct, sys, threading, time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fizika.nastrojki import Oshibki  # noqa: E402
from progon import progon  # noqa: E402
from upravlenie.plan import Part  # noqa: E402

OUT = os.fdopen(os.dup(1), "wb")            # кадры идут сюда, а любой чужой print, даже из дочернего процесса, в stderr
os.dup2(2, 1)


class Okno:
    def __init__(self, speed):
        self.speed, self.stop = speed, False
        self.lock = threading.Lock()
        self.wall, self.sim = time.time(), 0.0
        self.next = dict(O=0.0, T=0.0, L=0.0, R=0.0)
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in sys.stdin:
            try:
                c = json.loads(line)
                if "speed" in c:
                    self.speed = min(max(float(c["speed"]), 0.25), 50.0)
                if c.get("stop"):
                    self.stop = True
            except (ValueError, TypeError):
                continue
        self.stop = True                   # сервер закрылся

    def send(self, kind, data):
        with self.lock:
            OUT.write(kind.encode() + struct.pack(">I", len(data)) + data)
            OUT.flush()

    def say(self, **k):
        self.send("J", json.dumps(k, ensure_ascii=False, default=float).encode())

    def img(self, kind, bgr, q=80):
        self.send(kind, cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())

    def step(self, mir):
        """Раз в кадр мира: придержать время под выбранную скорость и показать, что пора."""
        now = time.time()
        d = (mir.d.time - self.sim) / self.speed - (now - self.wall)
        if d > 0:
            time.sleep(min(d, 0.2))
        if d > 0.3 or d < -0.3:
            self.wall, self.sim = time.time(), mir.d.time
        now = time.time()
        for cam, every, w, h in (("O", 0.12, 960, 720), ("T", 0.9, 480, 360), ("L", 0.6, 480, 360), ("R", 0.6, 480, 360)):
            if now >= self.next[cam]:
                self.img(cam, mir.render("obzor" if cam == "O" else cam, w, h)[:, :, ::-1])
                self.next[cam] = time.time() + every


def main():
    folder, job = pathlib.Path(sys.argv[1]), json.loads(sys.argv[2])
    itog = json.loads((folder / "itog.json").read_text(encoding="utf-8"))
    with np.load(folder / "detali.npz") as z:
        parts = [Part(d["name"], z[f"v{i}"], z[f"f{i}"], np.array(d["asm"]), d["color"], i) for i, d in enumerate(itog["detali"])]
    okno = Okno(float(job.get("speed", 3)))

    def pechat(mir):
        """Показ печати: слои растут, потом детали остаются лежать на пластине. Сама печать не считается, только рисуется."""
        n = len(parts)
        okno.say(text="Печатаю: слои растут на пластине (показ, сама печать не считается)", stage=-1)
        for i in range(n):
            mir.show_printed(i, 0)
        for k in range(45):
            for i in range(n):
                mir.show_printed(i, (k + 1) / 45)
            okno.img("O", mir.render("obzor", 960, 720)[:, :, ::-1])
            time.sleep(0.25 / okno.speed)
            if okno.stop:
                break
        for i in range(n):
            mir.show_printed(i, 1)
        okno.wall, okno.sim = time.time(), mir.d.time
        mir.on_step = okno.step

    okno.say(text="Готовлю станцию и физику")
    r, mir = progon(parts, itog["plan"], Oshibki.from_dict(job.get("err")), int(job.get("seed", 0)), job.get("kachat"),
                    on_say=lambda s: okno.say(text=s["text"], stage=s.get("stage")), on_mir=pechat, stop=lambda: okno.stop)
    okno.img("O", mir.render("obzor", 960, 720)[:, :, ::-1])
    okno.say(itog=r, stopped=okno.stop)


if __name__ == "__main__":
    main()
