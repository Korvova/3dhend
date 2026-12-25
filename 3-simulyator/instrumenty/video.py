"""Снять на видео настоящий прогон: python instrumenty/video.py случай папка [скорость]

Слева общий вид (только для зрителя). Справа последние снимки, которые программа управления получила на самом деле.
Нужен ffmpeg.
"""
import json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2, mujoco, numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from progon import load_folder, make_plan, progon  # noqa: E402

FPS, MW, MH, PW, PH = 25, 1280, 960, 426, 320
FONT = {s: ImageFont.truetype("arial.ttf", s) for s in (18, 30)}
NAMES = dict(T="Верхняя камера", L="Камера левой руки", R="Камера правой руки")


def label(img, xy, text, size):
    x, y, w, h = xy
    box = Image.fromarray(img[y:y + h, x:x + w])
    ImageDraw.Draw(box).text((10, h // 2), text, font=FONT[size], fill=(255, 255, 255), anchor="lm")
    img[y:y + h, x:x + w] = np.array(box)


class Film:
    def __init__(self, out, speed):
        self.speed, self.text, self.fresh, self.judge = speed, "", {}, False
        self.snap = {c: np.full((PH, PW, 3), 40, np.uint8) for c in "TLR"}
        self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{MW + PW}x{MH}", "-r", str(FPS), "-i", "-",
                                    "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        self.n = 0

    def camera(self):
        c = mujoco.MjvCamera()
        c.lookat[:] = (0, -0.10, 0.125) if self.judge else (0, -0.03, 0.14)
        c.distance, c.azimuth, c.elevation = (0.30, 125, -18) if self.judge else (0.55, 118, -26)
        return c

    def frame(self, mir):
        self.r.update_scene(mir.d, self.camera(), mir.opt)
        img = np.full((MH, MW + PW, 3), 20, np.uint8)
        img[:, :MW] = self.r.render()
        for k, c in enumerate("TLR"):
            y = k * PH
            img[y:y + PH, MW:] = self.snap[c]
            if self.n - self.fresh.get(c, -99) < 8:
                cv2.rectangle(img, (MW + 2, y + 2), (MW + PW - 3, y + PH - 3), (60, 220, 90), 5)
            img[y + PH - 28:y + PH, MW:] //= 3
            label(img, (MW, y + PH - 28, PW, 28), NAMES[c], 18)
        img[MH - 56:, :MW] //= 3
        label(img, (0, MH - 56, MW, 56), self.text[:80], 30)
        img[:40, :230] //= 3
        label(img, (0, 0, 230, 40), "обычная скорость" if self.now == 1 else f"ускорено в {self.now} раз", 18)
        self.ff.stdin.write(img.tobytes())
        self.n += 1

    def start(self, mir):
        self.mir, self.r, self.now = mir, mujoco.Renderer(mir.m, MH, MW), self.speed
        look = mir.look

        def seen(cam):
            p = look(cam)
            self.snap[cam], self.fresh[cam] = cv2.resize(p[:, :, ::-1], (PW, PH), interpolation=cv2.INTER_AREA), self.n
            return p
        mir.look = seen
        for i in range(len(mir.parts)):
            mir.show_printed(i, 0)
        for i, p in enumerate(mir.parts):
            self.text = f"Печать детали {i + 1} из {len(mir.parts)} (показ)"
            for f in range(40):
                mir.show_printed(i, f / 39)
                self.frame(mir)
        mir.frame_dt, mir._next, mir.on_step = self.speed / FPS, mir.d.time, self.frame

    def say(self, s):
        self.text = s["text"]
        print(s["text"], flush=True)

    def finish(self):
        self.ff.stdin.close()
        self.ff.wait()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    seed, out = int(sys.argv[1]), pathlib.Path(sys.argv[2])
    film = Film(out / f"sborka-{seed}.mp4", int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    import progon as P
    sudit = P.sudit

    def judge(mir, *a):
        film.judge, film.now, mir.frame_dt, mir._next = True, 1, 1 / FPS, mir.d.time
        film.text = "Судья толкает маятник"
        return sudit(mir, *a)
    P.sudit = judge
    parts, plan = make_plan(load_folder(ROOT / "primery" / "mayatnik")[1])
    r, mir = progon(parts, plan, seed=seed, kachat=2, on_say=film.say, on_mir=film.start)
    film.text = f"Судья: собрано, качнулся {r['sudya']['kachanie']['kachaniy']:.0f} раза" if r["ok"] else "Судья: не собрано"
    for _ in range(50):
        film.frame(mir)
    film.finish()
    print(json.dumps(r, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
