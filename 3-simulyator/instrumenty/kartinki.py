"""Снять картинки для README во время обычного прогона: python instrumenty/kartinki.py [случай]"""
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from progon import load_folder, make_plan, progon  # noqa: E402

OUT = ROOT / "kartinki"


def save(name, img):
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(OUT / f"{name}.jpg")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parts, plan = make_plan(load_folder(ROOT / "primery" / "mayatnik")[1])
    box, seen = {}, set()

    def snap(names):
        m = box["mir"]
        for n, cam in names.items():
            if n not in seen:
                seen.add(n)
                save(n, m.render("obzor", 1280, 960)[:, :, ::-1] if cam == "obzor" else m.look(cam))

    def say(s):
        t = s["text"]
        print(t, flush=True)
        if t.startswith("Деталь 1"):
            snap({"pechat-gotova": "obzor"})
        if "2-stojka»: сдвиг" in t:
            snap({"ruka-smotrit-na-plastinu": "R"})
        if "3-mayatnik» висит" in t:
            snap({"obzor": "obzor", "levaya-kamera": "L", "verhnyaya-kamera": "T"})
        if "3-mayatnik»: " in t and "на месте" in t:
            snap({"posle-sborki": "L"})

    r, mir = progon(parts, plan, seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0, kachat=2, on_say=say, on_mir=lambda m: box.update(mir=m))
    save("itog", mir.render("obzor", 1280, 960)[:, :, ::-1])
    print("Судья:", r["sudya"])


if __name__ == "__main__":
    main()
