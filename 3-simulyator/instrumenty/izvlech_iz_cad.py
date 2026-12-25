"""Чертёж станции -> dannye/stanciya.npz + stanciya.json.

Вход: файл, который программа чертежа пишет с ключом --built (сетки, места, оси суставов, массы).
Запуск: python instrumenty/izvlech_iz_cad.py built.json
Все размеры в мм, сетки уже стоят на своих местах в общей системе координат станции.
"""
import base64, json, pathlib, sys
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "dannye"

# что не видно снаружи и ни на что не влияет: электроника под крышкой, пружинки, детали образца
SKIP = ("toy_box", "lids", "terminal", "computer", "servo_boards", "converter", "relays", "shoulder_spring", "shuttle",
        "side.spring_", "idlers", "drum_tops", "cam_spacers", "top_spacers",
        "arm_chain")          # цепь меняет форму вместе с рукой, её рисует и считает fizika/stanciya.py
ARM_LINK = {
    "slide": ("foot", "slide_block", "slide_servo", "slide_wheel", "post", "yaw_servo", "yaw_bearings", "yaw_ring", "chain_shelf"),
    "yaw": ("turret_base", "turret", "shoulder_servo", "shoulder_bearings", "shoulder_pinion"),
    "shoulder": ("pod", "shoulder_axle", "shoulder_collar", "shoulder_gear", "roll_servo", "drum_servos", "tube_bearings", "drums", "roll_wheel", "cable_pad"),
    "roll": ("tube", "tube_wheel", "cam_clip", "cam_cap", "hand_camera", "wrist_base", "pitch_pin"),
    "pitch": ("wrist_link", "jaw_pin"),
    "jaw_a": ("jaws[0]",), "jaw_b": ("jaws[1]",),
}
TABLE_LINK = {"turn": ("platform", "hub", "cover", "jaw_servo", "middle_gear", "idler_gear", "drive_gear", "middle_pin", "idler_pin"),
              "clamp_a": ("slides[0]", "jaws[0]", "pads[0]"), "clamp_b": ("slides[1]", "jaws[1]", "pads[1]")}


def link_of(name):
    head, _, tail = name.partition(".")
    if head in ("left", "right"):
        for link, names in ARM_LINK.items():
            if tail in names or tail.split("[")[0] in names:
                return f"{head}.{link}"
    if head == "turntable":
        for link, names in TABLE_LINK.items():
            if tail in names:
                return f"table.{link}"
    return "world"


def main(src):
    d = json.load(open(src, encoding="utf-8"))
    arrays, bodies = {}, []
    for b, p in zip(d["bodies"], d["physics"]["bodies"]):
        name = p["name"]
        if any(name.startswith(s) or name.split(".")[-1].startswith(s) for s in SKIP):
            continue
        s = d["shapes"][b["shape"]]
        v = np.frombuffer(base64.b64decode(s["positions"]), "<f4").reshape(-1, 3).astype(float)
        f = np.frombuffer(base64.b64decode(s["indices"]), "<u4").reshape(-1, 3)
        m = np.array(b["matrix"], float).reshape(4, 4).T
        v = v @ m[:3, :3].T + m[:3, 3]
        if np.linalg.det(m[:3, :3]) < 0:
            f = f[:, ::-1]
        key = f"b{len(bodies)}"
        arrays[key + "v"], arrays[key + "f"] = v.astype("f4"), f.astype("u4")
        bodies.append(dict(name=name, link=link_of(name), color=b["color"], material=b["material"], grams=round(b["grams"], 3), key=key, matrix=np.round(m, 9).tolist()))
    joints = {j["name"]: dict(slides=j["slides"], value=j["value"], limits=j["limits"], point=j["axis"][0], axis=j["axis"][1]) for j in d["joints"]}
    np.savez_compressed(OUT / "stanciya.npz", **arrays)
    json.dump(dict(bodies=bodies, joints=joints), open(OUT / "stanciya.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("тел", len(bodies), "треугольников", sum(len(a) for k, a in arrays.items() if k.endswith("f")))


if __name__ == "__main__":
    main(sys.argv[1])
