"""Куски для физики должны в точности повторять деталь: лишний клин в гнезде не даёт вставить то, что вставляется."""
import json, pathlib, sys
import trimesh

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fizika.detali import split_any, to_manifold  # noqa: E402


def test_kuski_tochnye():
    d = ROOT / "primery" / "mayatnik"
    for p in json.loads((d / "sborka.json").read_text(encoding="utf-8"))["parts"]:
        t = trimesh.load(d / p["file"])
        pieces, info = split_any(t)
        real, total = to_manifold(t), None
        for k in pieces:
            m = to_manifold(k)
            total = m if total is None else total + m
        extra, lost = (total - real).volume(), (real - total).volume()
        assert extra < 0.5 and lost < 0.001 * real.volume(), f"{p['file']}: лишнего {extra:.1f} мм3, потеряно {lost:.1f} мм3"
        print(p["file"], info, f"лишнего {extra:.3f} мм3, потеряно {lost:.3f} мм3")


if __name__ == "__main__":
    test_kuski_tochnye()
