"""Физика не должна жить своей жизнью: вставленная деталь лежит тихо, никто её не трогал."""
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "testy")]
import numpy as np  # noqa: E402
from test_sudya import sobrat_rukami_boga  # noqa: E402


def test_stojka_ne_drozhit():
    m, _ = sobrat_rukami_boga()
    m.wait(1.0)
    P = []
    for _ in range(100):
        m.run(0.01)
        P.append((np.linalg.inv(m.part_pose(0)) @ m.part_pose(1))[:3, 3])
    hod = np.ptp(np.array(P), 0).max()
    print(f"стойка за секунду сдвинулась на {hod:.3f} мм")
    assert hod < 0.05


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_stojka_ne_drozhit()
