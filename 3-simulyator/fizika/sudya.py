"""Судья. Единственный, кто сверяет итог с правдой мира. Программа управления его не видит и не слышит.

Смотрит, где детали стоят на самом деле относительно нижней, стоят ли они сами, а маятник ещё и толкает.
"""
import numpy as np

# насколько деталь может стоять не по чертежу. 2 мм: маятник ходит вдоль ножей на 1 мм в каждую сторону (22 мм между стойками 24 мм),
# да 0,3 мм зазор стойки, да ошибка печати двух деталей, вместе до 1,6 мм. Работает ли маятник, решает толчок
MESTO_MM, NAKLON = 2.0, 4.0
KACH_MIN = 2                         # сколько полных качаний должно быть за 4 секунды (собранный верно даёт 2,5-5 при трении 0,5-0,15)
KACH_RAZMAH = 1.0                    # размах в градусах, меньше которого качание уже не считаем


def _inv(T):
    R = np.eye(4)
    R[:3, :3] = T[:3, :3].T
    R[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return R


def _angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def otklonenie(mir, asm, i):
    """На сколько деталь i не там, где по чертежу относительно нижней: мм в середине детали и градусы."""
    A, B = mir.part_pose(0), mir.part_pose(i)
    D = _inv(asm[i]) @ asm[0] @ _inv(A) @ B
    c = np.array(mir.parts[i]["mesh"].bounds).mean(0)
    return float(np.linalg.norm(D[:3, :3] @ c + D[:3, 3] - c)), _angle(D[:3, :3])


def kachanie(mir, asm, i, os=0, vysota=45.0, tolchok=2.0, sec=4.0):
    """Толкнуть маятник вокруг его ножей и посчитать качания. vysota: на сколько мм ножи выше начала детали."""
    m, d = mir.m, mir.d
    j = m.body(f"part{i}").jntadr[0]
    v = m.jnt_dofadr[j]
    X0 = _inv(mir.part_pose(0)) @ mir.part_pose(i)
    R = mir.part_pose(i)[:3, :3]
    w = np.eye(3)[os] * tolchok
    # поворот вокруг ножа: скорость начала детали = w x (начало - нож)
    d.qvel[v + 3:v + 6] = w
    d.qvel[v:v + 3] = R @ np.cross(w, [0, 0, -vysota / 1000])
    t0, a = d.time, []
    while d.time < t0 + sec:
        mir.run(0.005)
        X = _inv(X0) @ _inv(mir.part_pose(0)) @ mir.part_pose(i)
        a.append(np.degrees(np.arctan2(X[(os + 2) % 3, (os + 1) % 3], X[(os + 1) % 3, (os + 1) % 3])))
    a = np.array(a)
    half, last = 0, 0                        # половинки качаний: сменил сторону и отошёл хотя бы на KACH_RAZMAH
    for x in a:
        if abs(x) >= KACH_RAZMAH and np.sign(x) != last:
            half, last = half + 1, np.sign(x)
    mm, _ = otklonenie(mir, asm, i)
    return dict(kachaniy=half / 2, razmah=[float(a.min()), float(a.max())], posle_mm=mm)


def sudit(mir, asm, kachat=None):
    """asm: места деталей по чертежу (4x4, мм). kachat: номер детали, которая должна качаться."""
    mir.wait(1.0)
    det, why = [], []
    for i, p in enumerate(mir.parts):
        T = mir.part_pose(i)
        if i == 0:
            tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
            ok = abs(T[2, 3] - 74) < 1.5 and np.hypot(T[0, 3], T[1, 3] + 110) < 15 and tilt < 3
            det.append(dict(name=p["name"], ok=bool(ok), mm=0.0, grad=tilt))
            if not ok:
                why.append(f"«{p['name']}» не стоит в тисках")
            continue
        mm, a = otklonenie(mir, asm, i)
        ok = mm < MESTO_MM and a < NAKLON
        det.append(dict(name=p["name"], ok=bool(ok), mm=mm, grad=a))
        if not ok:
            why.append(f"«{p['name']}» не на месте: {mm:.1f} мм, {a:.1f}°")
    out = dict(ok=not why, detali=det, why="; ".join(why))
    if kachat is not None and not why:
        k = out["kachanie"] = kachanie(mir, asm, kachat)
        if k["kachaniy"] < KACH_MIN:
            out["ok"], out["why"] = False, f"маятник толкнули, а он качнулся только {k['kachaniy']:.1f} раза"
        elif k["posle_mm"] > 6:
            out["ok"], out["why"] = False, f"после толчка маятник слетел с ножей на {k['posle_mm']:.1f} мм"
    return out
