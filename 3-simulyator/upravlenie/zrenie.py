"""Зрение: где деталь, если известен её чертёж и видна картинка. Рисуем чертёж и сравниваем края с краями на снимке."""
import cv2, numpy as np
from numba import njit
from .kinematika import CAM_H, CAM_W, METKI, exp6, inv, pose, rotvec

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    return cv2.aruco.ArucoDetector(DICT, p)


DET = _detector()


def find_markers(img):
    """{номер: четыре угла в пикселях}"""
    c, ids, _ = DET.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return {} if ids is None else {int(i): q.reshape(4, 2).astype(float) for i, q in zip(ids.ravel(), c) if int(i) in METKI}


def marker_points(i):
    """Углы метки в осях её места (стол, платформа, пластина), мм, в порядке ArUco."""
    _, x, y, z, side = METKI[i]
    h = side / 2
    return np.array([[x - h, y + h, z + .2], [x + h, y + h, z + .2], [x + h, y - h, z + .2], [x - h, y - h, z + .2]])


def project(K, Tc, P):
    """Точки станции -> пиксели (и глубина). Tc: камера в осях станции."""
    p = (P - Tc[:3, 3]) @ Tc[:3, :3]
    z = p[:, 2]
    zz = np.where(z > 1, z, 1)
    return np.stack([K[0, 0] * p[:, 0] / zz + K[0, 2], K[1, 1] * p[:, 1] / zz + K[1, 2]], 1), z


@njit(cache=True)
def _raster(uv, z, tri, face, zbuf, ids, off, x0, y0):
    H, W = zbuf.shape
    for t in range(len(tri)):
        a, b, c = tri[t]
        if z[a] < 2 or z[b] < 2 or z[c] < 2:
            continue
        ax, ay, bx, by, cx, cy = uv[a, 0] - x0, uv[a, 1] - y0, uv[b, 0] - x0, uv[b, 1] - y0, uv[c, 0] - x0, uv[c, 1] - y0
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        u0, u1 = max(0, int(np.ceil(min(ax, bx, cx)))), min(W - 1, int(np.floor(max(ax, bx, cx))))
        v0, v1 = max(0, int(np.ceil(min(ay, by, cy)))), min(H - 1, int(np.floor(max(ay, by, cy))))
        ia, ib, ic = 1 / z[a], 1 / z[b], 1 / z[c]
        for v in range(v0, v1 + 1):
            for u in range(u0, u1 + 1):
                w1 = ((u - ax) * (cy - ay) - (v - ay) * (cx - ax)) / area
                w2 = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) / area
                w0 = 1 - w1 - w2
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                d = 1 / (w0 * ia + w1 * ib + w2 * ic)
                if d < zbuf[v, u]:
                    zbuf[v, u] = d
                    ids[v, u] = off + face[t]


class Model:
    """Деталь по чертежу: треугольники и острые рёбра, нарезанные на точки."""

    def __init__(self, V, F, step=1.0, sharp=20):
        import trimesh
        t = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
        t.merge_vertices(digits_vertex=3)
        self.mesh = t
        self.V, self.F = t.vertices.copy(), t.faces.astype(np.int64)
        self.zero = np.zeros(len(self.F), np.int32)
        self.center = t.bounds.mean(0)
        self.size = float(np.linalg.norm(t.extents))
        pts, tan, n1, n2, sh = [], [], [], [], []
        for (f, g), e, ang in zip(t.face_adjacency, t.face_adjacency_edges, t.face_adjacency_angles):
            if ang < np.radians(3):
                continue
            a, b = self.V[e[0]], self.V[e[1]]
            l = np.linalg.norm(b - a)
            n = max(1, int(round(l / step)))
            s = (np.arange(n) + 0.5) / n
            pts.append(a + (b - a) * s[:, None])
            tan.append(np.tile((b - a) / l, (n, 1)))
            n1.append(np.tile(t.face_normals[f], (n, 1)))
            n2.append(np.tile(t.face_normals[g], (n, 1)))
            sh.append(np.full(n, ang > np.radians(sharp)))
        self.P, self.T = np.concatenate(pts), np.concatenate(tan)
        self.N1, self.N2, self.sharp = np.concatenate(n1), np.concatenate(n2), np.concatenate(sh)


class View:
    """Один снимок с известным (примерно) местом камеры и тем, что может заслонять деталь."""

    def __init__(self, img, K, Tc, occluders=(), scale=1.0):
        self.img, self.K, self.Tc = img, K, Tc
        self.occ = occluders            # список (вершины в станции, треугольники)
        self.lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2Lab), (0, 0), 1.0).astype(np.float32)
        self._z = None

    def occ_depth(self):
        if self._z is None:
            z = np.full((CAM_H, CAM_W), 1e9, np.float32)
            ids = np.zeros((CAM_H, CAM_W), np.int32)
            for V, F in self.occ:
                uv, d = project(self.K, self.Tc, V)
                _raster(uv, d, F, np.zeros(len(F), np.int32), z, ids, 1, 0, 0)
            self._z = z
        return self._z


class Blind(View):
    """Вид без снимка: только чтобы заранее прикинуть, что будет видно."""

    def __init__(self, K, Tc, occluders):
        self.K, self.Tc, self.occ, self._z = K, Tc, occluders, None


def render_mask(view, model, T, down=1):
    """Маска детали на снимке (без заслонённого), уменьшенная в down раз."""
    K = view.K.copy()
    K[:2] /= down
    H, W = CAM_H // down, CAM_W // down
    z = view.occ_depth()[::down, ::down][:H, :W].copy()
    ids = np.zeros((H, W), np.int32)
    uv, d = project(K, view.Tc, model.V @ T[:3, :3].T + T[:3, 3])
    _raster(uv, d, model.F, model.zero, z, ids, 1, 0, 0)
    return ids > 0


@njit(cache=True)
def _search(lab, uv, nrm, R, thr, out, wgt):
    """Вдоль нормали к краю найти самый сильный перепад цвета, ближе к ожидаемому лучше."""
    H, W, C = lab.shape
    n = 2 * R + 1
    g = np.zeros(n)
    for i in range(len(uv)):
        ok = True
        for k in range(n):
            s = k - R
            x1, y1 = uv[i, 0] + nrm[i, 0] * (s + 1.0), uv[i, 1] + nrm[i, 1] * (s + 1.0)
            x0, y0 = uv[i, 0] + nrm[i, 0] * (s - 1.0), uv[i, 1] + nrm[i, 1] * (s - 1.0)
            if min(x0, x1) < 1 or min(y0, y1) < 1 or max(x0, x1) > W - 3 or max(y0, y1) > H - 3:
                ok = False
                break
            tot = 0.0
            for c in range(C):
                a = 0.0
                for (x, y, sg) in ((x1, y1, 1.0), (x0, y0, -1.0)):
                    u, v = int(x), int(y)
                    fu, fv = x - u, y - v
                    a += sg * ((lab[v, u, c] * (1 - fu) + lab[v, u + 1, c] * fu) * (1 - fv) + (lab[v + 1, u, c] * (1 - fu) + lab[v + 1, u + 1, c] * fu) * fv)
                tot += a * a
            g[k] = np.sqrt(tot)
        if not ok:
            continue
        best, bk = 0.0, -1
        for k in range(1, n - 1):
            if g[k] >= g[k - 1] and g[k] >= g[k + 1] and g[k] > thr:
                v = g[k] * np.exp(-((k - R) / (0.7 * R)) ** 2)
                if v > best:
                    best, bk = v, k
        if bk < 0:
            continue
        den = g[bk - 1] - 2 * g[bk] + g[bk + 1]
        sub = 0.5 * (g[bk - 1] - g[bk + 1]) / den if den < -1e-6 else 0.0
        out[i] = bk - R + sub
        wgt[i] = min(1.0, g[bk] / 25.0)


def edge_points(view, model, T):
    """Видимые точки рёбер: места в станции, пиксели, нормали к краю на снимке."""
    R, p = T[:3, :3], T[:3, 3]
    Pw = model.P @ R.T + p
    uv, z = project(view.K, view.Tc, Pw)
    ok = (z > 10) & (uv[:, 0] > 4) & (uv[:, 1] > 4) & (uv[:, 0] < CAM_W - 5) & (uv[:, 1] < CAM_H - 5)
    eye = view.Tc[:3, 3] - Pw
    f1, f2 = np.einsum("ij,ij->i", eye, model.N1 @ R.T) > 0, np.einsum("ij,ij->i", eye, model.N2 @ R.T) > 0
    ok &= (f1 != f2) | (model.sharp & f1 & f2)
    idx = np.where(ok)[0]
    if not len(idx):
        return idx, Pw, uv, None
    x0, y0 = np.maximum(np.floor(uv[idx].min(0)) - 6, 0).astype(int)
    x1, y1 = np.minimum(np.ceil(uv[idx].max(0)) + 7, [CAM_W, CAM_H]).astype(int)
    occ = view.occ_depth()[y0:y1, x0:x1]
    zb = np.full((y1 - y0, x1 - x0), 1e9, np.float32)
    ids = np.zeros(zb.shape, np.int32)
    q, d = project(view.K, view.Tc, model.V @ R.T + p)
    _raster(q, d, model.F, model.zero, zb, ids, 1, x0, y0)
    near = cv2.erode(zb, np.ones((3, 3), np.uint8))          # ближайшее в окошке 3x3
    far = cv2.dilate(np.where(zb > 1e8, 0, zb), np.ones((3, 3), np.uint8))
    near_occ = cv2.erode(occ, np.ones((9, 9), np.uint8))
    iu = np.round(uv[idx] - [x0, y0]).astype(int)
    iu = np.clip(iu, 0, [x1 - x0 - 1, y1 - y0 - 1])
    zi = z[idx]
    vis = (np.maximum(near, 0)[iu[:, 1], iu[:, 0]] > zi - 0.6 - 0.01 * zi) | (far[iu[:, 1], iu[:, 0]] > zi - 0.4)
    vis &= near_occ[iu[:, 1], iu[:, 0]] > zi - 0.3
    idx = idx[vis]
    if not len(idx):
        return idx, Pw, uv, None
    # направление края на снимке
    uv2, _ = project(view.K, view.Tc, Pw[idx] + model.T[idx] @ R.T * 0.5)
    t = uv2 - uv[idx]
    l = np.linalg.norm(t, axis=1)
    good = l > 0.15
    idx, t, l = idx[good], t[good], l[good]
    return idx, Pw, uv, np.stack([-t[:, 1], t[:, 0]], 1) / l[:, None]


def prior_axis(rot_deg, along, across, z, axis):
    """Матрица доверия к начальной догадке, разная вдоль axis (горизонтального направления) и поперёк."""
    a = np.array([axis[0], axis[1], 0.0]) / np.hypot(axis[0], axis[1])
    b = np.array([-a[1], a[0], 0.0])
    W = np.zeros((6, 6))
    W[:3, :3] = np.diag(1 / np.radians(np.array(rot_deg, float)) ** 2)
    W[3:, 3:] = np.outer(a, a) / along ** 2 + np.outer(b, b) / across ** 2 + np.diag([0, 0, 1 / z ** 2])
    return W


def fit(model, T0, views, prior=None, dof=None, radii=(14, 10, 7, 5, 4, 3, 3), thr=6.0, sigma_px=1.0):
    """Уточнить место детали по краям на нескольких снимках сразу.

    prior: ожидаемая ошибка T0 (6 чисел: поворот в градусах, сдвиг в мм) или None.
    dof: матрица 6xk, какие движения разрешены (по умолчанию все).
    Возвращает (T, качество): доля найденных краёв, средний промах в пикселях, ковариация.
    """
    B = np.eye(6) if dof is None else np.asarray(dof, float)
    T = T0.copy()
    c0 = T0[:3, :3] @ model.center + T0[:3, 3]
    acc = np.zeros(6)
    W0 = np.zeros((6, 6)) if prior is None else prior if np.ndim(prior) == 2 else np.diag(1 / np.r_[np.radians(prior[:3]), prior[3:]].astype(float) ** 2)
    info = {}
    for R in radii:
        for _ in range(2):
            A, g = np.zeros((6, 6)), np.zeros(6)
            total = seen = 0
            res = []
            c = T[:3, :3] @ model.center + T[:3, 3]
            for v in views:
                idx, Pw, uv, n = edge_points(v, model, T)
                if n is None or len(idx) < 8:
                    continue
                out, w = np.zeros(len(idx)), np.zeros(len(idx))
                _search(v.lab, uv[idx], n, int(R), thr, out, w)
                total += len(idx)
                hit = w > 0
                seen += hit.sum()
                if hit.sum() < 6:
                    continue
                idx, r, w, n = idx[hit], out[hit], w[hit], n[hit]
                s = max(0.6, 1.4826 * np.median(np.abs(r - np.median(r))))
                tk = np.clip(1 - (r / (3.5 * s + 1)) ** 2, 0, 1) ** 2 * w
                P = Pw[idx]
                Rc = v.Tc[:3, :3]
                pc = (P - v.Tc[:3, 3]) @ Rc
                z = pc[:, 2]
                fx, fy = v.K[0, 0], v.K[1, 1]
                gc = np.stack([n[:, 0] * fx / z, n[:, 1] * fy / z, -(n[:, 0] * fx * pc[:, 0] + n[:, 1] * fy * pc[:, 1]) / z ** 2], 1) @ Rc.T
                J = np.concatenate([np.cross(P - c, gc), gc], 1)
                # точки вдоль одного края и тени рядом с ним ошибаются вместе: вес на точку сильно уменьшен
                k = 0.012 / sigma_px ** 2
                A += (J * (tk * k)[:, None]).T @ J
                g += J.T @ (tk * k * r)
                res.append(np.stack([np.abs(r), tk]))
            if not res:
                return T0, dict(found=0.0, rms=99.0, cov=np.full(6, 99.0), n=0)
            x = np.linalg.solve(B.T @ (A + W0) @ B + np.eye(B.shape[1]) * 1e-6, B.T @ (g - W0 @ acc))
            x = B @ x
            x[:3] = np.clip(x[:3], -0.2, 0.2)
            x[3:] = np.clip(x[3:], -6, 6)
            acc += x
            D = exp6(x)
            T = pose(D[:3, :3] @ T[:3, :3], D[:3, :3] @ (T[:3, 3] - c) + c + x[3:])
            r = np.concatenate(res, 1)
            info = dict(found=float(seen / max(total, 1)), rms=float(np.sqrt((r[0] ** 2 * r[1]).sum() / max(r[1].sum(), 1e-6))),
                        inlier=float((r[1] > 0.1).sum() / max(total, 1)), n=int(total))
            if np.abs(x[:3]).max() < 2e-4 and np.abs(x[3:]).max() < 0.01:
                break
    info["cov"] = np.sqrt(np.abs(np.diag(np.linalg.inv(A + W0 + np.eye(6) * 1e-6)))) * np.r_[[180 / np.pi] * 3, 1, 1, 1]
    return T, info


def color_mask(img, hexcolor):
    """Где на снимке цвет пластика этой детали."""
    rgb = np.array([[[int(hexcolor.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0)]]], np.uint8)
    hsv0 = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_BGR2HSV).astype(int)
    if hsv0[1] < 60:         # серые и белые: по яркости
        return (hsv[..., 1] < 60) & (np.abs(hsv[..., 2] - hsv0[2]) < 70)
    dh = np.abs((hsv[..., 0] - hsv0[0] + 90) % 180 - 90)
    return (dh < 9) & (hsv[..., 1] > max(60, hsv0[1] * 0.72)) & (hsv[..., 2] > 40)


def search_plane(model, T0, views, masks, span=(9, 9, 14), down=4):
    """Грубый поиск на плоскости: сдвиг x, y и поворот, при которых силуэт лучше всего ложится на цветное пятно."""
    ms = [m[::down, ::down][:CAM_H // down, :CAM_W // down] for m in masks]
    c = T0[:3, :3] @ np.r_[model.center[:2], 0] + T0[:3, 3]

    def moved(dx, dy, da):
        R = exp6([0, 0, np.radians(da), 0, 0, 0])[:3, :3]
        return pose(R @ T0[:3, :3], R @ (T0[:3, 3] - c) + c + [dx, dy, 0])

    def score(p):
        s = 0
        T = moved(*p)
        for v, m in zip(views, ms):
            q = render_mask(v, model, T, down)
            a = q.sum()
            if a < 20:
                continue
            ring = cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~q
            s += (m & q).sum() / a - (m & ring).sum() / max(ring.sum(), 1)
        return s / len(views)
    best = (score((0, 0, 0)), (0.0, 0.0, 0.0))
    steps = np.array([span[0] / 3, span[1] / 3, span[2] / 3])
    grid = [(x, y, a) for x in (-3, -2, -1, 0, 1, 2, 3) for y in (-3, -2, -1, 0, 1, 2, 3) for a in (-3, -2, -1, 0, 1, 2, 3)]
    for g in grid:
        p = tuple(np.array(g) * steps)
        s = score(p)
        if s > best[0]:
            best = (s, p)
    for _ in range(3):
        steps = steps / 2
        base = np.array(best[1])
        for g in [(x, y, a) for x in (-1, 0, 1) for y in (-1, 0, 1) for a in (-1, 0, 1)]:
            p = tuple(base + np.array(g) * steps)
            s = score(p)
            if s > best[0]:
                best = (s, p)
    return moved(*best[1]), best[0]
