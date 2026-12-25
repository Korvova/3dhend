"""Детали пользователя: разрезать на выпуклые куски для физики (без потери точности посадок)."""
import numpy as np, trimesh
from manifold3d import Manifold, Mesh64
from scipy.spatial import ConvexHull, HalfspaceIntersection


def to_manifold(t):
    return Manifold(Mesh64(np.array(t.vertices, np.float64), np.array(t.faces, np.uint64)))


def to_trimesh(m):
    g = m.to_mesh64()
    return trimesh.Trimesh(np.array(g.vert_properties[:, :3], float), np.array(g.tri_verts), process=True)


def _concave_planes(t, limit=60):
    """Плоскости граней у вогнутых рёбер, самые длинные рёбра первыми."""
    if not len(t.face_adjacency):
        return []
    bad = ~t.face_adjacency_convex & (t.face_adjacency_angles > np.radians(3))
    if not bad.any():
        return []
    e = t.face_adjacency_edges[bad]
    length = np.linalg.norm(t.vertices[e[:, 0]] - t.vertices[e[:, 1]], axis=1)
    score = {}
    for pair, l, ed in zip(t.face_adjacency[bad], length, e):
        for f in pair:
            n = t.face_normals[f]
            o = float(n @ t.vertices[ed[0]])
            k = (*np.round(n, 3), round(o, 2))
            nk = (*np.round(-n, 3), round(-o, 2))
            k = max(k, nk)
            s = score.setdefault(k, [0.0, n, o])
            s[0] += l
    return sorted(score.values(), key=lambda s: -s[0])[:limit]


def convex_split(t, max_pieces=48, tol=0.0002):
    """Точный разрез по плоскостям граней. Возвращает (куски, остаток вогнутости 0..1)."""
    total = t.volume
    planes = _concave_planes(t)          # плоскости берём из самой детали: у кусков сетка бывает рваной
    todo, done = [to_manifold(t)], []
    while todo:
        m = todo.pop()
        for piece in m.decompose():
            if piece.volume() < 1e-5 * total:
                continue
            hull = piece.hull().volume()
            gap = hull - piece.volume()
            if gap < tol * piece.volume() + 1e-5 * total or len(done) + len(todo) >= max_pieces:
                done.append(piece)
                continue
            best = None
            for _, n, o in planes:
                # по 0,3 мкм с каждой стороны разреза выбрасываем: иначе от грани остаётся плёнка и куски не разделяются
                n1 = [float(x) for x in n]
                a, b = piece.split_by_plane(n1, float(o) + 3e-4)[0], piece.split_by_plane(n1, float(o) - 3e-4)[1]
                if min(a.volume(), b.volume()) < 1e-5 * total:
                    continue
                left = sum(p.hull().volume() - p.volume() for h in (a, b) for p in h.decompose()) + 0.1 * total * min(abs(n[2]), 1 - abs(n[2]))
                if best is None or left < best[0] - 1e-6 * total:
                    best = (left, a, b)
            if best is None:
                done.append(piece)
            else:
                todo += [best[1], best[2]]
    left = sum(p.hull().volume() - p.volume() for p in done) / total
    return [to_trimesh(p.hull()) for p in done], float(left)


def split_any(t):
    """Сначала точный разрез, если форма слишком круглая и сложная, то приближённый (coacd)."""
    pieces, left = convex_split(t)
    if left < 0.001:
        return pieces, dict(sposob="точный", kuskov=len(pieces), ostatok=left)
    import coacd
    coacd.set_log_level("error")
    out = coacd.run_coacd(coacd.Mesh(t.vertices, t.faces), threshold=0.03, max_convex_hull=48)
    approx = [trimesh.Trimesh(v, f).convex_hull for v, f in out]
    left2 = abs(sum(p.volume for p in approx) - t.volume) / t.volume
    if left < left2:
        return pieces, dict(sposob="точный с остатком", kuskov=len(pieces), ostatok=left)
    return approx, dict(sposob="приближённый", kuskov=len(approx), ostatok=left2)


def offset_piece(p, d):
    """Сдвинуть боковые стенки куска наружу на d мм (d < 0 внутрь): так пластик расплывается вбок."""
    h = ConvexHull(p.vertices)
    eq = np.unique(np.round(h.equations, 6), axis=0)
    eq[:, 3] -= d * np.linalg.norm(eq[:, :2], axis=1)
    try:
        v = HalfspaceIntersection(eq, p.vertices.mean(0)).intersections
        out = trimesh.convex.convex_hull(v)
        return out if out.volume > 0.3 * p.volume else p
    except Exception:
        return p
