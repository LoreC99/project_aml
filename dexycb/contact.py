"""Distanza mano-oggetto di ogni frame, da cui si ricava l'oggetto attivo.

DexYCB non annota il contatto: lo stimiamo dalla distanza tra i 778 vertici della mesh MANO
annotata e la superficie di ogni oggetto. Le distanze non dipendono dalla camera, quindi si
calcolano una volta per sequenza e si salvano in <root>/contact_dist_mesh.npz.
"""
from pathlib import Path

import numpy as np
import torch

CACHE_NAME = "contact_dist_mesh.npz"


def load_mesh(path):
    """Vertici (V, 3) e triangoli (F, 3) di un file .obj."""
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def build_mesh(verts, faces):
    """(triangoli (F, 3, 3), baricentri (F, 3), raggio di ogni triangolo (F,))."""
    tri = verts[faces]
    center = tri.mean(axis=1)
    radius = np.linalg.norm(tri - center[:, None], axis=2).max(axis=1)
    return tri, center, radius


def point_triangle_distance(p, tri):
    """Distanza esatta di p[i] (M, 3) dal triangolo tri[i] (M, 3, 3)."""
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    nn = dot(n, n)
    inside = nn > 1e-20  # i triangoli degeneri si misurano solo sui lati
    d2 = np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        e, w = v - u, p - u
        t = np.clip(dot(w, e) / np.maximum(dot(e, e), 1e-20), 0, 1)
        diff = w - t[:, None] * e
        d2 = np.minimum(d2, dot(diff, diff))
        # la proiezione di p cade dentro il triangolo se sta dalla parte interna di tutti i lati
        inside &= dot(np.cross(e, w), n) >= 0
    d2[inside] = dot(p - a, n)[inside] ** 2 / nn[inside]
    return np.sqrt(d2)


def box_distance(p, cloud):
    """Distanza di ogni punto di p dal riquadro (allineato agli assi) che contiene `cloud`."""
    gap = np.maximum(cloud.min(axis=0) - p, p - cloud.max(axis=0))
    return np.linalg.norm(np.maximum(gap, 0), axis=1)


def points_mesh_distance(points, mesh, best=np.inf, chunk=100_000):
    """Minima distanza tra i punti e la superficie della mesh, se minore di `best`."""
    from scipy.spatial.distance import cdist

    tri, center, radius = mesh
    # limite superiore: pochi punti, ciascuno contro il triangolo col baricentro piu' vicino
    sub = points[::20]
    best = min(best, point_triangle_distance(sub, tri[cdist(sub, center).argmin(axis=1)]).min())
    # scarta triangoli e punti troppo lontani per migliorarlo
    keep = box_distance(center, points) - radius < best
    tri, center, radius = tri[keep], center[keep], radius[keep]
    if not len(tri):
        return best
    points = points[box_distance(points, tri.reshape(-1, 3)) < best]
    # coppie rimaste: (distanza dal baricentro - raggio) e' un limite inferiore
    i, j = np.nonzero(cdist(points, center) - radius < best)
    for s in range(0, len(i), chunk):
        d = point_triangle_distance(points[i[s:s + chunk]], tri[j[s:s + chunk]])
        best = min(best, d.min())
    return best


def hand_object_distances(hand_verts, hand_faces, obj_poses, objects):
    """Distanza minima [m] tra la mesh della mano e quella di ogni oggetto; inf se la posa manca.

    objects: lista di (vertici, build_mesh(vertici, triangoli)), nel sistema dell'oggetto.
    """
    d = np.full(len(objects), np.inf, dtype=np.float32)
    for k, (pose, (verts, mesh)) in enumerate(zip(obj_poses.astype(np.float64), objects)):
        if pose.any():
            # mano nel sistema dell'oggetto: inversa di x_cam = R x + t
            hand = (hand_verts - pose[:, 3]) @ pose[:, :3]
            best = points_mesh_distance(hand, mesh)                       # mano -> oggetto
            d[k] = points_mesh_distance(verts, build_mesh(hand, hand_faces), best)  # oggetto -> mano
    return d


def compute_contact_distances(root, mano):
    """{"soggetto/sequenza": (T, N) distanze in metri}; inf nei frame senza mano annotata.

    mano: DexYCBMano, cioe' (pose, trans, betas, lati) -> (vertici, joint), con faces(lato).
    """
    from .dataset import YCB_CLASSES, load_yaml
    root, objs, out = Path(root), {}, {}
    metas = sorted(root.glob("*/*/meta.yml"))
    for n, path in enumerate(metas):
        seq, meta = path.parent, load_yaml(path)
        for c in meta["ycb_ids"]:
            if c not in objs:
                v, f = load_mesh(root / "models" / YCB_CLASSES[c] / "textured_simple.obj")
                objs[c] = v, build_mesh(v, f)
        cam = sorted(d for d in seq.iterdir() if d.is_dir())[0]
        files = sorted(cam.glob("labels_*.npz"))
        frames = [int(f.stem[-6:]) for f in files]
        dist = np.full((max(frames) + 1, len(meta["ycb_ids"])), np.inf, dtype=np.float32)

        valid, hand, objects = [], [], []
        for i, f in zip(frames, files):
            with np.load(f) as lab:
                if not np.all(lab["joint_3d"] == -1):
                    valid.append(i)
                    hand.append(lab["pose_m"].reshape(51))
                    objects.append(lab["pose_y"])
        if valid:
            calib = load_yaml(root / "calibration" / f"mano_{meta['mano_calib'][0]}" / "mano.yml")
            betas = torch.tensor(calib["betas"], dtype=torch.float32).expand(len(valid), -1)
            hand = torch.from_numpy(np.stack(hand)).float()
            with torch.no_grad():
                verts, _ = mano(hand[:, :48], hand[:, 48:], betas, [meta["mano_sides"][0]] * len(valid))
            faces = np.asarray(mano.faces(meta["mano_sides"][0]), dtype=np.int64)
            scene = [objs[c] for c in meta["ycb_ids"]]
            for i, v, poses in zip(valid, verts.double().numpy(), objects):
                dist[i] = hand_object_distances(v, faces, poses, scene)
        out[f"{seq.parent.name}/{seq.name}"] = dist
        if n % 20 == 0:
            print(f"distanze mano-oggetto: {n + 1}/{len(metas)} sequenze")
    return out


def load_contact_distances(root, mano_dir=None):
    """Legge le distanze salvate; se mancano sequenze le ricalcola con i file MANO in `mano_dir`."""
    root = Path(root)
    cache = root / CACHE_NAME
    names = {f"{m.parent.parent.name}/{m.parent.name}" for m in root.glob("*/*/meta.yml")}
    if cache.exists():
        with np.load(cache) as f:
            if names <= set(f.files):
                return {k: f[k] for k in f.files}
    if mano_dir is None:
        raise FileNotFoundError(
            f"Manca {cache} (o non copre tutte le sequenze): passa mano_dir, la cartella con "
            "MANO_RIGHT.pkl e MANO_LEFT.pkl, per calcolare le distanze mano-oggetto")
    from .mano import DexYCBMano
    dist = compute_contact_distances(root, DexYCBMano(mano_dir))
    np.savez_compressed(cache, **dist)
    return dist
