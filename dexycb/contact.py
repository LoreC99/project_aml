"""Distanza mano-oggetto di ogni frame, da cui si ricava l'oggetto attivo.

DexYCB non annota il contatto: lo stimiamo dalla distanza tra i 778 vertici della mesh MANO
annotata e la superficie di ogni oggetto. Le distanze non dipendono dalla camera, quindi si
calcolano una volta per sequenza e si salvano in <root>/contact_dist.npz.
"""
from pathlib import Path

import numpy as np
import torch

CACHE_NAME = "contact_dist.npz"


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


def sample_surface(verts, faces, n=100_000, seed=0):
    """Punti uniformi sulla superficie: i soli vertici lascerebbero buchi di qualche mm."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(faces), n, p=area / area.sum())
    u, v = rng.random((2, n, 1))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    return a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i])


def hand_object_distances(hand_verts, obj_poses, trees):
    """Distanza minima [m] della mano (V, 3) da ciascun oggetto; inf se la posa manca (tutti 0)."""
    d = np.full(len(trees), np.inf, dtype=np.float32)
    for k, (pose, tree) in enumerate(zip(obj_poses.astype(np.float64), trees)):
        if pose.any():
            # mano nel sistema dell'oggetto: inversa di x_cam = R x + t
            pts = (hand_verts - pose[:, 3]) @ pose[:, :3]
            # pochi vertici danno un limite superiore, che rende veloce la ricerca su tutti
            bound = tree.query(pts[::50])[0].min()
            d[k] = min(bound, tree.query(pts, distance_upper_bound=bound)[0].min())
    return d


def compute_contact_distances(root, mano):
    """{"soggetto/sequenza": (T, N) distanze in metri}; inf nei frame senza mano annotata.

    mano: funzione (pose, trans, betas, lati) -> (vertici, joint), cioe' DexYCBMano.
    """
    from scipy.spatial import cKDTree

    from .dataset import YCB_CLASSES, load_yaml
    root, trees, out = Path(root), {}, {}
    metas = sorted(root.glob("*/*/meta.yml"))
    for n, path in enumerate(metas):
        seq, meta = path.parent, load_yaml(path)
        for c in meta["ycb_ids"]:
            if c not in trees:
                mesh = load_mesh(root / "models" / YCB_CLASSES[c] / "textured_simple.obj")
                trees[c] = cKDTree(sample_surface(*mesh))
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
            for i, v, poses in zip(valid, verts.double().numpy(), objects):
                dist[i] = hand_object_distances(v, poses, [trees[c] for c in meta["ycb_ids"]])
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
