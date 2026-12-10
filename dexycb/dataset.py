"""Dataset DexYCB: caricamento di immagini e annotazioni, oggetto attivo, split."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from .augment import train_transform

YCB_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}

# Distanza joint-superficie sotto cui c'e' contatto [m]. Vedi RECAP_CORREZIONI.md.
CONTACT_THRESH = 0.010
# Oltre questa distanza la depth e' rumore (il sensore scrive fino a 65.5 m).
MAX_DEPTH = 10.0


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """SafeLoader che accetta il tag python/tuple presente nei file di calibrazione."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple",
                        lambda loader, node: tuple(loader.construct_sequence(node)))


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def load_obj_vertices(path):
    with open(path) as f:
        return np.array([line.split()[1:4] for line in f if line.startswith("v ")],
                        dtype=np.float32)


def split_sequences(seq_dirs, seed=0, ratios=(0.8, 0.1, 0.1)):
    """Split per sequenza: frame e viste della stessa presa non finiscono in split diversi."""
    seq_dirs = sorted(seq_dirs)
    random.Random(seed).shuffle(seq_dirs)
    n_tr = round(ratios[0] * len(seq_dirs))
    n_va = round(ratios[1] * len(seq_dirs))
    return {"train": seq_dirs[:n_tr], "val": seq_dirs[n_tr:n_tr + n_va],
            "test": seq_dirs[n_tr + n_va:], "all": seq_dirs}


class DexYCBDataset(Dataset):
    """
    frames:    "all" = tutti i frame, "hand" = solo con mano annotata,
               "contact" = solo con un oggetto attivo.
    transform: funzione tensore RGB -> tensore RGB (augmentation).
    """

    def __init__(self, root, split="train", frames="all", transform=None, stride=1, seed=0,
                 contact_thresh=CONTACT_THRESH, n_obj_points=2000):
        self.root = Path(root)
        self.transform = transform
        self.contact_thresh = contact_thresh
        self.n_obj_points = n_obj_points
        self._mesh_cache, self._K_cache, self._betas_cache = {}, {}, {}

        for name in ("calibration", "models"):
            if not (self.root / name).is_dir():
                raise FileNotFoundError(
                    f"Manca {self.root / name}: esegui dexycb.download.download_all({str(root)!r})")
        if frames not in ("all", "hand", "contact"):
            raise ValueError(f"frames non valido: {frames!r}")

        metas = list(self.root.glob("*/*/meta.yml"))
        if not metas:
            raise FileNotFoundError(f"Nessun meta.yml trovato sotto {self.root}")

        self.samples, self.seq_meta = [], {}
        for seq in split_sequences([m.parent for m in metas], seed)[split]:
            self.seq_meta[seq] = load_yaml(seq / "meta.yml")
            for cam in sorted(d for d in seq.iterdir() if d.is_dir()):
                idxs = sorted(int(p.stem[-6:]) for p in cam.glob("labels_*.npz"))
                self.samples += [(seq, cam.name, i) for i in idxs if i % stride == 0]

        if frames != "all":
            self.samples = [s for s in self.samples if self._keep(s, frames)]

    def __len__(self):
        return len(self.samples)

    def _label_path(self, sample):
        seq, serial, i = sample
        return seq / serial / f"labels_{i:06d}.npz"

    def _keep(self, sample, frames):
        with np.load(self._label_path(sample)) as lab:
            joint_3d, obj_poses = lab["joint_3d"][0], lab["pose_y"]
        if np.all(joint_3d == -1):
            return False
        if frames == "hand":
            return True
        return self.active_object(joint_3d, self.seq_meta[sample[0]]["ycb_ids"], obj_poses)[0] >= 0

    def intrinsics(self, serial):
        if serial not in self._K_cache:
            c = load_yaml(self.root / "calibration" / "intrinsics" / f"{serial}_640x480.yml")["color"]
            self._K_cache[serial] = np.array(
                [[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], dtype=np.float32)
        return self._K_cache[serial]

    def mano_betas(self, calib):
        if calib not in self._betas_cache:
            y = load_yaml(self.root / "calibration" / f"mano_{calib}" / "mano.yml")
            self._betas_cache[calib] = np.array(y["betas"], dtype=np.float32)
        return self._betas_cache[calib]

    def object_points_cam(self, ycb_id, pose):
        """Punti della mesh dell'oggetto nel frame camera [m]."""
        if ycb_id not in self._mesh_cache:
            v = load_obj_vertices(self.root / "models" / YCB_CLASSES[ycb_id] / "textured_simple.obj")
            idx = np.linspace(0, len(v) - 1, min(self.n_obj_points, len(v))).astype(int)
            self._mesh_cache[ycb_id] = v[idx]
        return self._mesh_cache[ycb_id] @ pose[:, :3].T + pose[:, 3]

    def object_distances(self, joint_3d, ycb_ids, obj_poses):
        """Distanza minima mano-oggetto [m] per ciascun oggetto della scena."""
        d = []
        for cid, pose in zip(ycb_ids, obj_poses):
            pts = self.object_points_cam(int(cid), pose)
            d.append(np.linalg.norm(joint_3d[:, None] - pts[None], axis=-1).min())
        return np.array(d)

    def active_object(self, joint_3d, ycb_ids, obj_poses):
        """(indice dell'oggetto a contatto o -1, distanza dall'oggetto piu' vicino)."""
        d = self.object_distances(joint_3d, ycb_ids, obj_poses)
        k = int(d.argmin())
        return (k if d[k] < self.contact_thresh else -1), float(d[k])

    def __getitem__(self, idx):
        seq, serial, i = self.samples[idx]
        meta = self.seq_meta[seq]
        d = seq / serial

        with Image.open(d / f"color_{i:06d}.jpg") as im:
            rgb = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255
        if self.transform is not None:
            rgb = self.transform(rgb)

        with Image.open(d / f"aligned_depth_to_color_{i:06d}.png") as im:
            depth = np.array(im, dtype=np.float32) / 1000
        depth[depth > MAX_DEPTH] = 0

        with np.load(self._label_path(self.samples[idx])) as lab:
            seg = lab["seg"].astype(np.int64)
            obj_poses = lab["pose_y"].astype(np.float32)
            pose_m = lab["pose_m"].reshape(51).astype(np.float32)
            joint_3d = lab["joint_3d"].reshape(21, 3).astype(np.float32)
            joint_2d = lab["joint_2d"].reshape(21, 2).astype(np.float32)

        ycb_ids = np.array(meta["ycb_ids"], dtype=np.int64)
        hand_valid = not np.all(joint_3d == -1)
        active_idx, min_dist = -1, float("inf")
        if hand_valid:
            active_idx, min_dist = self.active_object(joint_3d, ycb_ids, obj_poses)

        return {
            "rgb": rgb,                                    # (3, H, W) in [0, 1]
            "depth": torch.from_numpy(depth),              # (H, W) [m], 0 = mancante
            "seg": torch.from_numpy(seg),                  # (H, W) 0 sfondo, 1-21 YCB, 255 mano
            "K": torch.from_numpy(self.intrinsics(serial)),
            "joint_3d": torch.from_numpy(joint_3d),        # (21, 3) frame camera [m]
            "joint_2d": torch.from_numpy(joint_2d),        # (21, 2) [px]
            # (48,) 3 rotazione globale axis-angle + 45 coefficienti PCA (NON axis-angle)
            "mano_pose": torch.from_numpy(pose_m[:48]),
            "mano_trans": torch.from_numpy(pose_m[48:]),
            "mano_betas": torch.from_numpy(self.mano_betas(meta["mano_calib"][0])),  # (10,)
            "hand_valid": hand_valid,
            "ycb_ids": torch.from_numpy(ycb_ids),          # (N,)
            "obj_poses": torch.from_numpy(obj_poses),      # (N, 3, 4)
            "grasp_idx": int(meta["ycb_grasp_ind"]),       # oggetto afferrato nella sequenza
            "active_idx": active_idx,                      # oggetto a contatto ORA, -1 = nessuno
            "has_contact": active_idx >= 0,                # maschera per la loss dell'oggetto
            "min_dist": min_dist,
            "meta": {"subject": seq.parent.name, "sequence": seq.name, "serial": serial,
                     "frame": i, "mano_side": meta["mano_sides"][0]},
        }


_LISTS = ("ycb_ids", "obj_poses", "meta")  # numero di oggetti variabile


def collate_fn(batch):
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if k in _LISTS:
            out[k] = vals
        elif torch.is_tensor(vals[0]):
            out[k] = torch.stack(vals)
        else:
            out[k] = torch.tensor(vals)
    return out


def make_datasets(root, **kwargs):
    """Train con augmentation, val e test senza."""
    return {s: DexYCBDataset(root, split=s, transform=train_transform() if s == "train" else None,
                             **kwargs)
            for s in ("train", "val", "test")}
