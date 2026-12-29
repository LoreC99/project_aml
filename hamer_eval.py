"""Valutazione di HaMeR su DexYCB: ritaglio della mano, camera reale, metriche per frame."""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dexycb.mano import TIP_JOINTS, TIP_VERTS
from dexycb.metrics import hand_metrics

CROP = 256
TABLE = ["MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ"]


def hand_box(joint_2d, rescale=2.0):
    """Centro e lato [px] del ritaglio quadrato, come nella demo di HaMeR.

    La rete vede solo i 192 px centrali su 256: il lato tiene conto anche della larghezza.
    """
    lo, hi = joint_2d.min(0), joint_2d.max(0)
    w, h = hi - lo
    return (lo + hi) / 2, rescale * max(h, w * 256 / 192)


def crop_hand(rgb, center, size, flip):
    """rgb (H, W, 3) -> ritaglio (256, 256, 3); flip specchia le mani sinistre."""
    factor = size / CROP / 2
    if factor > 1.1:  # anti-aliasing, come in HaMeR
        rgb = cv2.GaussianBlur(rgb, (0, 0), (factor - 1) / 2)
    s = CROP / size
    sx = -s if flip else s
    M = np.array([[sx, 0, CROP / 2 - sx * center[0]], [0, s, CROP / 2 - s * center[1]]])
    return cv2.warpAffine(rgb, M, (CROP, CROP), flags=cv2.INTER_LINEAR)


class HamerCrops(Dataset):
    """Ritagli per HaMeR e annotazioni da un DexYCBDataset creato con frames="hand" o "contact"."""

    def __init__(self, ds, mean, std, rescale=2.0):
        self.ds, self.rescale = ds, rescale
        self.mean, self.std = np.float32(mean), np.float32(std)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        if not s["hand_valid"]:
            raise ValueError('Frame senza mano: crea il dataset con frames="hand"')
        side = s["meta"]["mano_side"]
        center, size = hand_box(s["joint_2d"].numpy(), self.rescale)
        crop = crop_hand(s["rgb"].permute(1, 2, 0).numpy(), center, size, side == "left")
        crop = (crop - self.mean) / self.std
        keep = ("K", "joint_3d", "joint_2d", "mano_pose", "mano_trans", "mano_betas",
                "has_contact", "meta")
        return {"img": torch.from_numpy(crop).permute(2, 0, 1).float(),
                "center": torch.tensor(center).float(), "size": torch.tensor(size).float(),
                "side": side, "index": i, **{k: s[k] for k in keep}}


def collate_crops(batch):
    lists = ("side", "meta")
    return {k: [b[k] for b in batch] if k in lists
            else torch.stack([torch.as_tensor(b[k]) for b in batch]) for k in batch[0]}


def to_camera_frame(verts, joints, pred_cam, center, size, K, sides):
    """Dall'uscita di HaMeR (mano destra, camera del ritaglio) al frame camera di DexYCB [m].

    Come cam_crop_to_full di HaMeR, ma con la K reale: la focale usata nella demo e' fittizia e
    darebbe una profondita' sbagliata.
    """
    left = torch.tensor([s == "left" for s in sides], device=verts.device)
    mirror = torch.where(left, -1.0, 1.0)
    verts, joints = verts.clone(), joints.clone()
    verts[..., 0] *= mirror[:, None]
    joints[..., 0] *= mirror[:, None]
    for side, tips in TIP_VERTS.items():  # punte definite come in DexYCB
        idx = [i for i, s in enumerate(sides) if s == side]
        if idx:
            joints[idx] = joints[idx].index_copy(
                1, torch.tensor(TIP_JOINTS, device=joints.device), verts[idx][:, tips])

    scale, tx, ty = pred_cam.unbind(1)
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    px = size * scale / 2  # pixel per metro alla profondita' della mano
    trans = torch.stack([tx * mirror + (center[:, 0] - cx) / px,
                         (ty + (center[:, 1] - cy) / px) * fx / fy,
                         fx / px], dim=1)[:, None]
    return verts + trans, joints + trans


def project(points, K):
    uvw = points @ K.transpose(1, 2)
    return uvw[..., :2] / uvw[..., 2:]


@torch.no_grad()
def predict(model, batch):
    """Vertici (B, 778, 3) e joint (B, 21, 3) predetti nel frame camera, in metri."""
    device = next(model.parameters()).device
    b = {k: batch[k].to(device) for k in ("img", "center", "size", "K")}
    out = model.forward_step({"img": b["img"]})
    return to_camera_frame(out["pred_vertices"].float(), out["pred_keypoints_3d"][:, :21].float(),
                           out["pred_cam"].float(), b["center"], b["size"], b["K"], batch["side"])


@torch.no_grad()
def evaluate(model, crops, mano, batch_size=32, num_workers=2, log_every=20):
    """Una riga per frame con metriche, lato, contatto e due controlli:
    GT_CHECK  distanza [mm] tra i joint annotati e quelli ricavati dalla mesh di riferimento
    ERR_2D    errore [px] dei joint predetti proiettati con K
    """
    device = next(model.parameters()).device
    mano = mano.to(device)
    loader = DataLoader(crops, batch_size, num_workers=num_workers, collate_fn=collate_crops)
    rows = []
    for n, b in enumerate(loader):
        verts, joints = predict(model, b)
        gt_joints = b["joint_3d"].to(device)
        gt_verts, mano_joints = mano(b["mano_pose"].to(device), b["mano_trans"].to(device),
                                     b["mano_betas"].to(device), b["side"])
        m = hand_metrics(verts, joints, gt_verts, gt_joints)
        m["GT_CHECK"] = (mano_joints - gt_joints).norm(dim=-1).mean(1) * 1000
        if m["GT_CHECK"].mean() > 1:
            raise RuntimeError(f"La mesh di riferimento dista {m['GT_CHECK'].mean():.1f} mm dai joint "
                               "annotati: controlla i file MANO")
        m["ERR_2D"] = (project(joints, b["K"].to(device)) - b["joint_2d"].to(device)).norm(dim=-1).mean(1)
        m = {k: v.cpu().tolist() for k, v in m.items()}
        for i, meta in enumerate(b["meta"]):
            rows.append({"sequence": meta["sequence"], "serial": meta["serial"], "frame": meta["frame"],
                         "side": b["side"][i], "contact": bool(b["has_contact"][i]),
                         **{k: v[i] for k, v in m.items()}})
        if n % log_every == 0:
            print(f"{len(rows)}/{len(crops)} frame")
    return rows


def save_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(rows, keys=TABLE):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def print_table(rows, name="HaMeR-pretrained", keys=TABLE):
    """Tabella Markdown: tutti i frame, poi per contatto e per lato della mano."""
    groups = {name: rows,
              "- con contatto": [r for r in rows if r["contact"]],
              "- senza contatto": [r for r in rows if not r["contact"]],
              "- mano destra": [r for r in rows if r["side"] == "right"],
              "- mano sinistra": [r for r in rows if r["side"] == "left"]}
    print("| Model | frame | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 2) + "|")
    for label, g in groups.items():
        if g:
            s = summarize(g, keys)
            print(f"| {label} | {len(g)} | " +
                  " | ".join(f"{s[k]:.3f}" if "AUC" in k else f"{s[k]:.2f}" for k in keys) + " |")


def show_predictions(model, crops, mano, indices):
    """Mesh di riferimento (verde) e predetta (rosso) proiettate sull'immagine originale."""
    import matplotlib.pyplot as plt
    b = collate_crops([crops[i] for i in indices])
    pred, _ = predict(model, b)
    gt, _ = mano.cpu()(b["mano_pose"], b["mano_trans"], b["mano_betas"], b["side"])
    fig, axes = plt.subplots(1, len(indices), figsize=(5 * len(indices), 4), squeeze=False)
    for k, (ax, i) in enumerate(zip(axes[0], indices)):
        ax.imshow(crops.ds[i]["rgb"].permute(1, 2, 0).numpy())
        for v, c in ((gt, "lime"), (pred.cpu(), "red")):
            uv = project(v, b["K"])[k]
            ax.scatter(uv[:, 0], uv[:, 1], s=1, color=c, alpha=0.5)
        (cx, cy), half = b["center"][k].tolist(), b["size"][k].item() / 2
        ax.set(xlim=(max(cx - half, 0), min(cx + half, 640)), ylim=(min(cy + half, 480), max(cy - half, 0)))
        ax.set_title(f"mano {b['side'][k]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig
