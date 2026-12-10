"""Grafici e statistiche per l'ispezione del dataset."""
import random

import matplotlib.pyplot as plt
import numpy as np

from .dataset import YCB_CLASSES

HAND_EDGES = [(0 if j == 0 else 4 * f + j, 4 * f + j + 1) for f in range(5) for j in range(4)]
FINGER_COLORS = ["#ff4d4d", "#ffa500", "#ffe600", "#3ddc84", "#4da6ff"]
FINGER_OF_EDGE = [FINGER_COLORS[i // 4] for i in range(20)]


def project(points, K):
    uvw = points @ K.T
    return uvw[:, :2] / uvw[:, 2:]


def draw_hand_2d(ax, j2d):
    for (a, b), c in zip(HAND_EDGES, FINGER_OF_EDGE):
        ax.plot(j2d[[a, b], 0], j2d[[a, b], 1], color=c, lw=2)
    ax.scatter(j2d[:, 0], j2d[:, 1], s=14, c="white", edgecolors="black", linewidths=0.6, zorder=3)


def show_rgb(ax, rgb, title=""):
    h, w = rgb.shape[1:]
    ax.imshow(rgb.permute(1, 2, 0).numpy())
    ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def visualize_sample(ds, sample):
    """RGB con mano e oggetti, depth, segmentazione, scena 3D. L'oggetto attivo e' in rosso."""
    rgb, depth, seg, K = sample["rgb"], sample["depth"].numpy(), sample["seg"].numpy(), sample["K"].numpy()
    ids, poses = sample["ycb_ids"].numpy(), sample["obj_poses"].numpy()
    j3d, j2d, m = sample["joint_3d"].numpy(), sample["joint_2d"].numpy(), sample["meta"]
    active, cmap = sample["active_idx"], plt.get_cmap("tab10")
    objs = [(ds.object_points_cam(int(c), p), "red" if k == active else cmap(k))
            for k, (c, p) in enumerate(zip(ids, poses))]

    fig = plt.figure(figsize=(20, 4.8))
    axes = [fig.add_subplot(1, 4, k) for k in (1, 2, 3)]
    ax3d = fig.add_subplot(1, 4, 4, projection="3d")

    show_rgb(axes[0], rgb, f"{m['sequence']} cam {m['serial']} frame {m['frame']}")
    for pts, c in objs:
        uv = project(pts, K)
        axes[0].scatter(uv[::4, 0], uv[::4, 1], s=1.5, color=c, alpha=0.5)
    if sample["hand_valid"]:
        draw_hand_2d(axes[0], j2d)

    vmax = np.percentile(depth[depth > 0], 98) if (depth > 0).any() else 1
    im = axes[1].imshow(np.where(depth > 0, depth, np.nan), cmap="turbo", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.02, label="m")
    axes[1].set_title("Depth", fontsize=9)
    axes[1].axis("off")

    show_rgb(axes[2], rgb, "Segmentazione (255 = mano)")
    axes[2].imshow(np.ma.masked_where(seg == 0, seg), cmap="nipy_spectral", vmin=0, vmax=255, alpha=0.6)

    everything = [p for p, _ in objs]
    for pts, c in objs:
        ax3d.scatter(pts[::6, 0], pts[::6, 2], -pts[::6, 1], s=1.5, color=c, alpha=0.5)
    if sample["hand_valid"]:
        everything.append(j3d)
        for (a, b), c in zip(HAND_EDGES, FINGER_OF_EDGE):
            e = j3d[[a, b]]
            ax3d.plot(e[:, 0], e[:, 2], -e[:, 1], color=c, lw=2)
    allp = np.concatenate(everything)
    c, r = allp.mean(0), np.ptp(allp, axis=0).max() / 2
    ax3d.set(xlim=(c[0] - r, c[0] + r), ylim=(c[2] - r, c[2] + r), zlim=(-c[1] - r, -c[1] + r),
             xlabel="x", ylabel="z", zlabel="-y")
    name = YCB_CLASSES[int(ids[active])] if active >= 0 else "nessuno"
    ax3d.set_title(f"afferrato: {YCB_CLASSES[int(ids[sample['grasp_idx']])]}\nattivo: {name} | "
                   f"d_min {sample['min_dist'] * 100:.1f} cm | mano {m['mano_side']}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_contact(ds, sample_idx=0):
    """Distanza mano-oggetti lungo la sequenza del campione: serve a controllare la soglia."""
    seq, serial, _ = ds.samples[sample_idx]
    meta = ds.seq_meta[seq]
    frames, dist = [], []
    for s in ds.samples:
        if s[:2] != (seq, serial):
            continue
        with np.load(ds._label_path(s)) as lab:
            j, poses = lab["joint_3d"][0], lab["pose_y"]
        if not np.all(j == -1):
            frames.append(s[2])
            dist.append(ds.object_distances(j, meta["ycb_ids"], poses))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (cid, d) in enumerate(zip(meta["ycb_ids"], np.array(dist).T)):
        ax.plot(frames, d * 100, lw=3 if k == meta["ycb_grasp_ind"] else 1, label=YCB_CLASSES[cid])
    ax.axhline(ds.contact_thresh * 100, color="k", ls="--", lw=1, label="soglia di contatto")
    ax.set(xlabel="frame", ylabel="distanza mano-oggetto [cm]", ylim=(0, None),
           title=f"{seq.name} (in grassetto l'oggetto afferrato)")
    ax.legend(fontsize=8)
    return fig


def visualize_augmentation(base, transform, idx=0, n=4):
    """Originale e n versioni aumentate dello stesso campione."""
    s = base[idx]
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 3.4))
    for k, ax in enumerate(axes):
        show_rgb(ax, s["rgb"] if k == 0 else transform(s["rgb"]), "originale" if k == 0 else f"aug {k}")
        if s["hand_valid"]:
            draw_hand_2d(ax, s["joint_2d"].numpy())
    fig.tight_layout()
    return fig


def visualize_batch(batch):
    fig, axes = plt.subplots(1, len(batch["rgb"]), figsize=(4 * len(batch["rgb"]), 3.4), squeeze=False)
    for k, ax in enumerate(axes[0]):
        show_rgb(ax, batch["rgb"][k], f"contatto: {bool(batch['has_contact'][k])}")
        if batch["hand_valid"][k]:
            draw_hand_2d(ax, batch["joint_2d"][k].numpy())
    fig.tight_layout()
    return fig


def dataset_stats(ds, n=300, seed=0):
    idxs = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    rows = [ds[i] for i in idxs]
    hand = np.mean([r["hand_valid"] for r in rows])
    contact = np.mean([r["has_contact"] for r in rows])
    other = sum(r["has_contact"] and r["active_idx"] != r["grasp_idx"] for r in rows)
    print(f"{len(ds)} frame totali, statistiche su {len(rows)}: mano annotata {hand:.1%} | "
          f"con oggetto attivo {contact:.1%} | attivo diverso dall'afferrato: {other}")
