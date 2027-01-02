"""Test su un mini-dataset sintetico: non servono i 12 GB di DexYCB."""
import numpy as np
import pytest
import torch
from PIL import Image

from dexycb import DexYCBDataset, collate_fn, make_datasets, train_transform
from dexycb.contact import CACHE_NAME, compute_contact_distances, build_mesh, hand_object_distances


@pytest.fixture
def root(tmp_path):
    (tmp_path / "calibration/intrinsics").mkdir(parents=True)
    (tmp_path / "calibration/mano_x").mkdir()
    (tmp_path / "calibration/mano_x/mano.yml").write_text("betas:" + "\n- 0.5" * 10)
    # come nei file veri: il tag python/tuple fa fallire yaml.safe_load
    (tmp_path / "calibration/intrinsics/cam_640x480.yml").write_text(
        "color: {fx: 600.0, fy: 601.0, ppx: 310.0, ppy: 245.0}\nextrinsics: !!python/tuple\n- 1.0\n- 0.0\n")
    for name in ("002_master_chef_can", "003_cracker_box"):
        (tmp_path / "models" / name).mkdir(parents=True)
        (tmp_path / "models" / name / "textured_simple.obj").write_text("v 0 0 0\nv 0 0.001 0\nv 0 0 0.001\nf 1/1 2/2 3/3\n")

    # oggetto 0 (afferrato) in x=0, oggetto 1 in x=0.5
    poses = np.zeros((2, 3, 4), np.float32)
    poses[:, :, :3] = np.eye(3)
    poses[:, 2, 3] = 1
    poses[1, 0, 3] = 0.5
    # frame: 0 mano assente, 1 vicina ma non a contatto (8 mm), 2 tocca ogg. 0, 3 tocca ogg. 1
    hand_x = [None, -0.008, -0.002, 0.498]
    for s in range(10):
        cam = tmp_path / "subj" / f"seq{s}" / "cam"
        cam.mkdir(parents=True)
        (cam.parent / "meta.yml").write_text(
            "ycb_ids: [1, 2]\nycb_grasp_ind: 0\nmano_sides: [right]\nmano_calib: [x]\n")
        for i, x in enumerate(hand_x):
            j = np.full((1, 21, 3), -1, np.float32) if x is None else np.tile([x, 0, 1], (1, 21, 1))
            pose_m = np.zeros((1, 51), np.float32)
            pose_m[0, 48:] = [x or 0, 0, 1]
            np.savez(cam / f"labels_{i:06d}.npz", seg=np.zeros((48, 64), np.uint8), pose_y=poses,
                     pose_m=pose_m, joint_3d=j.astype(np.float32),
                     joint_2d=np.zeros((1, 21, 2), np.float32))
            Image.new("RGB", (64, 48), (100, 150, 200)).save(cam / f"color_{i:06d}.jpg")
            depth = np.full((48, 64), 800, np.uint16)
            depth[0, 0] = 65535
            Image.fromarray(depth).save(cam / f"aligned_depth_to_color_{i:06d}.png")
    np.savez(tmp_path / CACHE_NAME, **compute_contact_distances(tmp_path, fake_mano))
    return tmp_path


def fake_mano(pose, trans, betas, sides):
    """Mano ridotta a un punto: i file MANO hanno una licenza e nei test non ci sono."""
    return trans[:, None].expand(-1, 778, 3), trans[:, None].expand(-1, 21, 3)


fake_mano.faces = lambda side: np.array([[0, 1, 2]])


def test_active_object(root):
    ds = DexYCBDataset(root, split="all")
    by_frame = {ds.samples[i][2]: ds[i] for i in range(4)}
    assert [by_frame[i]["active_idx"] for i in range(4)] == [-1, -1, 0, 1]
    assert not by_frame[0]["hand_valid"]


@pytest.mark.parametrize("frames,n", [("all", 40), ("hand", 30), ("contact", 20)])
def test_frame_filter(root, frames, n):
    assert len(DexYCBDataset(root, split="all", frames=frames)) == n


def test_intrinsics_and_depth(root):
    s = DexYCBDataset(root, split="all")[0]
    assert s["K"][0].tolist() == [600, 0, 310] and s["K"][1].tolist() == [0, 601, 245]
    assert s["depth"][0, 0] == 0 and s["depth"][1, 1] == pytest.approx(0.8)


def test_missing_distances_ask_for_mano(root):
    (root / CACHE_NAME).unlink()
    with pytest.raises(FileNotFoundError, match="mano_dir"):
        DexYCBDataset(root)


def test_distance_to_surface_with_rotated_object():
    # quadrato 20x20 cm con soli 4 vertici, ruotato e spostato; mano a 3 mm dal suo centro
    verts = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0.1, 0.1, 0], [-0.1, 0.1, 0]])
    obj = verts, build_mesh(verts, np.array([[0, 1, 2], [0, 2, 3]]))
    R, t = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]]), np.array([0.1, 0.2, 0.9])
    hand = np.array([[0, 0, 0.003], [0, 0, 0.05], [0.01, 0, 0.05]]) @ R.T + t
    poses = np.stack([np.column_stack([R, t]), np.zeros((3, 4))])
    d = hand_object_distances(hand, np.array([[0, 1, 2]]), poses, [obj, obj])
    assert d[0] == pytest.approx(0.003, abs=1e-6) and np.isinf(d[1])


def test_missing_models_is_an_error(root):
    (root / "models").rename(root / "altrove")
    with pytest.raises(FileNotFoundError, match="models"):
        DexYCBDataset(root)


def test_splits_disjoint_and_aug_only_on_train(root):
    dss = make_datasets(root)
    seqs = {k: {s[0] for s in d.samples} for k, d in dss.items()}
    assert [len(seqs[k]) for k in ("train", "val", "test")] == [8, 1, 1]
    assert len(set.union(*seqs.values())) == 10
    assert dss["train"].transform and not dss["val"].transform and not dss["test"].transform


def test_augmentation_keeps_shape_and_range():
    torch.manual_seed(0)
    x = torch.rand(3, 48, 64)
    outs = [train_transform()(x) for _ in range(20)]
    assert all(o.shape == x.shape and o.min() >= 0 and o.max() <= 1 for o in outs)
    assert any(not torch.equal(o, x) for o in outs)


def test_batch(root):
    ds = DexYCBDataset(root, split="all")
    b = collate_fn([ds[0], ds[2]])
    assert b["rgb"].shape == (2, 3, 48, 64) and b["has_contact"].tolist() == [False, True]
