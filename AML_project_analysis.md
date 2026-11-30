# AML Project — DexYCB HOI: Code Analysis & Data Augmentation

## 1 — Existing code (Parte 1 già scritta)

The mandatory Part 1 is complete inside **Cell 3** of `Progetto_AML.ipynb`. It provides:

| Component | Description |
|---|---|
| `YCB_CLASSES` | Dictionary mapping YCB object IDs (1–21) to name strings |
| `HAND_EDGES` | 20 edges of the hand kinematic tree (21 joints) |
| `DexYCBDataset` | PyTorch `Dataset` subclass for the DexYCB dataset |
| `collate_fn` | Custom collate function for `DataLoader` |
| `visualize_sample()` | 4-panel figure: RGB+2D joints, Depth, Segmentation, 3D point cloud |
| `dataset_stats()` | Quick statistics on hand-valid / contact rates |
| `main()` | Argparse entry point, also callable from Colab |

### `DexYCBDataset.__getitem__` output keys

```
rgb        – (3, H, W) float32 tensor in [0,1]
depth      – (H, W)   float32 tensor [metres]
seg        – (H, W)   int64 tensor (0=BG, 1-21=YCB object, 255=hand)
K          – (3, 3)   camera intrinsics matrix
joint_3d   – (21, 3)  3D joint positions in camera frame [m]
joint_2d   – (21, 2)  2D joint projections in image plane [px]
mano_pose  – (48,)    MANO pose parameters
mano_trans – (3,)     MANO global translation
hand_valid – bool
ycb_ids    – (N_obj,) object class IDs present in the scene
obj_poses  – (N_obj, 3, 4) object pose matrices [R|t]
grasp_idx  – int      index of the grasped object in ycb_ids
active_idx – int      index of object in contact with hand (-1 = none)
min_dist   – float    minimum hand-object distance [m]
meta       – dict     {subject, sequence, serial, frame, mano_side}
```

> [!NOTE]
> `active_idx` requires the 3D mesh models to be loaded (folder `models/`). Without them it is always −1, but the rest of the pipeline is fully functional.

---

## 2 — Data Augmentation (Parte 1 – nuovo Cell 5)

The augmentation code was added as **Cell 5** (immediately after the `main()` call in Cell 4).

### Design principles

1. **Consistency**: every geometric transform is applied *jointly* to the RGB tensor, depth map, segmentation mask, and the 2D joint annotations — keeping them aligned.
2. **Layered pipeline**: photometric augmentations are split into PIL-level (applied inside `Dataset.__getitem__` before tensor conversion) and tensor-level (applied after).
3. **Lightweight wrapper**: `AugmentedDexYCBDataset` wraps any `DexYCBDataset` and is fully `DataLoader`-compatible via the existing `collate_fn`.
4. **Anatomical caution**: horizontal flip does **not** modify `joint_3d` or `mano_pose` because that would require swapping the hand chirality (left↔right), which is non-trivial. `joint_2d` and `K` are updated correctly.

### Augmentation catalogue

#### Photometric (PIL level — `ColorJitterAug`, `GaussianBlurAug`)

| Transform | Parameters | Probability |
|---|---|---|
| Color Jitter | brightness ±0.3, contrast ±0.3, saturation ±0.2, hue ±0.05 | 0.80 |
| Gaussian Blur | kernel 5×5, σ ∈ [0.1, 1.5] | 0.30 |

#### Photometric (tensor level — `GaussianNoiseAug`)

| Transform | Parameters | Probability |
|---|---|---|
| Additive Gaussian noise | σ = 0.02 | 0.40 |

#### Geometric (tensor level — applied to RGB + depth + seg + joint_2d + K)

| Transform | Parameters | Probability |
|---|---|---|
| Horizontal flip (`_apply_flip`) | — | 0.50 |
| Random Resized Crop (`_apply_crop`) | scale ∈ [0.75,1.0], ratio ∈ [0.9,1.1], centred on hand | 0.70 |
| Random Rotation (`_apply_rotation`) | angle ∈ [−15°, +15°] | 0.40 |
| Depth patch dropout (`_apply_depth_dropout`) | 1–5 patches, each ~5% of image area | 0.30 |

### Classes & functions

```python
# Main wrapper — drop-in replacement for DexYCBDataset in a DataLoader
AugmentedDexYCBDataset(base_dataset, p_flip=0.5, p_crop=0.7, p_rotate=0.4,
                        color_jitter=True, blur=True, noise=True,
                        depth_dropout=True)

# Individual augmentation helpers (reusable)
ColorJitterAug(brightness, contrast, saturation, hue, p)   # PIL
GaussianBlurAug(kernel_size, sigma, p)                      # PIL
GaussianNoiseAug(std, p)                                    # tensor

_apply_flip(sample)
_apply_crop(sample, crop_scale_range, crop_ratio_range)
_apply_rotation(sample, angle_range)
_apply_depth_dropout(sample, patch_ratio, n_patches_range, p)

# Visualisation utility
visualize_augmentation(ds_base, aug_ds, n_pairs=3, seed=42)
```

### Minimal usage example

```python
# (run after Cell 3 has executed so DexYCBDataset etc. are defined)

ds_train = DexYCBDataset("/content/dataset", split="train", stride=1)

aug_train = AugmentedDexYCBDataset(ds_train)   # all defaults

loader = DataLoader(aug_train, batch_size=8, shuffle=True,
                    num_workers=2, collate_fn=collate_fn)

# Visual sanity-check
visualize_augmentation(ds_train, aug_train, n_pairs=3)
```

---

## 3 — What still needs to be written (Parts 2+)

Based on a typical HOI project structure, the remaining mandatory parts likely include:

- **Part 2**: Model definition (e.g., CNN backbone for hand/object pose estimation)
- **Part 3**: Training loop with optimizer, loss, scheduler
- **Part 4**: Evaluation / test metrics (ADD, PCK, MPJPE, etc.)
- **Part 5**: Results analysis, ablation, qualitative visualisation

