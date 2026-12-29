import numpy as np
import torch

from dexycb.mano import TIP_JOINTS, TIP_VERTS
from hamer_eval import CROP, crop_hand, hand_box, project, to_camera_frame

K = torch.tensor([[[610.0, 0, 320], [0, 612.0, 240], [0, 0, 1]]])


def test_box_uses_visible_width():
    center, size = hand_box(np.array([[100.0, 100], [160, 140]]))
    assert center.tolist() == [130, 120] and size == 2 * 60 * 256 / 192


def test_crop_center_and_flip():
    img = np.zeros((480, 640, 3), np.float32)
    img[195:206, 315:326] = 1  # quadrato a destra del centro del ritaglio
    for flip in (False, True):
        out = crop_hand(img, np.array([300.0, 200.0]), 128.0, flip)[..., 0]
        ys, xs = np.nonzero(out > 0.5)
        assert abs(ys.mean() - CROP / 2) < 1
        assert abs(xs.mean() - (CROP / 2 + (-40 if flip else 40))) < 1


def test_camera_projection_matches_crop():
    """Un punto proiettato con K deve cadere dove lo mette la camera del ritaglio di HaMeR."""
    torch.manual_seed(0)
    joints = torch.randn(2, 21, 3) * 0.04
    joints[..., 2] = 0  # mano piatta: la prospettiva non conta
    verts = torch.zeros(2, 778, 3)
    for i, side in enumerate(("right", "left")):
        verts[i, TIP_VERTS[side]] = joints[i, TIP_JOINTS]
    s, tx, ty = 8.0, 0.01, -0.02
    cam = torch.tensor([[s, tx, ty]] * 2)
    center, size = torch.tensor([[400.0, 150.0]] * 2), torch.tensor([200.0, 200.0])
    _, j = to_camera_frame(verts, joints, cam, center, size, K.expand(2, 3, 3), ["right", "left"])
    uv = project(j, K.expand(2, 3, 3))
    in_crop = s / 2 * (joints[..., :2] + torch.tensor([tx, ty]))  # in [-0.5, 0.5]
    for i, sign in enumerate((1, -1)):  # la sinistra e' specchiata
        expected = center[i] + size[i] * in_crop[i] * torch.tensor([sign, 1.0])
        assert (uv[i] - expected).abs().max() < 0.5  # fx e fy diversi: scarto residuo dello 0.3%
