import math

import pytest
import torch

from dexycb.metrics import auc, hand_metrics, procrustes_align


def rotation(axis, angle):
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


@pytest.fixture
def hand():
    torch.manual_seed(0)
    return (torch.randn(3, 778, 3, dtype=torch.float64) * 0.04,
            torch.randn(3, 21, 3, dtype=torch.float64) * 0.04)


def test_perfect_prediction(hand):
    m = hand_metrics(*hand, *hand)
    for k, v in m.items():
        # l'allineamento lascia errori ~1e-13, che non passano la soglia 0: AUC appena sotto 1
        assert v == pytest.approx([1.0 if "AUC" in k else 0.0] * 3, abs=0.006 if "AUC" in k else 1e-6), k


def test_translation_only_affects_absolute(hand):
    v, j = hand
    t = torch.tensor([0.0, 0.0, 0.03], dtype=torch.float64)
    m = hand_metrics(v + t, j + t, v, j)
    for k in ("MPVPE", "MPJPE"):
        assert m[k] == pytest.approx([30.0] * 3)
    for k in ("RRV", "PAV", "RRJ", "PAJ"):
        assert m[k] == pytest.approx([0.0] * 3, abs=1e-6)


def test_similarity_removed_only_by_procrustes(hand):
    v, j = hand
    R = rotation([1.0, 2.0, 3.0], 0.7)
    m = hand_metrics(1.2 * v @ R.T + 0.1, 1.2 * j @ R.T + 0.1, v, j)
    assert (m["RRV"] > 5).all() and (m["RRJ"] > 5).all()
    assert m["PAV"] == pytest.approx([0.0] * 3, abs=1e-6)
    assert m["PAJ"] == pytest.approx([0.0] * 3, abs=1e-6)


def test_procrustes_does_not_reflect(hand):
    _, j = hand
    mirrored = j * torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    assert (procrustes_align(mirrored, j) - j).norm(dim=-1).mean() > 0.005


def test_auc_values():
    err = torch.tensor([[0.0] * 4, [25.0] * 4, [80.0] * 4, [0.0, 0.0, 80.0, 80.0]])
    assert auc(err).tolist() == pytest.approx([1.0, 0.5, 0.0, 0.5], abs=0.01)
