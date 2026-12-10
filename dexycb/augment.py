"""Augmentation fotometrica: cambia solo i pixel, quindi le label 2D/3D restano valide."""
import torch
import torchvision.transforms as T


class GaussianNoise:
    def __init__(self, std=0.02):
        self.std = std

    def __call__(self, rgb):
        return (rgb + torch.randn_like(rgb) * self.std).clamp(0, 1)


def train_transform():
    """Da applicare al tensore RGB (3, H, W) in [0, 1], solo sul train."""
    return T.Compose([
        T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.05)], p=0.8),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        T.RandomApply([GaussianNoise(0.02)], p=0.4),
    ])
