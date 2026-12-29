"""Mesh MANO di riferimento: da pose_m e betas di DexYCB a 778 vertici e 21 joint."""
import torch
from torch import nn

# Vertici usati come punte (pollice ... mignolo) nei joint di DexYCB, che vengono da manopth.
# smplx, e quindi HaMeR, ne usa altri: senza correzione le punte sarebbero definite in modo diverso.
TIP_VERTS = {"right": [745, 317, 444, 556, 673], "left": [745, 317, 445, 556, 673]}
TIP_JOINTS = [4, 8, 12, 16, 20]
# 16 joint MANO + 5 punte -> ordine di DexYCB: polso, poi 4 joint per dito dal pollice al mignolo
_ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


class DexYCBMano(nn.Module):
    """mano_dir: cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl, gia' preparati da hamer_setup.

    Per la sinistra non va applicata la correzione di `shapedirs` che si trova spesso online:
    DexYCB e' stato annotato con il file originale.
    """

    def __init__(self, mano_dir):
        super().__init__()
        import smplx
        self.layers = nn.ModuleDict({
            side: smplx.MANO(str(mano_dir), is_rhand=side == "right", use_pca=False,
                             num_pca_comps=45, flat_hand_mean=False)
            for side in ("right", "left")})
        # Coefficienti PCA -> axis-angle lo facciamo qui: con 45 componenti smplx ignora use_pca=True
        # e leggerebbe i coefficienti come angoli (errore di circa 20 mm sui joint).
        for side, layer in self.layers.items():
            self.register_buffer(f"pca_{side}", torch.tensor(layer.np_hand_components).float())
        self.requires_grad_(False)

    def faces(self, side):
        return self.layers[side].faces

    def forward(self, pose, trans, betas, sides):
        """pose (B, 48), trans (B, 3), betas (B, 10), sides lista di "right"/"left".
        Ritorna vertici (B, 778, 3) e joint (B, 21, 3) nel frame camera, in metri."""
        verts = pose.new_zeros(len(pose), 778, 3)
        joints = pose.new_zeros(len(pose), 21, 3)
        for side, layer in self.layers.items():
            idx = [i for i, s in enumerate(sides) if s == side]
            if not idx:
                continue
            out = layer(global_orient=pose[idx, :3], hand_pose=pose[idx, 3:] @ getattr(self, f"pca_{side}"),
                        betas=betas[idx], transl=trans[idx])
            v = out.vertices
            verts[idx] = v
            joints[idx] = torch.cat([out.joints[:, :16], v[:, TIP_VERTS[side]]], 1)[:, _ORDER]
        return verts, joints
