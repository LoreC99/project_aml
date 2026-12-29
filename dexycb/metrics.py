"""Metriche 3D della mano (tabelle 1 e 2 della traccia).

Ingressi in metri, nel frame camera; errori in mm. Le funzioni danno un valore per frame: la
metrica finale e' la media sui frame, e si puo' calcolare anche su un sottoinsieme.
"""
import torch

AUC_MAX_MM = 50.0
AUC_STEPS = 100  # come nel codice di valutazione ufficiale di DexYCB


def procrustes_align(pred, gt):
    """Porta pred (B, N, 3) su gt con la similitudine (scala, rotazione, traslazione) ottima."""
    mu_p, mu_g = pred.mean(1, keepdim=True), gt.mean(1, keepdim=True)
    p, g = pred - mu_p, gt - mu_g
    U, S, Vt = torch.linalg.svd(p.transpose(1, 2) @ g)
    # se la soluzione e' una riflessione si inverte l'asse meno importante
    sign = torch.ones_like(S)
    sign[:, -1] = torch.sign(torch.linalg.det(U @ Vt))
    R = (U * sign[:, None]) @ Vt  # per vettori riga: p @ R
    scale = (S * sign).sum(1) / p.square().sum((1, 2))
    return scale[:, None, None] * (p @ R) + mu_g


def point_errors(pred, gt):
    """Distanza euclidea di ogni punto, in mm: (B, N)."""
    return (pred - gt).norm(dim=-1) * 1000


def auc(err_mm):
    """Area normalizzata sotto la curva PCK tra 0 e 50 mm, per frame: (B,)."""
    thr = torch.linspace(0, AUC_MAX_MM, AUC_STEPS, dtype=err_mm.dtype, device=err_mm.device)
    pck = torch.stack([(err_mm <= t).to(err_mm.dtype).mean(1) for t in thr], dim=1)
    return torch.trapezoid(pck, thr, dim=1) / AUC_MAX_MM


def hand_metrics(pred_verts, pred_joints, gt_verts, gt_joints):
    """Dizionario {metrica: (B,)}. Vertici (B, 778, 3), joint (B, 21, 3) con il polso in posizione 0.

    MPVPE/MPJPE  errore assoluto nel frame camera
    RRV/RRJ      dopo aver sottratto a ciascuna mano il proprio polso
    PAV/PAJ      dopo l'allineamento di Procrustes
    AUCV/AUCJ    AUC dell'errore assoluto; _RR e _PA sono le stesse dopo l'allineamento
    """
    pred_verts, pred_joints, gt_verts, gt_joints = (
        x.double() for x in (pred_verts, pred_joints, gt_verts, gt_joints))
    pred_root, gt_root = pred_joints[:, :1], gt_joints[:, :1]
    out = {}
    for s, mean_name, pred, gt in (("V", "MPVPE", pred_verts, gt_verts),
                                   ("J", "MPJPE", pred_joints, gt_joints)):
        absolute = point_errors(pred, gt)
        relative = point_errors(pred - pred_root, gt - gt_root)
        aligned = point_errors(procrustes_align(pred, gt), gt)
        out[mean_name] = absolute.mean(1)
        out[f"RR{s}"] = relative.mean(1)
        out[f"PA{s}"] = aligned.mean(1)
        out[f"AUC{s}"] = auc(absolute)
        out[f"AUC{s}_RR"] = auc(relative)
        out[f"AUC{s}_PA"] = auc(aligned)
    return out
