"""Bitcode distributions for the flat joint models, in the same format as `bitcodes`."""


import torch

from mtl.paths import ROOT

FLAT = ROOT / "data/20260827_flat_joint_100tasks"
OUT = ROOT / "data/bitcodes_NPsweep_varnorm"


@torch.no_grad()
def rollout_flat(state, inputs, L):
    """PLRNN.forward (multi_task_training/rnn_model.py:49-88) returning pre-activation z_all."""
    A, W, h, C = state["A"], state["W"], state["h"], state["C"]
    B, T, _ = inputs.shape
    M = W.shape[0]
    z = torch.zeros(B, M)
    z_all = torch.empty(B, T, M)
    for t in range(T):
        if L > 0:
            z_nl, z_lat = z[:, :-L], z[:, -L:]
            z_combined = torch.cat([z_nl, torch.relu(z_lat)], dim=1)
            z_update = torch.cat([torch.zeros_like(z_nl), A * z_lat], dim=1)
        else:
            z_combined, z_update = z, torch.zeros_like(z)
        z = z_update + z_combined @ W.T + inputs[:, t] @ C.T + h
        z_all[:, t] = z
    return z_all
