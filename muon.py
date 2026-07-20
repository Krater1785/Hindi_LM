"""Muon optimizer (Momentum Orthogonalized by Newton-Schulz).

Pure PyTorch / stdlib. No external deps, CPU-friendly.

Muon idea: keep an SGD-momentum buffer per weight *matrix*, then replace the
update by the nearest orthogonal matrix (U V^T of its SVD) approximated with a
few Newton-Schulz iterations -- so every singular direction gets a step of
equal size instead of the gradient's lopsided spectrum. Only for 2D hidden
weights; embeddings / norms / biases must be handled by a normal optimizer
(AdamW) because orthogonalization is meaningless for them.

Reference: Keller Jordan, "Muon: An optimizer for hidden layers" (2024).
Quintic Newton-Schulz coefficients (3.4445, -4.7750, 2.0315) tuned so the
iteration pushes all singular values toward 1.
"""
import torch


def _zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Approximate the orthogonal factor of G (2D) via quintic Newton-Schulz.

    Runs in float32 on CPU. Iterates on a spectrally-normalized matrix so the
    singular values converge toward 1; returns a matrix with ~orthonormal rows
    (or columns for wide matrices)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transpose = G.size(0) > G.size(1)
    if transpose:                       # work on the "fat" orientation
        X = X.t()
    X = X / (X.norm() + eps)            # spectral pre-normalization
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.t()
    return X


class Muon(torch.optim.Optimizer):
    """Muon for 2D matrix params only. Pair with AdamW for everything else."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            mom = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "Muon params must be 2D matrices"
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom) if group["nesterov"] else buf
                upd = _zeropower_via_newtonschulz5(upd, group["ns_steps"])
                # scale so the RMS of the update matches AdamW-ish magnitude
                # regardless of matrix shape (Keller Jordan's fan-out factor)
                upd = upd * max(1.0, g.size(0) / g.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(upd, alpha=-group["lr"])
        return loss