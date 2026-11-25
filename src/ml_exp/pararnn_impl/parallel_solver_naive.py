"""Dense autodiff Jacobian scan from commit e925149."""

import torch
from torch.func import jacfwd, vmap


def resolve_delta_h(h, x, h0, rnn_f):
    h_prev = torch.cat((h0[None], h[:-1]))
    J = vmap(jacfwd(rnn_f, argnums=0))(h_prev, x)
    r = vmap(rnn_f)(h_prev, x) - h

    T, i = J.size(dim=0), 1
    while i < T:
        r = torch.cat((r[:i], (J[i:] @ r[:-i, :, None]).squeeze(-1) + r[i:]), dim=0)
        J = torch.cat((J[:i], J[i:] @ J[:-i]), dim=0)
        i *= 2
    return r


def solve_h_para(h_0, x, rnn_f, *, max_iter=5):
    """Return the solution and hidden-state estimates before each iteration."""
    steps = []
    h = h_0.new_zeros((x.shape[0], *h_0.shape))
    for _ in range(max_iter):
        steps.append(h)
        h = h + resolve_delta_h(h, x, h_0, rnn_f)
    history = torch.stack(steps) if steps else h.new_empty((0, *h.shape))
    return h, history
