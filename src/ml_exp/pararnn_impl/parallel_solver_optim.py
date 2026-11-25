"""Parallel scan storing only the diagonal of the hidden-state Jacobian."""

import torch


def resolve_delta_h(h, x, h0, linearize):
    h_prev = torch.cat((h0[None], h[:-1]))
    f, J = linearize(h_prev, x)
    r = f - h

    T, i = J.size(dim=0), 1
    while i < T:
        r = torch.cat((r[:i], J[i:] * r[:-i] + r[i:]), dim=0)
        J = torch.cat((J[:i], J[i:] * J[:-i]), dim=0)
        i *= 2
    return r


def solve_h_para(h_0, x, linearize, *, max_iter=5):
    """Use linearize(h, x) -> (rnn_f(h, x), Jacobian diagonal), both [T, H]."""
    steps = []
    h = h_0.new_zeros((x.shape[0], *h_0.shape))
    for _ in range(max_iter):
        steps.append(h)
        h = h + resolve_delta_h(h, x, h_0, linearize)
    history = torch.stack(steps) if steps else h.new_empty((0, *h.shape))
    return h, history
