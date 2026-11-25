"""Sequential reference for a supplied recurrent function."""

import torch


def solve_h_seq(h_0, x, rnn_f):
    """Return all hidden states for rnn_f(h_previous, x_t)."""
    h = h_0
    states = []
    for x_t in x:
        h = rnn_f(h, x_t)
        states.append(h)
    if not states:
        return h_0.new_empty((0, *h_0.shape))
    return torch.stack(states)
