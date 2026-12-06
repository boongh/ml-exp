from collections.abc import Callable

import torch
from torch import vmap
from torch._higher_order_ops.associative_scan import associative_scan
from torch.func import jacfwd


def naive_linearizer(
    h, x, recurrence: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the recurrence and its analytic Jacobian diagonal together."""
    J = vmap(jacfwd(recurrence, argnums=0))(h, x)
    f = vmap(recurrence)(h, x)

    return f, J


def parallel_linear_scan(a, b):
    """Solve y[t] = a[t] * y[t-1] + b[t] along dim=0 (with y[-1] = 0)."""
    T, i = a.size(0), 1
    while i < T:
        b = torch.cat((b[:i], a[i:] * b[:-i] + b[i:]), dim=0)
        a = torch.cat((a[:i], a[i:] * a[:-i]), dim=0)
        i *= 2
    return b


def pybuiltin_parallel_linear_scan(a, b):
    """Solve y[t] = a[t] * y[t-1] + b[t] along dim=0 with PyTorch's eager scan."""
    if a.size(0) == 0:
        return b

    def compose(left, right):
        a_left, b_left = left
        a_right, b_right = right
        return a_right * a_left, a_right * b_left + b_right

    _, y = associative_scan(compose, (a, b), dim=0, combine_mode="generic")
    return y


def resolve_delta_h(h, x, h0, linearize):
    """Associative parallel scan to compute the residuals from Jacobian diagonals."""
    h_prev = torch.cat((h0[None], h[:-1]))
    f, J = linearize(h_prev, x)
    r = f - h

    return pybuiltin_parallel_linear_scan(J, r)
    # T, i = J.size(dim=0), 1
    # while i < T:
    #     r = torch.cat((r[:i], J[i:] * r[:-i] + r[i:]), dim=0)
    #     J = torch.cat((J[:i], J[i:] * J[:-i]), dim=0)
    #     i *= 2
    # return r


def solve_h_para(
    h_0, x, linearize=naive_linearizer, *, max_iter=3, min_delta=1e-5
) -> torch.Tensor:
    """Use linearize(h, x) -> (rnn_f(h, x), Jacobian diagonal), both [T, H]."""
    # steps = []
    h = h_0.new_zeros((x.shape[0], *h_0.shape))
    for _ in range(max_iter):
        # steps.append(h)
        delta_h = resolve_delta_h(h, x, h_0, linearize)
        h = h + delta_h
        # if delta_h.abs().max() < min_delta:
        #     break

    # history = torch.stack(steps) if steps else h.new_empty((0, *h.shape))
    return h
