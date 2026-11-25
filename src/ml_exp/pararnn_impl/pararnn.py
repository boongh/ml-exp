import math
from time import perf_counter

import torch
from torch import Tensor, tanh

reps = 20

device_name = "cuda" if torch.cuda.is_available() else "cpu"
torch.no_grad()

state_size = 5
input_size = 5
seq_len = 2**12
max_iter = 5

alpha = torch.Tensor([1.0 / math.e]).to(device_name)
W_h = torch.nn.Parameter(torch.randn(state_size) * 0.1).to(device_name)
W_x = torch.nn.Linear(input_size, state_size).to(device_name)
b = torch.rand(state_size).to(device_name)


def RNN_F(h, x) -> Tensor:
    return (1 - alpha) * h + alpha * tanh(W_h * h + W_x(x) + b)


def RNN_dh(h, x) -> Tensor:
    return (1 - alpha) + alpha * (1 - tanh(W_h * h + W_x(x) + b) ** 2) * W_h


# Sequential solver common


def solve_h_para(h_0, x, *, tolerance=None, max_iter=None | int):
    steps = []
    h_init = torch.zeros(x.shape[0], h_0.shape[-1]).to(device_name)
    if type(max_iter) == int:
        for _ in range(max_iter):
            steps.append(h_init)
            r = resolve_delta_h(h_init, x, h_0)
            h_init = h_init + r
    return h_init, torch.stack(steps).to(device_name)


def solve_h_seq(h_0, x):
    """Resolve each hidden state in time order, starting from h_0."""
    h = h_0
    states = []
    for x_t in x:
        h = RNN_F(h, x_t)
        states.append(h)
    if not states:
        return h_0.new_empty((0, *h_0.shape))
    return torch.stack(states).to(device_name)


def residual(h_1, x, h_2) -> Tensor:
    return RNN_F(h_1, x) - h_2


def resolve_delta_h(h, x, h0):
    # (1 - alpha) * h + alpha * tanh(W_h * h + W_x(x) + b)
    h_prev = torch.cat((h0[None], h[:-1]))
    t = tanh(W_h * h_prev + W_x(x) + b)
    r: Tensor = (1 - alpha) * h_prev + alpha * t - h

    J: Tensor = (1 - alpha) + alpha * (
        1 - t**2
    ) * W_h  # Compute Jacobian directly without jacfwd
    # Since this specific recurrence has diagonal jacobian
    # it is equivalent to element wise multiplication

    # Parallel scan
    #
    T, i = J.size(dim=0), 1
    while i < T:
        r = torch.cat((r[:i], (J[i:] * r[:-i]).squeeze(-1) + r[i:]), dim=0)
        J = torch.cat((J[:i], (J[i:] * J[:-i])), dim=0)
        i *= 2
    return r


def resolve_h():
    # A local generator keeps the example reproducible without changing the
    # random state used by the rest of the application.
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.zeros(state_size).to(device_name)
    inputs = torch.randn(seq_len, input_size, generator=generator).to(device_name)

    for _ in range(10):
        solve_h_para(hidden_states, inputs, max_iter=max_iter)
        solve_h_seq(hidden_states, inputs)

    if inputs.is_cuda:
        torch.cuda.synchronize(inputs.device)

    print("Start parallel test")
    start = perf_counter()
    for _ in range(reps):
        h_pararell_resolved, steps = solve_h_para(
            hidden_states, inputs, max_iter=max_iter
        )
    if inputs.is_cuda:
        torch.cuda.synchronize(inputs.device)
    parallel_seconds = (perf_counter() - start) / reps

    print("Start sequential test")
    start = perf_counter()
    for _ in range(reps):
        h_sequential_resolved = solve_h_seq(hidden_states, inputs)
    if inputs.is_cuda:
        torch.cuda.synchronize(inputs.device)
    sequential_seconds = (perf_counter() - start) / reps
    print("Sequential:", h_sequential_resolved)
    print("Parallel:", h_pararell_resolved)
    print("Parallel steps: ", steps)
    print("Results agree:", torch.allclose(h_pararell_resolved, h_sequential_resolved))
    print("Error: ", sum(h_sequential_resolved - h_pararell_resolved))
    print(f"Mean parallel time: {parallel_seconds:.6f} s")
    print(f"Mean sequential time: {sequential_seconds:.6f} s")
