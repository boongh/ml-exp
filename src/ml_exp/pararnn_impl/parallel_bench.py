"""Shared recurrence and timing for the sequential and two parallel solvers."""

import math
from time import perf_counter

import torch
from torch import Tensor, tanh

from .parallel_solver_naive import solve_h_para as solve_h_para_naive
from .parallel_solver_optim import solve_h_para as solve_h_para_optim
from .sequential_solver import solve_h_seq

reps = 20
warmup_rounds = 10
device_name = "cuda" if torch.cuda.is_available() else "cpu"

state_size = 5
input_size = 5
seq_len = 2**12
max_iter = 7

alpha = torch.tensor([1.0 / math.e], device=device_name)
W_h = torch.nn.Parameter(torch.randn(state_size, device=device_name) * 0.1)
W_x = torch.nn.Linear(input_size, state_size).to(device_name)
b = torch.rand(state_size, device=device_name)


def RNN_F(h, x) -> Tensor:
    return (1 - alpha) * h + alpha * tanh(W_h * h + W_x(x) + b)


def RNN_linearize(h, x) -> tuple[Tensor, Tensor]:
    """Evaluate the recurrence and its analytic Jacobian diagonal together."""
    t = tanh(W_h * h + W_x(x) + b)
    f = (1 - alpha) * h + alpha * t
    J = (1 - alpha) + alpha * (1 - t**2) * W_h
    return f, J


@torch.no_grad()
def solver_bench():
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.zeros(state_size, device=device_name)
    inputs = torch.randn(seq_len, input_size, generator=generator).to(device_name)

    solvers = {
        "Sequential": lambda: solve_h_seq(hidden_states, inputs, RNN_F),
        "Parallel naive": lambda: solve_h_para_naive(
            hidden_states, inputs, RNN_F, max_iter=max_iter
        ),
        "Parallel optim": lambda: solve_h_para_optim(
            hidden_states, inputs, RNN_linearize, max_iter=max_iter
        ),
    }
    for _ in range(warmup_rounds):
        for solve in solvers.values():
            solve()

    results = {}
    for name, solve in solvers.items():
        if inputs.is_cuda:
            torch.cuda.synchronize(inputs.device)
        start = perf_counter()
        for _ in range(reps):
            result = solve()
        if inputs.is_cuda:
            torch.cuda.synchronize(inputs.device)
        seconds = (perf_counter() - start) / reps
        results[name] = result if name == "Sequential" else result[0]
        print(f"Mean {name.lower()} time: {seconds:.6f} s")

    reference = results["Sequential"]
    for name, h in results.items():
        if name == "Sequential":
            continue
        print(f"{name} agrees:", torch.allclose(h, reference))
        print(f"{name} max absolute error:", (h - reference).abs().max().item())


if __name__ == "__main__":
    solver_bench()
