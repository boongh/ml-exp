import torch
from torch import Tensor


class LeakyTanhLinearize(torch.nn.Module):
    """A linearization of the leaky tanh RNN recurrence."""

    def __init__(
        self,
        input_size,
        state_size,
    ):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.tensor(0.5))
        self.W_h = torch.nn.Parameter(torch.randn(state_size))
        self.lin_x = torch.nn.Linear(input_size, state_size)

    def forward(self, h: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate the recurrence and its analytic Jacobian diagonal together."""
        # Bounding w_h and alpha value
        w_h = torch.tanh(self.W_h)  # Between -1 and 1
        alpha = torch.sigmoid(self.alpha)  # Between 0 and 1

        t = torch.tanh(w_h * h + self.lin_x(x))
        f = (1 - alpha) * h + alpha * t
        J = (1 - alpha) + alpha * (1 - t**2) * w_h
        return f, J
