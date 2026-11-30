from enum import Enum
from typing import Self

import torch
import torch.nn.functional as F
from torch._tensor import Tensor
from torch.func import vmap

from ml_exp.experiments.base_experimental import BaseExperimentalModel
from ml_exp.pararnn_impl.linearizer import LeakyTanhLinearize
from ml_exp.pararnn_impl.scan import parallel_linear_scan, solve_h_para
from ml_exp.pararnn_impl.sequential_solver import solve_h_seq
from ml_exp.rnn.rnn import RNN


class ParallelRNNHyperParam(Enum):
    """Hyperparameters for the parallelized RNN."""

    state_size = "STATE_SIZE"
    vocab_embedding_size = "VOCAB_EMBEDDING"
    hidden_size = "HIDDEN_SIZE"
    rnn_layer_count = "LAYERCOUNT"


class ParaSolveFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h0, x, linearize, max_iter, min_delta, *params):
        # h0: (B, S), x: (T, B, E)
        # Runs in no_grad -> zero Newton/scan intermediates saved!
        h = solve_h_para(h0, x, linearize, max_iter=max_iter, min_delta=min_delta)

        ctx.linearize = linearize
        ctx.save_for_backward(h0, x, h, *params)
        return h

    @staticmethod
    def backward(ctx, *args):
        h0, x, h, *params = ctx.saved_tensors
        linearize = ctx.linearize
        grad_h = args[0]

        if h.size(0) == 0:
            grad_h0 = torch.zeros_like(h0) if ctx.needs_input_grad[0] else None
            grad_x = torch.zeros_like(x) if ctx.needs_input_grad[1] else None
            grad_params = [
                torch.zeros_like(param) if need else None
                for param, need in zip(params, ctx.needs_input_grad[5:])
            ]
            return grad_h0, grad_x, None, None, None, *grad_params

        # 1. Evaluate f and diagonal Jacobian J once across all T timesteps.
        with torch.enable_grad():
            h0_req = h0.detach().requires_grad_(True)
            x_req = x.detach().requires_grad_(True)
            h_prev_req = torch.cat((h0_req[None], h[:-1].detach()), dim=0)
            f, J = linearize(h_prev_req, x_req)

        # 2. Solve reverse recurrence: h_bar[t] = grad_h[t] + J[t+1] * h_bar[t+1]
        #    Flip time so it becomes a standard forward linear scan.
        with torch.no_grad():
            J_det = J.detach()
            J_next = torch.cat((J_det[1:], torch.zeros_like(J_det[:1])), dim=0)
            h_bar = parallel_linear_scan(
                J_next.flip(0),
                grad_h.detach().flip(0),
            ).flip(0)

        # 3. Single local VJP across all T timesteps at once for h0, x, and params.
        with torch.enable_grad():
            grads = torch.autograd.grad(
                outputs=f,
                inputs=(h0_req, x_req, *params),
                grad_outputs=h_bar,
                allow_unused=True,
            )

        grad_h0, grad_x, *grad_params = grads
        # Match forward args: (h0, x, linearize, max_iter, min_delta, *params)
        return grad_h0, grad_x, None, None, None, *grad_params


class ParallelRNN_Leaky_Tanh(RNN, BaseExperimentalModel[ParallelRNNHyperParam]):
    """A parallelized RNN that computes the recurrence and its Jacobian diagonal in one pass."""

    def __init__(
        self,
        *args,
        layer_count: int = 1,
        hidden_size: int = 4,
        vocab_embedding_size: int = 4,
        dropout_p: float = 0.1,
        max_iter: int = 5,
        min_delta_iter: int = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.layer_count = layer_count
        self.hidden_size = hidden_size
        self.vocab_embedding_size = vocab_embedding_size
        self.linearize = torch.nn.ModuleList(
            [
                LeakyTanhLinearize(self.hidden_size, self.state_size)
                for _ in range(layer_count)
            ]
        )

        self.x_proj = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.hidden_size, self.state_size)
                for _ in range(layer_count)
            ]
        )

        self.embedder_proj = torch.nn.Embedding(self.vocab_size, self.hidden_size)

        self.mlp = torch.nn.Linear(self.state_size, self.hidden_size)

        self.lm_head = torch.nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        self.max_iter = max_iter
        self.min_delta_iter = min_delta_iter

        self.dropout = torch.nn.Dropout(p=dropout_p)

    def _run_layers(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        # x size is (batch, seq)
        # state size is (batch, layer_count, state_size)
        projected_x = self.embedder_proj(x).transpose(0, 1)
        # size is (batch, seq, vocab_embedding_size)
        state = state.transpose(0, 1)  # (layer_count, batch, state_size)

        final_state = []
        for layeri, layer_h0 in enumerate(self.linearize):
            state_layer = state[layeri]  # size is (batch, state_size)
            layer_h = ParaSolveFunction.apply(
                state_layer,
                self.x_proj[layeri](projected_x),
                layer_h0,
                self.max_iter,
                self.min_delta_iter,
                *layer_h0.parameters(),
            )
            assert isinstance(layer_h, Tensor)
            # layer_h size is (seq, batch, state_size)
            projected_x = projected_x + self.mlp(self.dropout(layer_h))
            final_state.append(layer_h[-1] if layer_h.shape[0] > 0 else state_layer)

        projected_x = projected_x.transpose(0, 1)
        final_state = torch.stack(final_state).transpose(0, 1)
        # (batch, layer_count, state_size)
        return projected_x, final_state

    def _do_forward(
        self, x: Tensor, state: Tensor, targets: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        # x size is (batch, seq)
        # state size is (batch, layer_count, state_size)
        # targets size is (batch, seq, vocab_embedding_size)

        projected_x, final_state = self._run_layers(x, state)
        # (batch, layer_count, state_size)
        logitsout = self.lm_head(projected_x)  # (batch, seq, vocab_size)

        if targets is not None:
            B, T, C = logitsout.shape
            logits_flat = logitsout.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        else:
            loss = None

        return logitsout, final_state, loss

    def _state_catch_up(self, x: Tensor, state: Tensor) -> Tensor:
        # x size is (batch, seq)
        # state size is (batch, layer_count, state_size)

        _, final_state = self._run_layers(x, state)

        return final_state

    def newstate(self, batch: int, device: str) -> Tensor:
        return torch.zeros(batch, self.layer_count, self.state_size, device=device)

    def copy_scaled_to_fixed_p(self, var: ParallelRNNHyperParam, pcount: int) -> Self:
        """Return a new model instance scaled along `var` to match `pcount`."""
        raise NotImplementedError


class SeqRNN_Leaky_Tanh(RNN, BaseExperimentalModel[ParallelRNNHyperParam]):
    """A sequential RNN equivalent to ParallelRNN_Leaky_Tanh."""

    def __init__(
        self,
        *args,
        layer_count: int = 1,
        hidden_size: int = 4,
        vocab_embedding_size: int = 4,
        dropout_p: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.layer_count = layer_count
        self.hidden_size = hidden_size
        self.vocab_embedding_size = vocab_embedding_size
        self.linearize = torch.nn.ModuleList(
            [
                LeakyTanhLinearize(self.hidden_size, self.state_size)
                for _ in range(layer_count)
            ]
        )

        self.x_proj = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.hidden_size, self.state_size)
                for _ in range(layer_count)
            ]
        )

        self.embedder_proj = torch.nn.Embedding(self.vocab_size, self.hidden_size)

        self.mlp = torch.nn.Linear(self.state_size, self.hidden_size)

        self.lm_head = torch.nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        self.dropout = torch.nn.Dropout(p=dropout_p)

    def _solve_layer_seq(
        self,
        state_layer: Tensor,
        projected_x: Tensor,
        layer: LeakyTanhLinearize,
        x_proj: torch.nn.Linear,
    ) -> Tensor:
        # state_layer: (batch, state_size)
        # projected_x: (batch, seq, hidden_size)
        w_h = torch.tanh(layer.W_h)
        alpha = torch.sigmoid(layer.alpha)
        one_minus_alpha = 1 - alpha
        x_proj_seq = x_proj(projected_x).transpose(0, 1)  # (seq, batch, state_size)

        def step(h: Tensor, x_t: Tensor) -> Tensor:
            return one_minus_alpha * h + alpha * torch.tanh(w_h * h + x_t)

        # solve_h_seq returns (seq, batch, state_size)
        return solve_h_seq(state_layer, x_proj_seq, step).transpose(0, 1)

    def _run_layers(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        # x size is (batch, seq)
        # state size is (batch, layer_count, state_size)
        projected_x = self.embedder_proj(x)
        # size is (batch, seq, hidden_size)
        state = state.transpose(0, 1)  # (layer_count, batch, state_size)

        final_state = []
        for layeri, layer in enumerate(self.linearize):
            assert isinstance(layer, LeakyTanhLinearize)
            state_layer = state[layeri]  # size is (batch, state_size)
            layer_h = self._solve_layer_seq(
                state_layer, projected_x, layer, self.x_proj[layeri]
            )
            # layer_h size is (batch, seq, state_size)
            projected_x = projected_x + self.mlp(self.dropout(layer_h))
            final_state.append(
                layer_h[:, -1, :] if layer_h.shape[1] > 0 else state_layer
            )

        final_state = torch.stack(final_state).transpose(0, 1)
        # (batch, layer_count, state_size)
        return projected_x, final_state

    def _do_forward(
        self, x: Tensor, state: Tensor, targets: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        projected_x, final_state = self._run_layers(x, state)
        logitsout = self.lm_head(projected_x)  # (batch, seq, vocab_size)

        if targets is not None:
            B, T, C = logitsout.shape
            logits_flat = logitsout.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        else:
            loss = None

        return logitsout, final_state, loss

    def _state_catch_up(self, x: Tensor, state: Tensor) -> Tensor:
        _, final_state = self._run_layers(x, state)
        return final_state

    def copy_scaled_to_fixed_p(self, var: ParallelRNNHyperParam, pcount: int) -> Self:
        """Return a new model instance scaled along `var` to match `pcount`."""
        raise NotImplementedError

    def newstate(self, batch: int, device: str) -> Tensor:
        return torch.zeros(batch, self.layer_count, self.state_size, device=device)
