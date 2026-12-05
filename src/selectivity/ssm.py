"""The nested state-space ladder L0-L4.

All arms share one diagonal, real state-space recursion with zero-order-hold
(ZOH) discretization, per channel d and state n:

    a_t = exp(delta_t * A)                       (A < 0)
    h_t = a_t * h_{t-1} + (a_t - 1) / A * B_t * x_t
    y_t = sum_n C_t * h_t + D * x_t

Arms differ only in which of (delta, B, C) depend on the input:

  L0   fixed decays: one input channel (log rv), N = 3 states with
       A = -1/tau for tau in (1, 5, 22) days, delta = 1, B = -A, so
       h_t = a h_{t-1} + (1 - a) x_t is an EWMA at each horizon (an
       exponential-weight HAR). Only the linear readout is trained.
  L1   learned decays, linear time-invariant (LTI): A, B, C, delta are
       parameters, none depends on the input.
  L2a  B and C selective (input-dependent), delta constant.
  L2b  delta selective, B and C constant.
  L3   delta, B and C all selective (the S6 layer of Mamba).
  L4   L3 inside a full Mamba block (RMSNorm, input projection, depthwise
       causal convolution, SiLU gate, output projection, residual).
  CLOCK  like L2b, but delta is driven by an exogenous clock z_t (log trade
       count) that is not part of the model input x: delta_t =
       softplus(bias + w * z_t). Tests whether a trade-time clock is what
       selectivity buys.

L1, L2a, L2b and L3 form a 2 x 2 design (delta selective yes/no x B, C
selective yes/no).

Reference arm outside the ladder (research plan: external references confirm
the level at the ends of the ladder but do not enter the mechanism-by-mechanism
inference):

  LSTM   same embedding and output head, an LSTM with hidden width d_model as
         the sequence core. With d_model = 16 and n = 8 its core has 2,176
         parameters, against 2,672 for the L4 core (``core_parameters``).

Note on B in the official Mamba code: it uses the Euler
simplification delta * B; here ZOH is used in every arm so that L0 is an
exact EWMA and the arms differ only in input dependence.

Every model reads a window of past daily features and outputs a forecast of
log(next-day realized variance) from the last time step.
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = ("L0", "L1", "L2a", "L2b", "L3", "L4", "CLOCK")
REFERENCE_ARMS = ("LSTM",)
SELECTIVITY = {  # arm: (delta selective, B/C selective)
    "L1": (False, False),
    "L2a": (False, True),
    "L2b": (True, False),
    "L3": (True, True),
    "L4": (True, True),
    "CLOCK": (False, False),
}
HAR_TAUS = (1.0, 5.0, 22.0)


def selective_scan(
    x: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """x: (b, L, d); delta: (b|1, L|1, d); A: (d, n); B, C: broadcastable to (b, L, d, n).
    Returns y: (b, L, d). Plain recurrence; sequences here are tens of steps long."""
    b, L, d = x.shape
    delta = delta.expand(b, L, d)
    dA = delta.unsqueeze(-1) * A  # (b, L, d, n)
    a = torch.exp(dA)
    gain = (a - 1.0) / A  # ZOH input gain, (b, L, d, n)
    Bx = gain * B * x.unsqueeze(-1)  # (b, L, d, n)
    C = C.expand(b, L, d, A.shape[1])
    h = torch.zeros(b, d, A.shape[1], device=x.device, dtype=x.dtype)
    ys = []
    for t in range(L):
        h = a[:, t] * h + Bx[:, t]
        ys.append((h * C[:, t]).sum(-1))
    return torch.stack(ys, dim=1) + D * x


class LadderSSM(nn.Module):
    """Diagonal real SSM layer with switchable input dependence of delta and of B, C."""

    def __init__(
        self,
        d: int,
        n: int = 16,
        delta_selective: bool = False,
        bc_selective: bool = False,
        clock: bool = False,
        dt_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.d, self.n = d, n
        self.delta_selective, self.bc_selective, self.clock = delta_selective, bc_selective, clock
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(d, 1)
        )
        self.D = nn.Parameter(torch.ones(d))
        dt = torch.exp(torch.rand(d) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1(dt)
        if delta_selective:
            r = dt_rank or max(1, math.ceil(d / 16))
            self.dt_down = nn.Linear(d, r, bias=False)
            self.dt_up = nn.Linear(r, d, bias=False)
            nn.init.uniform_(self.dt_up.weight, -(r**-0.5), r**-0.5)
        if clock:
            self.dt_clock = nn.Parameter(torch.zeros(d))
        if bc_selective:
            self.bc_proj = nn.Linear(d, 2 * n, bias=False)
        else:
            self.B = nn.Parameter(torch.randn(d, n) * n**-0.5)
            self.C = nn.Parameter(torch.randn(d, n) * n**-0.5)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        A = -torch.exp(self.A_log)
        pre = self.dt_bias.view(1, 1, -1)
        if self.delta_selective:
            pre = pre + self.dt_up(self.dt_down(x))
        if self.clock:
            if z is None:
                raise ValueError("CLOCK arm needs the exogenous clock z")
            pre = pre + self.dt_clock.view(1, 1, -1) * z.unsqueeze(-1)
        delta = F.softplus(pre)
        if self.bc_selective:
            B, C = self.bc_proj(x).split(self.n, dim=-1)
            B, C = B.unsqueeze(2), C.unsqueeze(2)  # (b, L, 1, n)
        else:
            B, C = self.B.view(1, 1, self.d, self.n), self.C.view(1, 1, self.d, self.n)
        return selective_scan(x, delta, A, B, C, self.D)

    def delta_values(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Per-step delta (b, L, d), for the mechanism analysis."""
        pre = self.dt_bias.view(1, 1, -1).expand(x.shape[0], x.shape[1], -1)
        if self.delta_selective:
            pre = pre + self.dt_up(self.dt_down(x))
        if self.clock:
            pre = pre + self.dt_clock.view(1, 1, -1) * cast(torch.Tensor, z).unsqueeze(-1)
        return F.softplus(pre)


class FixedHAR(nn.Module):
    """L0: EWMA of log rv at 1/5/22-day horizons (fixed), linear readout. With ``n_calendar`` > 0
    (calendar-aware ladder v2) the readout also takes the last step's n_calendar weekday dummies,
    which the caller appends as the last input columns: a target-weekday intercept."""

    def __init__(self, n_calendar: int = 0) -> None:
        super().__init__()
        taus = torch.tensor(HAR_TAUS)
        self.register_buffer("A", (-1.0 / taus).view(1, -1))  # (d=1, n=3)
        self.n_calendar = n_calendar
        self.readout = nn.Linear(3 + n_calendar, 1)

    def states(self, x1: torch.Tensor) -> torch.Tensor:
        """x1: (b, L, 1) log rv -> EWMA states at the last step, (b, 3)."""
        b, L, _ = x1.shape
        a = torch.exp(cast(torch.Tensor, self.A))  # delta = 1
        h = torch.zeros(b, 3, device=x1.device, dtype=x1.dtype)
        for t in range(L):
            h = a * h + (1.0 - a) * x1[:, t]  # B = -A under ZOH -> gain 1 - a
        return h

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        h = self.states(x[..., :1])
        if self.n_calendar:
            h = torch.cat([h, x[:, -1, -self.n_calendar :]], dim=-1)
        return self.readout(h).squeeze(-1)


class MambaBlockL4(nn.Module):
    """Full Mamba block around the L3 layer (RMSNorm, in_proj, causal conv, SiLU gate)."""

    def __init__(self, d_model: int, n: int = 16, expand: int = 2) -> None:
        super().__init__()
        inner = d_model * expand
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, kernel_size=4, padding=3, groups=inner)
        self.ssm = LadderSSM(inner, n, delta_selective=True, bc_selective=True)
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = self.conv(u.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        u = self.ssm(F.silu(u))
        return x + self.out_proj(u * F.silu(gate))


class LadderNet(nn.Module):
    """Sequence of daily features -> log next-day realized variance."""

    def __init__(
        self, arm: str, d_in: int, d_model: int = 32, n: int = 16, n_calendar: int = 0
    ) -> None:
        """``n_calendar``: number of weekday dummies at the end of the d_in input columns
        (0 = none). Only L0 needs it; the other arms take the dummies through their input
        embedding."""
        super().__init__()
        if arm not in ARMS + REFERENCE_ARMS:
            raise ValueError(f"unknown arm {arm}")
        self.arm = arm
        self.core: FixedHAR | nn.LSTM | MambaBlockL4 | LadderSSM
        if arm == "L0":
            self.core = FixedHAR(n_calendar)
            return
        self.embed = nn.Linear(d_in, d_model)
        if arm == "LSTM":
            self.core = nn.LSTM(d_model, d_model, batch_first=True)
        elif arm == "L4":
            self.core = MambaBlockL4(d_model, n)
        else:
            sel_delta, sel_bc = SELECTIVITY[arm]
            self.core = LadderSSM(
                d_model, n, delta_selective=sel_delta, bc_selective=sel_bc, clock=(arm == "CLOCK")
            )
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if self.arm == "L0":
            return self.core(x)
        h = self.embed(x)
        if self.arm == "LSTM":
            h = self.core(h)[0]
        elif self.arm == "L4":
            h = self.core(h)
        else:
            h = self.core(h, z)
        return self.head(h[:, -1]).squeeze(-1)


def core_parameters(model: LadderNet) -> int:
    """Trainable parameters of the sequence core (embedding and head are the same for all arms)."""
    return sum(p.numel() for p in model.core.parameters() if p.requires_grad)


def log_mse_loss(log_pred: torch.Tensor, rv: torch.Tensor) -> torch.Tensor:
    """Mean squared error of log variance; minimized by log_pred = E[log rv] (pre-registered
    primary loss)."""
    return ((torch.log(rv) - log_pred) ** 2).mean()


def qlike_loss(log_pred: torch.Tensor, rv: torch.Tensor) -> torch.Tensor:
    """Mean QLIKE with f = exp(log_pred): rv/f - log(rv/f) - 1 (Patton 2011, robust to noisy
    proxies)."""
    log_rv = torch.log(rv)
    return (torch.exp(log_rv - log_pred) - (log_rv - log_pred) - 1.0).mean()
