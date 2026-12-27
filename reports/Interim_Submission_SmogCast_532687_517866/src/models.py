"""Neural forecasters. All share the SAME interface and the same multi-horizon quantile head so
that differences come from the encoder (the thing being compared), not from the output layer.

    forward(past [B, L, Fp], fut [B, H, Ff]) -> [B, H, Q]   (log1p ug/m3 quantiles)

Encoders
  lstm, gru      recurrent encoder, last hidden state as context
  tcn            causal dilated 1-D convolutions (receptive field 127 h >= 72 h lookback)
  transformer    per-hour tokens; future-hour queries cross-attend to the encoded past
  smogcast       (proposed) GRU-D style missingness-aware recurrent encoder + cross-attention
                 decoder + persistence-residual output. See docs/ARCHITECTURE.md for the maths.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantileHead(nn.Module):
    """Monotone (non-crossing) quantiles: q50 is predicted freely; lower/upper quantiles are
    q50 -/+ softplus(.), so q05 <= q50 <= q95 holds by construction."""

    def __init__(self, d, n_q=3):
        super().__init__()
        assert n_q == 3
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    def forward(self, z):
        o = self.net(z)
        mid = o[..., 1:2]
        lo = mid - F.softplus(o[..., 0:1]) - 1e-3
        hi = mid + F.softplus(o[..., 2:3]) + 1e-3
        return torch.cat([lo, mid, hi], -1)


class DirectDecoder(nn.Module):
    """For each lead k: z_k = MLP([context, proj(fut_k), emb(k)]) -> quantiles."""

    def __init__(self, d, f_fut, horizon, dropout=0.1):
        super().__init__()
        self.fut = nn.Linear(f_fut, d)
        self.lead = nn.Embedding(horizon, d)
        self.mix = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout))
        self.head = QuantileHead(d)

    def forward(self, ctx, fut):
        B, H, _ = fut.shape
        lead = self.lead(torch.arange(H, device=fut.device)).expand(B, H, -1)
        z = torch.cat([ctx[:, None, :].expand(B, H, -1), self.fut(fut), lead], -1)
        return self.head(self.mix(z))


class RNNForecaster(nn.Module):
    def __init__(self, f_past, f_fut, horizon=24, d=64, layers=2, cell="gru", dropout=0.1):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(f_past, d, num_layers=layers, batch_first=True, dropout=dropout)
        self.dec = DirectDecoder(d, f_fut, horizon, dropout)

    def forward(self, past, fut):
        out, _ = self.rnn(past)
        return self.dec(out[:, -1], fut)


class CausalConv(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.pad = 2 * dil
        self.conv = nn.Conv1d(c, c, 3, dilation=dil)
        self.norm = nn.GroupNorm(1, c)

    def forward(self, x):
        return x + F.gelu(self.norm(self.conv(F.pad(x, (self.pad, 0)))))


class TCNForecaster(nn.Module):
    def __init__(self, f_past, f_fut, horizon=24, d=64, dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(f_past, d, 1)
        self.blocks = nn.Sequential(*[CausalConv(d, 2 ** i) for i in range(6)])  # RF = 1+2*63 = 127
        self.drop = nn.Dropout(dropout)
        self.dec = DirectDecoder(d, f_fut, horizon, dropout)

    def forward(self, past, fut):
        h = self.blocks(self.inp(past.transpose(1, 2)))
        return self.dec(self.drop(h[:, :, -1]), fut)


class TransformerForecaster(nn.Module):
    def __init__(self, f_past, f_fut, horizon=24, d=64, heads=4, layers=2, lookback=72, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(f_past, d)
        self.qry = nn.Linear(f_fut, d)
        self.pos_past = nn.Parameter(torch.randn(1, lookback, d) * 0.02)
        self.pos_fut = nn.Parameter(torch.randn(1, horizon, d) * 0.02)
        self.tr = nn.Transformer(d, heads, layers, layers, dim_feedforward=4 * d, dropout=dropout,
                                 batch_first=True, norm_first=True)
        self.head = QuantileHead(d)

    def forward(self, past, fut):
        src = self.inp(past) + self.pos_past[:, -past.shape[1]:]
        tgt = self.qry(fut) + self.pos_fut[:, :fut.shape[1]]
        return self.head(self.tr(src, tgt))


class GRUDCell(nn.Module):
    """GRU-D (Che et al., 2018) adapted: the PM2.5 channel x decays toward its training mean as
    the gap grows, and the hidden state decays with the time since the last real observation:
        gamma_x = exp(-relu(w_x * delta + b_x)),  x_hat = m*x + (1-m)*(gamma_x*x_last + (1-gamma_x)*x_mean)
        gamma_h = exp(-relu(W_h delta + b_h)),     h <- gamma_h * h   (before the GRU update)
    With delta=0 (no gap) both decays are 1 and the cell is an ordinary GRU."""

    def __init__(self, f_in, d):
        super().__init__()
        self.wx = nn.Parameter(torch.zeros(1))
        self.bx = nn.Parameter(torch.zeros(1))
        self.wh = nn.Linear(1, d)
        self.cell = nn.GRUCell(f_in + 2, d)  # inputs: [x_hat, mask, other features]

    def forward(self, x_seq, m_seq, d_seq, rest_seq):
        B, L = x_seq.shape
        h = x_seq.new_zeros(B, self.cell.hidden_size)
        outs = []
        for t in range(L):
            delta = d_seq[:, t:t + 1]
            m = m_seq[:, t:t + 1]
            gx = torch.exp(-F.relu(self.wx * delta + self.bx))
            x_last = x_seq[:, t:t + 1]   # LOCF value (already carried forward)
            x_hat = m * x_last + (1 - m) * gx * x_last   # mean is 0 after standardisation
            h = torch.exp(-F.relu(self.wh(delta))) * h
            h = self.cell(torch.cat([x_hat, m, rest_seq[:, t]], -1), h)
            outs.append(h)
        return torch.stack(outs, 1)


class SmogCast(nn.Module):
    """Proposed model.
      1. GRU-D encoder: explicit handling of monitor outages via learned decay.
      2. Cross-attention decoder: each future hour (with its forecast weather) attends over the
         72 encoded past hours -> e.g. 'find the last time the boundary layer was this shallow'.
      3. Persistence-residual output: q(t+k) = y_last + f(...), so the network only learns the
         CHANGE from the last observation; at worst it can reproduce the strong persistence baseline.
    Channel layout of `past` is fixed by features.build_problem: [pm_log, pm_mask, pm_delta, rest...].
    """

    def __init__(self, f_past, f_fut, horizon=24, d=64, heads=4, use_decay=True, residual=True,
                 pm_mu=0.0, pm_sd=1.0, dropout=0.1):
        super().__init__()
        self.use_decay, self.residual = use_decay, residual
        self.register_buffer("pm_mu", torch.tensor(float(pm_mu)))
        self.register_buffer("pm_sd", torch.tensor(float(pm_sd)))
        n_rest = f_past - 3
        if use_decay:
            self.enc = GRUDCell(n_rest, d)
        else:
            self.enc_rnn = nn.GRU(f_past, d, num_layers=1, batch_first=True)
        self.post = nn.GRU(d, d, batch_first=True)
        self.qry = nn.Linear(f_fut, d)
        self.lead = nn.Embedding(horizon, d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.head = QuantileHead(d)

    def forward(self, past, fut):
        if self.use_decay:
            # channel 2 holds log(1 + hours since last observation) (not standardised)
            mem = self.enc(past[..., 0], past[..., 1], past[..., 2], past[..., 3:])
        else:
            mem, _ = self.enc_rnn(past)
        mem, _ = self.post(mem)
        B, H, _ = fut.shape
        q = self.qry(fut) + self.lead(torch.arange(H, device=fut.device))[None]
        a, _ = self.attn(self.norm1(q), mem, mem)
        z = q + a
        z = z + self.ff(torch.cat([self.norm2(z), mem[:, -1:].expand(B, H, -1)], -1))
        out = self.head(z)
        if self.residual:   # add last observed log PM2.5 (de-standardised)
            last = past[:, -1, 0] * self.pm_sd + self.pm_mu
            out = out + last[:, None, None]
        return out


def build(name, f_past, f_fut, horizon=24, d=64, dropout=0.1, **kw):
    if name in ("gru", "lstm"):
        return RNNForecaster(f_past, f_fut, horizon, d=d, cell=name, dropout=dropout)
    if name == "tcn":
        return TCNForecaster(f_past, f_fut, horizon, d=d, dropout=dropout)
    if name == "transformer":
        return TransformerForecaster(f_past, f_fut, horizon, d=d, dropout=dropout)
    if name == "smogcast":
        return SmogCast(f_past, f_fut, horizon, d=d, dropout=dropout, **kw)
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
