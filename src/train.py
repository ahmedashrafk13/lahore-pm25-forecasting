"""Train / evaluate one neural configuration.

    python -m src.train --model gru --seed 0
    python -m src.train --model smogcast --no-weather --tag abl_noweather

Ablation switches: --no-weather --no-fire --no-mask --loss {pinball,mse,huber}
                   --train-weather {noisy,oracle} --no-residual
Regional pretraining (src/regional.py; every source hour ends at Lahore's training cutoff):
    --pretrain-sites N          the N regional monitors nearest to Lahore (-1 = all selected sites)
    --pretrain-mode finetune    pretrain on the regional sites only (early stopping on the sites' own
                                last year), save that model as <tag>_zeroshot, then fine-tune on
                                Lahore train (early stopping on Lahore val) -> <tag>
    --pretrain-mode joint       one model on regional sites + Lahore train pooled (Lahore val)
Outputs: results/preds/<tag>__s<seed>__{val,test}.parquet, results/runs/<tag>__s<seed>.json
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow  # noqa: F401  - load Arrow DLLs before torch (avoids a native crash on Windows)
import torch

from src.config import RESULTS, QUANTILES, LOOKBACK
from src.features import build_problem, H
from src.models import build, n_params
from src.metrics import evaluate_frame

EVAL_H = [6, 12, 24]
PRED, RUNS, CKPT = RESULTS / "preds", RESULTS / "runs", RESULTS / "checkpoints"
for p in (PRED, RUNS, CKPT):
    p.mkdir(parents=True, exist_ok=True)


TAIL_LOG = float(np.log1p(250.0))


def loss_fn(kind, pred, y, mask, tail_weight=0.0):
    """pred [B,H,3] (log space), y [B,H], mask [B,H]. Missing targets contribute nothing.
    tail_weight a > 0 multiplies the loss of hours whose observed PM2.5 exceeds 250 ug/m3 by (1+a):
    a deliberate cost-sensitive choice (missing a hazardous hour costs more than a false alarm)."""
    if kind == "pinball":
        q = torch.tensor(QUANTILES, device=pred.device)
        d = y[..., None] - pred
        l = torch.maximum(q * d, (q - 1) * d).sum(-1)
    elif kind == "mse":
        l = (pred[..., 1] - y) ** 2
    elif kind == "huber":
        l = torch.nn.functional.huber_loss(pred[..., 1], y, reduction="none", delta=0.5)
    else:
        raise ValueError(kind)
    if tail_weight:
        mask = mask * (1 + tail_weight * (y > TAIL_LOG).float())
    return (l * mask).sum() / mask.sum().clamp(min=1)


class Batcher:
    """Gathers windows on the GPU from the hourly tables (no materialised window arrays)."""

    def __init__(self, prob, device):
        self.past = torch.tensor(prob.past, device=device)
        self.fut = {k: torch.tensor(v, device=device) for k, v in prob.fut.items()}
        y = torch.tensor(prob.y, dtype=torch.float32, device=device)
        self.mask = torch.isfinite(y).float()
        self.y = torch.nan_to_num(y, nan=0.0)
        self.noise = torch.tensor(prob.noise_std, device=device) if prob.noise_std is not None else None
        self.pi = torch.arange(-LOOKBACK + 1, 1, device=device)
        self.fi = torch.arange(1, H + 1, device=device)
        self.device = device

    def __call__(self, t, variant):
        t = torch.as_tensor(t, device=self.device)
        past = self.past[t[:, None] + self.pi]
        fi = t[:, None] + self.fi
        if variant == "noisy_fresh":   # new noise every batch (training augmentation)
            fut = self.fut["oracle"][fi]
            if self.noise is not None:
                fut = fut + torch.randn_like(fut) * self.noise
        else:
            fut = self.fut.get(variant, self.fut["oracle"])[fi]
        return past, fut, self.y[fi], self.mask[fi]


@torch.no_grad()
def predict(model, batcher, t, variant, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(t), bs):
        past, fut, _, _ = batcher(t[i:i + bs], variant)
        out.append(model(past, fut).float().cpu())
    return torch.cat(out).numpy()   # [N, H, 3] log space


def to_frame(prob, t, q):
    rows = []
    for h in EVAL_H:
        y = np.expm1(prob.y[t + h])
        z = np.expm1(q[:, h - 1, :])
        d = pd.DataFrame({"t": prob.df.index[t], "h": h, "y": y,
                          "q05": z[:, 0], "q50": z[:, 1], "q95": z[:, 2]})
        rows.append(d[np.isfinite(d.y)])
    return pd.concat(rows)


# --------------------------------------------------------------------------- generic training loop
def gather(pools, pairs):
    """pairs [N, 2] = (pool index, issue time) -> one batch concatenated across pools."""
    parts = []
    for k in np.unique(pairs[:, 0]):
        B, var = pools[k]
        parts.append(B(pairs[pairs[:, 0] == k, 1], var))
    return [torch.cat(x) for x in zip(*parts)]


def pool_pairs(ts):
    return np.concatenate([np.stack([np.full(len(t), k), t], 1) for k, t in enumerate(ts)])


def fit(model, train_pools, train_ts, val_pools, val_ts, a, lr, epochs, patience, ck, label,
        winter_months=None, max_steps=None, bs=None):
    """Train on one or more (Batcher, variant) pools. The validation criterion is the masked pinball
    loss for every configuration (comparable across losses), pooled over the validation pools.
    max_steps caps the optimiser steps per epoch (used for the large regional pool)."""
    bs = bs or a.bs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    tr_pairs, va_pairs = pool_pairs(train_ts), pool_pairs(val_ts)
    best, best_ep, wait, hist = 1e9, 0, 0, []
    for ep in range(epochs):
        model.train()
        if winter_months is not None:
            w = 1 + a.winter_oversample * winter_months
            perm = tr_pairs[np.random.choice(len(tr_pairs), size=len(tr_pairs), replace=True, p=w / w.sum())]
        else:
            perm = tr_pairs[np.random.permutation(len(tr_pairs))]
        if max_steps:
            perm = perm[: max_steps * bs]
        tl = []
        for i in range(0, len(perm), bs):
            past, fut, y, m = gather(train_pools, perm[i:i + bs])
            loss = loss_fn(a.loss, model(past, fut), y, m, a.tail_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        with torch.no_grad():
            model.eval()
            num = den = 0.0
            for i in range(0, len(va_pairs), 2048):
                past, fut, y, m = gather(val_pools, va_pairs[i:i + 2048])
                num += loss_fn("pinball", model(past, fut), y, m).item() * m.sum().item()
                den += m.sum().item()
            v = num / max(den, 1.0)
        sched.step(v)
        hist.append({"stage": label, "epoch": ep, "train": float(np.mean(tl)), "val_pinball": v})
        print(f"[{label}] ep {ep:02d} train {np.mean(tl):.4f} val {v:.4f}", flush=True)
        if v < best - 1e-4:
            best, best_ep, wait = v, ep, 0
            torch.save(model.state_dict(), ck)
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(torch.load(ck, map_location=next(model.parameters()).device))
    return best, best_ep, hist


def evaluate_and_save(model, prob, B, t_va, t_te, val_var, a, tag, res, use_fire):
    evals = [("val", t_va, val_var)] + ([] if a.sweep else [("test", t_te, a.test_weather)])
    for split, t, var in evals:
        t0 = time.time()
        q = predict(model, B, t, var)
        res[f"{split}_latency_ms_per_forecast"] = 1000 * (time.time() - t0) / len(t)
        fr = to_frame(prob, t, q)
        fr.to_parquet(PRED / f"{tag}__s{a.seed}__{split}.parquet")
        res[split] = evaluate_frame(fr).to_dict("records")
    # Prospective test-2: 2025-26 season, target = calibrated low-cost network (different sensor,
    # never seen in training, model frozen). Same normalisation as training.
    from src.config import PROCESSED
    if not a.sweep and (PROCESSED / "lahore_network_hourly.parquet").exists():
        p2 = build_problem(use_weather=not a.no_weather, use_fire=use_fire, use_upwind=a.upwind,
                           use_mask=not a.no_mask, table="lahore_network_hourly", stats_from=prob)
        t2 = p2.issue_times("test2")
        if len(t2):
            B2 = Batcher(p2, B.device)
            fr = to_frame(p2, t2, predict(model, B2, t2, a.test_weather))
            fr.to_parquet(PRED / f"{tag}__s{a.seed}__test2.parquet")
            res["test2"] = evaluate_frame(fr).to_dict("records")
    (RUNS / f"{tag}__s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    for r in res["test" if "test" in res else "val"]:
        print(f"  [{tag} s{a.seed}] {'TEST' if 'test' in res else 'VAL'} h={r['h']:>2}  MAE {r['MAE']:.1f}  "
              f"RMSE {r['RMSE']:.1f}  PICP {r.get('PICP', float('nan')):.2f}  extF1 {r['ext_F1']:.2f}", flush=True)


def load_sources(n, prob, a):
    """Regional pretraining problems, normalised with LAHORE's training statistics so that one
    network sees every site in the same units."""
    from src.config import PROCESSED
    from src.regional import sites
    ids = [s["id"] for s in sites()]          # ordered nearest-to-Lahore first
    out = []
    for i in ids:
        if 0 < n <= len(out):
            break
        if not (PROCESSED / f"igp_{i}_hourly.parquet").exists():
            continue
        out.append(build_problem(use_weather=not a.no_weather, use_mask=not a.no_mask,
                                 table=f"igp_{i}_hourly", stats_from=prob))
    return out


def concat_pool(probs, dev, split):
    """Stack several site tables into ONE GPU table, so a batch is a single gather (not one per site).
    A window never crosses two sites: every valid issue time t satisfies LOOKBACK <= t < n - H within
    its own table, so t + offset only touches rows of that site."""
    from types import SimpleNamespace
    keys = set.intersection(*(set(p.fut) for p in probs))
    offs = np.cumsum([0] + [len(p.y) for p in probs[:-1]])
    cat = SimpleNamespace(past=np.concatenate([p.past for p in probs]),
                          fut={k: np.concatenate([p.fut[k] for p in probs]) for k in keys},
                          y=np.concatenate([p.y for p in probs]), noise_std=probs[0].noise_std)
    ts = [np.concatenate([p.issue_times(s) + o for p, o in zip(probs, offs)]) for s in split]
    return Batcher(cat, dev), ts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tail-weight", type=float, default=0.0)
    ap.add_argument("--winter-oversample", type=float, default=0.0,
                    help="sample Oct-Jan issue times (1+a) times more often (estimand unchanged)")
    ap.add_argument("--sweep", action="store_true",
                    help="tuning run: validation only, the test seasons are not touched")
    ap.add_argument("--loss", default="pinball")
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--no-fire", action="store_true", help="(default; kept for old scripts)")
    ap.add_argument("--fire", action="store_true", help="add upwind fire-radiative-power inputs (A4)")
    ap.add_argument("--upwind", action="store_true", help="add Indian Punjab monitor inputs (A8)")
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--train-weather", default="noisy", choices=["noisy", "oracle"])
    ap.add_argument("--test-weather", default="issued", choices=["issued", "oracle"])
    ap.add_argument("--pretrain-sites", type=int, default=0)
    ap.add_argument("--pretrain-mode", default="finetune", choices=["finetune", "joint"])
    ap.add_argument("--pre-epochs", type=int, default=15)
    ap.add_argument("--pre-patience", type=int, default=3)
    ap.add_argument("--pre-steps", type=int, default=250, help="optimiser steps per pretraining epoch")
    ap.add_argument("--pre-bs", type=int, default=1024,
                    help="pretraining batch (the GRU-D loop costs ~the same per step at any batch size)")
    ap.add_argument("--pre-lr-mult", type=float, default=2.0, help="pretraining lr = lr * this (sqrt batch rule)")
    ap.add_argument("--ft-lr-mult", type=float, default=0.3, help="fine-tuning lr = lr * this")
    a = ap.parse_args(argv)
    tag = a.tag or a.model
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    use_fire = a.fire and not a.no_fire
    prob = build_problem(use_weather=not a.no_weather, use_fire=use_fire, use_mask=not a.no_mask,
                         use_upwind=a.upwind)
    if a.no_weather:
        a.train_weather, a.test_weather = "oracle", "oracle"   # only calendar in the future window
    kw = {}
    if a.model == "smogcast":
        kw = dict(use_decay=not a.no_mask, residual=not a.no_residual,
                  pm_mu=prob.mu["pm_log"], pm_sd=prob.sd["pm_log"])
    model = build(a.model, prob.past.shape[1], len(prob.fut_cols), H, d=a.d, dropout=a.dropout, **kw).to(dev)
    B = Batcher(prob, dev)
    t_tr, t_va, t_te = (prob.issue_times(s) for s in ("train", "val", "test"))
    train_var = "noisy_fresh" if a.train_weather == "noisy" else "oracle"
    val_var = "noisy" if (a.train_weather == "noisy" and "noisy" in prob.fut) else "oracle"
    ck = CKPT / f"{tag}__s{a.seed}.pt"
    winter = None
    if a.winter_oversample:
        winter = np.isin(prob.df.index[t_tr].month, [10, 11, 12, 1]).astype(float)

    extra = {}
    t0 = time.time()
    if a.pretrain_sites:
        if use_fire or a.upwind or a.winter_oversample:
            raise SystemExit("regional pretraining is defined for the core feature set only")
        src = load_sources(a.pretrain_sites, prob, a)
        SB, (st, sv_t) = concat_pool(src, dev, ("train", "val"))
        sp, sv = [(SB, train_var)], [(SB, val_var if val_var in SB.fut else "oracle")]
        s_tr, s_va = [st], [sv_t]
        extra["pretrain"] = {"mode": a.pretrain_mode, "sites": len(src),
                             "train_windows": int(len(st)), "val_windows": int(len(sv_t)),
                             "lahore_train_windows": int(len(t_tr))}
        print(f"[{tag} s{a.seed}] {a.pretrain_mode}: {len(src)} regional sites, "
              f"{extra['pretrain']['train_windows']} windows (Lahore train: {len(t_tr)})", flush=True)
        if a.pretrain_mode == "finetune":
            best, best_ep, h1 = fit(model, sp, s_tr, sv, s_va, a, a.lr * a.pre_lr_mult, a.pre_epochs,
                                    a.pre_patience, CKPT / f"{tag}_zeroshot__s{a.seed}.pt",
                                    f"{tag} s{a.seed} pretrain", max_steps=a.pre_steps, bs=a.pre_bs)
            zs = {"tag": f"{tag}_zeroshot", "model": a.model, "seed": a.seed, "params": n_params(model),
                  "best_epoch": best_ep, "best_val_pinball_regional": best,
                  "train_seconds": round(time.time() - t0, 1), "args": vars(a), "history": h1, **extra}
            evaluate_and_save(model, prob, B, t_va, t_te, val_var, a, f"{tag}_zeroshot", zs, use_fire)
            best, best_ep, h2 = fit(model, [(B, train_var)], [t_tr], [(B, val_var)], [t_va], a,
                                    a.lr * a.ft_lr_mult, a.epochs, a.patience, ck, f"{tag} s{a.seed} finetune")
            hist = h1 + h2
        else:   # joint: regional sites + Lahore train in one pool, model selection on Lahore val
            best, best_ep, hist = fit(model, sp + [(B, train_var)], s_tr + [t_tr], [(B, val_var)], [t_va], a,
                                      a.lr * a.pre_lr_mult, a.pre_epochs, a.pre_patience, ck,
                                      f"{tag} s{a.seed} joint", max_steps=a.pre_steps, bs=a.pre_bs)
    else:
        best, best_ep, hist = fit(model, [(B, train_var)], [t_tr], [(B, val_var)], [t_va], a, a.lr,
                                  a.epochs, a.patience, ck, f"{tag} s{a.seed}", winter_months=winter)
    train_time = time.time() - t0

    res = {"tag": tag, "model": a.model, "seed": a.seed, "params": n_params(model),
           "best_epoch": best_ep, "best_val_pinball": best, "train_seconds": round(train_time, 1),
           "args": vars(a), "history": hist, **extra}
    evaluate_and_save(model, prob, B, t_va, t_te, val_var, a, tag, res, use_fire)


if __name__ == "__main__":
    main()
