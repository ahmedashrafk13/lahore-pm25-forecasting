"""Train / evaluate one neural configuration.

    python -m src.train --model gru --seed 0
    python -m src.train --model smogcast --no-weather --tag abl_noweather

Ablation switches: --no-weather --no-fire --no-mask --loss {pinball,mse,huber}
                   --train-weather {noisy,oracle} --no-residual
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
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    B = Batcher(prob, dev)
    t_tr, t_va, t_te = (prob.issue_times(s) for s in ("train", "val", "test"))
    train_var = "noisy_fresh" if a.train_weather == "noisy" else "oracle"
    val_var = "noisy" if (a.train_weather == "noisy" and "noisy" in prob.fut) else "oracle"

    best, best_ep, wait, hist = 1e9, 0, 0, []
    ck = CKPT / f"{tag}__s{a.seed}.pt"
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        if a.winter_oversample:
            mon = prob.df.index[t_tr].month
            w = 1 + a.winter_oversample * np.isin(mon, [10, 11, 12, 1])
            perm = np.random.choice(t_tr, size=len(t_tr), replace=True, p=w / w.sum())
        else:
            perm = np.random.permutation(t_tr)
        tl = []
        for i in range(0, len(perm), a.bs):
            past, fut, y, m = B(perm[i:i + a.bs], train_var)
            loss = loss_fn(a.loss, model(past, fut), y, m, a.tail_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        # validation criterion = pinball loss for every config (comparable across losses)
        with torch.no_grad():
            model.eval()
            vl = []
            for i in range(0, len(t_va), 2048):
                past, fut, y, m = B(t_va[i:i + 2048], val_var)
                vl.append(loss_fn("pinball", model(past, fut), y, m).item() * m.sum().item())
            v = sum(vl) / B.mask[torch.as_tensor(t_va, device=dev)[:, None] + B.fi].sum().item()
        sched.step(v)
        hist.append({"epoch": ep, "train": float(np.mean(tl)), "val_pinball": v})
        print(f"[{tag} s{a.seed}] ep {ep:02d} train {np.mean(tl):.4f} val {v:.4f}", flush=True)
        if v < best - 1e-4:
            best, best_ep, wait = v, ep, 0
            torch.save(model.state_dict(), ck)
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(torch.load(ck, map_location=dev))
    train_time = time.time() - t0

    res = {"tag": tag, "model": a.model, "seed": a.seed, "params": n_params(model),
           "best_epoch": best_ep, "best_val_pinball": best, "train_seconds": round(train_time, 1),
           "args": vars(a), "history": hist}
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
            B2 = Batcher(p2, dev)
            fr = to_frame(p2, t2, predict(model, B2, t2, a.test_weather))
            fr.to_parquet(PRED / f"{tag}__s{a.seed}__test2.parquet")
            res["test2"] = evaluate_frame(fr).to_dict("records")
    (RUNS / f"{tag}__s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    for r in res["test" if "test" in res else "val"]:
        print(f"  {'TEST' if 'test' in res else 'VAL'} h={r['h']:>2}  MAE {r['MAE']:.1f}  RMSE {r['RMSE']:.1f}  "
              f"PICP {r.get('PICP', float('nan')):.2f}  extF1 {r['ext_F1']:.2f}")


if __name__ == "__main__":
    main()
