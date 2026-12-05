"""Pick each architecture's hyper-parameters by VALIDATION pinball loss only.

Run: python -m src.select_hparams   -> configs/best_hparams.json, results/sweep_summary.csv
"""
import json

import pandas as pd

from src.config import RESULTS, ROOT


def main():
    rows = []
    for f in (RESULTS / "runs").glob("sweep_*__s0.json"):
        r = json.loads(f.read_text())
        a = r["args"]
        v24 = next(x for x in r["val"] if x["h"] == 24)
        rows.append({"model": a["model"], "lr": a["lr"], "dropout": a["dropout"], "wd": a["wd"],
                     "val_pinball": r["best_val_pinball"], "best_epoch": r["best_epoch"],
                     "val_MAE_24h": v24["MAE"], "params": r["params"], "train_s": r["train_seconds"]})
    df = pd.DataFrame(rows).sort_values(["model", "val_pinball"])
    df.to_csv(RESULTS / "sweep_summary.csv", index=False)
    best = df.groupby("model").head(1).set_index("model")
    cfg = {m: {"lr": float(r.lr), "dropout": float(r.dropout), "wd": float(r.wd)} for m, r in best.iterrows()}
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "best_hparams.json").write_text(json.dumps(cfg, indent=1))
    print(df.round(4).to_string(index=False))
    print(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
