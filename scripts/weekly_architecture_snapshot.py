"""Stage-0 dev snapshot for the weekly architecture batch (runbook §2).

Freezes the 2000-01-07..2021-01-08 exclusive weekly panel, market features and
universe into outputs/weekly_architecture_v1/dev_data, and derives the shared
base config.  Read-only on the canonical cache; reruns are refused so the
snapshot stays frozen.
"""
from pathlib import Path
import shutil

import pandas as pd
import yaml

root = Path("outputs/weekly_architecture_v1")
dev = root / "dev_data"
dev.mkdir(parents=True, exist_ok=False)
cfg = yaml.safe_load(Path("outputs/abl2000_base/config.yaml").read_text(encoding="utf-8"))
cut = pd.Timestamp("2021-01-08")
panel = pd.read_parquet(cfg["cache_path"], filters=[("date", "<", cut)])
panel["date"] = pd.to_datetime(panel["date"])
dates = pd.DatetimeIndex(sorted(panel.date.unique()))
assert not panel.duplicated(["date", "symbol"]).any()
assert panel.symbol.nunique() == cfg["n_stocks"] == 580
assert panel.observed.notna().all() and dates[-1] < cut
assert dates[939] == pd.Timestamp("2018-01-05") and len(dates) == 1096
assert set(cfg["feature_names"]) <= set(panel.columns)
panel.to_parquet(dev / "weekly.parquet", index=False)
market = pd.read_csv(cfg["market_path"], parse_dates=["date"])
market = market.loc[market.date.isin(dates)].sort_values("date")
assert pd.DatetimeIndex(market.date).equals(dates)
market.to_csv(dev / "market_features.csv", index=False)
shutil.copyfile(cfg["universe_path"], dev / "universe.csv")
cfg.update(cache_path=(dev / "weekly.parquet").as_posix(),
           market_path=(dev / "market_features.csv").as_posix(),
           universe_path=(dev / "universe.csv").as_posix(),
           n_days=len(dates), train_end=939, valid_end=len(dates) - 2,
           save_epoch_checkpoints=True, save_epoch_scores=False,
           selection_label_lag_weeks=0, common_training_horizon=5,
           matched_lookbacks=[20, 40, 80], min_train_anchor=80)
(root / "base_dev.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"snapshot ok: {len(dates)} anchors {dates[0].date()}..{dates[-1].date()}, "
      f"{len(panel)} rows, config -> {root / 'base_dev.yaml'}")
