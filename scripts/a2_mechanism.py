"""A2 mechanism diagnostics (runbook §4.5): dev-window next-week latent MSE vs
the persistence baseline, halves and effective coverage, per aux epoch.

For each epoch the student is the saved epoch checkpoint and the teacher is
that epoch's saved EMA (ema_epoch_N.pt, loaded strictly into model.temporal).
``prediction`` = normalize(next_latent(temporal_t)); ``target`` =
normalize(teacher.project_week(X[t+1])); ``persistence`` =
normalize(teacher.project_week(X[t])).  No parameter is updated.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch

R = ROOT / "outputs/weekly_architecture_v1"
cfg = yaml.safe_load((R / "configs/A2_s42.yaml").read_text(encoding="utf-8"))
data = arrays(cfg)
X, y, valid_y, M, available, observed, dates, symbols = data[:8]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = HierarchicalRanker(cfg, data[8]).to(device)
teacher = HierarchicalRanker(cfg, data[8]).temporal.to(device)
teacher.eval()
indices = list(range(max(cfg["train_end"], cfg["lookback"]), cfg["valid_end"] - 1))
half = len(indices) // 2

rows = []
for epoch in range(1, cfg["epochs"] + 1):
    state = torch.load(R / "runs/A2_s42" / f"epoch_{epoch}.pt", map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    ema_path = R / "runs/A2_s42" / f"ema_epoch_{epoch}.pt"
    teacher.load_state_dict(torch.load(ema_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    records = []
    with torch.no_grad():
        for off in range(0, len(indices), 4):
            ts = indices[off:off + 4]
            windows, daily, market, mask = make_batch(data, ts, cfg, device)
            temporal, _, _, _ = model(windows, daily, market, mask)
            prediction = F.normalize(model.next_latent(temporal), dim=-1, eps=1e-6)
            following = np.asarray(ts) + 1
            keep = (torch.as_tensor(available[following] & observed[following], device=device)
                    & mask)
            x_next = torch.from_numpy(X[following]).to(device)
            target = F.normalize(teacher.encoder.project_week(x_next).float(), dim=-1, eps=1e-6)
            persistence = F.normalize(teacher.encoder.project_week(windows[:, :, -1, :]).float(),
                                      dim=-1, eps=1e-6)
            mse_pred = (prediction - target).square().sum(-1)
            mse_persist = (persistence - target).square().sum(-1)
            for j, t in enumerate(ts):
                k = keep[j]
                if not bool(k.any()):
                    continue
                records.append(pd.DataFrame(dict(
                    date=str(pd.Timestamp(dates[t]).date()), anchor=int(t),
                    pred=mse_pred[j][k].cpu().numpy(),
                    persist=mse_persist[j][k].cpu().numpy())))
    frame = pd.concat(records, ignore_index=True)
    frame["early"] = frame.anchor < indices[half]
    coverage = float(len(frame) / (len(indices) * len(symbols)))
    early = frame[frame.early]
    late = frame[~frame.early]
    row = dict(epoch=epoch,
               mse_pred=float(frame.pred.mean()), mse_persist=float(frame.persist.mean()),
               beats_persistence=bool(frame.pred.mean() < frame.persist.mean()),
               delta=float(frame.persist.mean() - frame.pred.mean()),
               early_delta=float(early.persist.mean() - early.pred.mean()),
               late_delta=float(late.persist.mean() - late.pred.mean()),
               halves_same_direction=bool(np.sign(early.persist.mean() - early.pred.mean())
                                          == np.sign(late.persist.mean() - late.pred.mean())),
               coverage=coverage, n_pairs=int(len(frame)))
    rows.append(row)
    print(f"E{epoch}: pred {row['mse_pred']:.4f} persist {row['mse_persist']:.4f} "
          f"delta {row['delta']:+.4f} early {row['early_delta']:+.4f} late {row['late_delta']:+.4f} "
          f"cover {coverage:.2%}", flush=True)

frame = pd.DataFrame(rows)
frame.to_csv(R / "a2_mechanism.csv", index=False)
aux = frame[frame.epoch >= int(cfg.get("next_latent_start", 2))]
verdict = dict(
    rows=rows,
    aux_epochs_mean=dict(mse_pred=float(aux.mse_pred.mean()), mse_persist=float(aux.mse_persist.mean()),
                         beats_persistence=bool(aux.mse_pred.mean() < aux.mse_persist.mean()),
                         coverage=float(aux.coverage.mean()),
                         halves_same_direction=bool(aux.halves_same_direction.all())),
    mechanism_gate=dict(mse_beats_persistence=bool(aux.mse_pred.mean() < aux.mse_persist.mean()),
                        halves_same_direction=bool(aux.halves_same_direction.all()),
                        coverage_ge_70pct=bool(aux.coverage.mean() >= 0.70)),
    note="teacher is the epoch's saved EMA (aux target in epoch e used the e-1 teacher; the "
         "one-epoch offset is immaterial for the persistence comparison)")
verdict["mechanism_gate"]["passed"] = all(verdict["mechanism_gate"].values())
(R / "a2_mechanism.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
print("mechanism:", verdict["mechanism_gate"], "->", R / "a2_mechanism.json")
