"""A2 next-latent auxiliary dose pre-check (weekly-architecture runbook §4.5).

Loads B0's E1 weights into the A2 architecture (asserting only next_latent.*
missing), replays the first three E2 training batches with seed 42, and takes
gradients of the merged baseline loss (score + rankic + InfoNCE) and of the
latent loss on temporal.encoder.embedding.weight.  The dose is
clip(0.075 * median(norm_main / norm_aux), .005, .2).  No parameter is updated.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from quant_mvp.hierarchy import HierarchicalRanker, masked_infonce
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch, extreme_tail_labels
from quant_mvp.model import extreme_score_loss, rank_ic_loss

RESULT = root / "outputs/weekly_architecture_v1"
DEV = yaml.safe_load((RESULT / "base_dev.yaml").read_text(encoding="utf-8"))
SEED = 42
BATCH = DEV["batch_size"]
N_BATCHES = 3

data = arrays(DEV)
X, y, valid_y, M, available, observed, dates, symbols, ids = data[:9]
label_valid = valid_y
device = "cuda" if torch.cuda.is_available() else "cpu"

a2_cfg = dict(DEV, next_latent_width=64, next_latent_start=2, next_latent_lambda=0.0)
torch.manual_seed(SEED)
model = HierarchicalRanker(a2_cfg, ids).to(device)
b0_state = torch.load(RESULT / "runs/B0_s42/epoch_1.pt", map_location=device, weights_only=True)
missing, unexpected = model.load_state_dict(b0_state, strict=False)
assert missing and all(k.startswith("next_latent.") for k in missing) and not unexpected, \
    (missing, unexpected)
teacher = copy.deepcopy(model.temporal).eval()
for param in teacher.parameters():
    param.requires_grad_(False)
model.train()

# The engine's E2 shuffle: 0-based epoch 1, rng seed cfg.seed + 1.
reserve = max(DEV["temporal_horizon"], DEV.get("common_training_horizon", 5))
train_start = max(DEV["lookback"], DEV.get("min_train_anchor", 0))
train_dates = np.array([t for t in range(train_start, DEV["train_end"] - reserve)
                        if (label_valid[t] & available[t]).sum() >= 10])
indices = np.random.default_rng(SEED + 1).permutation(train_dates)

rows = []
embed = model.temporal.encoder.embedding.weight


def batch_losses(ts):
    """(loss_main, latent_loss, keep) for one training batch, engine code path."""
    windows, daily, market, mask = make_batch(data, ts, DEV, device)
    temporal, z, scores, industry_pred = model(windows, daily, market, mask)
    raw_targets = torch.from_numpy(y[ts]).to(device)
    targets = raw_targets.clamp(-.25, .25)
    valid = torch.from_numpy(label_valid[ts]).to(device) & mask
    labels = extreme_tail_labels(targets, valid, float(DEV["extreme_frac"]), None, None)
    ls = extreme_score_loss(scores, labels, temperature=float(DEV.get("score_temperature", 1.)))
    lr_ = rank_ic_loss(scores, targets, mask=valid, temperature=DEV["rankic_temperature"])
    horizon = DEV["temporal_horizon"]
    future_mask = np.stack([available[t + 1:t + horizon + 1].all(0) for t in ts])
    contrastive_mask = mask & torch.from_numpy(future_mask).to(device)
    if bool((contrastive_mask.sum(1) >= 2).any()):
        future = np.stack([X[t + 1:t + horizon + 1].transpose(1, 0, 2) for t in ts])
        flat = torch.from_numpy(future.reshape(-1, horizon, X.shape[-1])).to(device)
        with torch.no_grad():
            key = torch.cat([teacher(chunk) for chunk in flat.split(DEV["encoder_chunk_size"])]) \
                .reshape(len(ts), len(symbols), -1)
        query = F.normalize(model.temporal.projector(temporal), dim=-1)
        li = masked_infonce(query, key, contrastive_mask, DEV["temperature"])
    else:
        li = scores.sum() * 0
    loss_main = DEV["score_weight"] * ls + DEV["rankic_weight"] * lr_ + DEV["temporal_weight"] * li
    # latent loss with ramp=1 (the probe informs the raw dose)
    following = np.asarray(ts) + 1
    assert np.all(following < DEV["train_end"])
    valid_next = torch.as_tensor(available[following] & observed[following], device=device)
    keep = mask & valid_next
    assert bool(keep.any()), "batch has no latent target"
    x_next = torch.from_numpy(X[following]).to(device)
    with torch.no_grad():
        target = F.normalize(teacher.encoder.project_week(x_next).float(), dim=-1, eps=1e-6)
    prediction = F.normalize(model.next_latent(temporal).float(), dim=-1, eps=1e-6)
    error = (prediction - target).square().sum(-1)
    per_date = (error * keep).sum(1) / keep.sum(1).clamp_min(1)
    latent_loss = per_date[keep.any(1)].mean()
    return loss_main, latent_loss, keep


for batch in range(N_BATCHES):
    offset = batch * BATCH
    ts = indices[offset:offset + BATCH].tolist()
    # Two passes over the SAME dropout draw: restoring CPU+CUDA RNG state before
    # the second forward reproduces the identical stochastic graph of one
    # forward, while each pass frees its graph before the next (backward()
    # peaks at ~1.3GB; input-restricted autograd.grad retains every recomputed
    # checkpoint segment and needs ~17GB, which does not fit the 8GB card).
    rng_cpu, rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    loss_main, _, _ = batch_losses(ts)
    model.zero_grad(set_to_none=True)
    loss_main.backward()
    g_main = embed.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    del loss_main
    torch.cuda.empty_cache()
    torch.set_rng_state(rng_cpu)
    torch.cuda.set_rng_state(rng_cuda)
    _, latent_loss, keep = batch_losses(ts)
    model.zero_grad(set_to_none=True)
    latent_loss.backward()
    g_aux = embed.grad.detach().clone()
    latent_value = float(latent_loss.item())
    model.zero_grad(set_to_none=True)
    del latent_loss
    torch.cuda.empty_cache()
    norm_main = float(g_main.norm())
    norm_aux = float(g_aux.norm())
    cos = float(F.cosine_similarity(g_main.flatten(), g_aux.flatten(), dim=0))
    rows.append(dict(batch=batch,
                     dates=[str(pd.Timestamp(dates[t]).date()) for t in ts[:3]] + ["..."],
                     norm_main=norm_main, norm_aux=norm_aux, cosine=cos,
                     ratio=norm_main / max(norm_aux, 1e-12),
                     latent_loss=latent_value,
                     n_keep=int(keep.sum())))
    print(f"batch {batch}: norm_main={norm_main:.4f} norm_aux={norm_aux:.4f} "
          f"cos={cos:+.3f} ratio={rows[-1]['ratio']:.1f}", flush=True)

ratio = float(np.median([r["ratio"] for r in rows]))
raw = 0.075 * ratio
lam = float(np.clip(raw, .005, .2))
out = dict(batches=rows, median_ratio=ratio, raw_dose=raw, clipped_dose=lam,
           rule="clip(0.075 * median(norm_main/norm_aux), .005, .2)",
           note="grads on temporal.encoder.embedding.weight; teacher=B0-E1 deepcopy (eval, no-grad); "
                "E2 shuffle seed=43, first three batches; ramp excluded from the probe",
           embed_param="temporal.encoder.embedding.weight")
(RESULT / "a2_dose_precheck.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"dose: raw={raw:.4f} -> clipped next_latent_lambda={lam}", flush=True)
