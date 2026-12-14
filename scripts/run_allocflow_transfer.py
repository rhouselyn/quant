"""Frozen small AllocFlow experiment; publication and each durable stage are explicit."""
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

import allocflow_policy as policy
import allocflow_ledger as ledger

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
ATTEMPT = "a005"
OUT = ROOT / "outputs/allocflow_transfer_small_v1" / ATTEMPT
PARENT = ROOT / "outputs/allocflow_transfer_small_v1/a004"
ASSETS = ROOT / "outputs/rolling_anchor_seeds_v1/seed43/B0"
LIB = ROOT / "outputs/optimizer_activation_v1/frozen_source"
PROTOCOL = "docs/research_20261210_allocflow_transfer_protocol.md"
REVISION = "docs/research_20261211_allocflow_transfer_a005_protocol.md"
SIDES, KINDS, SEEDS = ("L", "S"), ("DET", "GAUSS", "FLOW"), (42, 43)
PARENT_SHARED = tuple(f"embeddings_{part}.{ext}" for part in ("2010", "2014", "validation") for ext in ("npz", "json")) + (
    "train_panel.npz", "train_panel.json", "validation_panel.npz", "validation_panel.json",
    "validation_baseline_bridge.json", "native_only_change.json", "condition.json")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def checkpoint(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def save_npz(path, **arrays):
    temp = Path(str(path) + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def failed_sides(parent):
    """Only completed, explicit business outcomes can activate a new side."""
    assert parent["stage"] == "complete"
    selected, history = parent["selected"], parent["history"]
    assert set(selected) == set(SIDES)
    if not any(selected.values()):
        assert history["status"] == "not_entered"
        return list(SIDES)
    assert history["status"] == "complete"
    for side in SIDES:
        if selected[side] is not None:
            assert type(history["accepted"][side]) is bool
    return [s for s in SIDES if selected[s] is None or not history["accepted"][s]]


def active_sides():
    sides = tuple(read(OUT / "condition.json")["failed_sides"])
    assert set(sides) <= {"S"}, "a005 only changes the short action space"
    return sides


def condition_gate():
    state = read(ROOT / "outputs/research_worker_v1/queue/state/allocflow_transfer_a004_report.json")
    assert state["state"] == "done", "parent report must finish before conditional execution"
    parent = read(PARENT / "complete.json")
    for name, expected in parent["files"].items():
        assert sha(PARENT / name) == expected, ("parent receipt mismatch", name)
    record = dict(failed_sides=[s for s in failed_sides(parent) if s == "S"], parent_report_sha256=sha(PARENT / "complete.json"),
                  parent_manifest_sha256=sha(PARENT / "manifest.json"), rule="only parent short business failure; fixed-gross action-box trial",
                  hypothesis_registered_before_parent_candidate_validation=True)
    write(OUT / "condition.json", record)
    print("conditional sides", record["failed_sides"], flush=True)
    return record


def parent_shared_receipt(check_condition=True):
    """Reuse exact parent data, while all six short heads start fresh."""
    parent = read(PARENT / "complete.json")
    assert parent["stage"] == "complete"
    for name, digest in parent["files"].items():
        assert sha(PARENT / name) == digest, ("parent receipt mismatch", name)
    original = read(PARENT / "condition.json")
    assert original == parent["condition"], "parent activation receipt differs"
    for name in PARENT_SHARED:
        path = PARENT / name
        if path.suffix == ".npz":
            assert read(path.with_suffix(".json"))["sha256"] == sha(path), ("parent array SHA mismatch", name)
        else:
            assert sha(path) == parent["files"][name], ("unregistered parent shared artifact", name)
    assert read(PARENT / "native_only_change.json")["passed"] is True
    assert read(PARENT / "validation_baseline_bridge.json")["passed"] is True
    if check_condition:
        current = read(OUT / "condition.json")
        assert current["failed_sides"] == [s for s in failed_sides(parent) if s == "S"]
        assert current["parent_report_sha256"] == sha(PARENT / "complete.json")
        assert current["parent_manifest_sha256"] == sha(PARENT / "manifest.json")
    return dict(files={name: sha(PARENT / name) for name in PARENT_SHARED if name != "condition.json"},
                parent_report_sha256=sha(PARENT / "complete.json"))


def reuse_parent_data():
    """Copy parent embeddings/panels/receipts, excluding condition and heads."""
    receipt = parent_shared_receipt()
    for name, digest in receipt["files"].items():
        path = OUT / name
        if path.exists():
            assert sha(path) == digest, ("existing parent-data output differs", name)
            continue
        temp = path.with_name(path.name + ".reuse.tmp")
        shutil.copy2(PARENT / name, temp)
        assert sha(temp) == digest
        os.replace(temp, path)
    return receipt


def reuse_embeddings():
    if not active_sides():
        return write(OUT / "reuse.json", dict(status="not_triggered"))
    receipt = reuse_parent_data()
    write(OUT / "reuse.json", dict(status="complete", encoder_training=False,
          parent_report_sha256=receipt["parent_report_sha256"], reused_heads=[], exact_files=receipt["files"]))


def training_gate():
    records = []
    for side in SIDES:
        for kind in KINDS:
            for seed in SEEDS:
                receipt = read(OUT / f"{side}_{kind}_{seed}.json")
                expected = side in active_sides()
                assert receipt["trained"] == expected
                if expected:
                    assert receipt["steps"] == 500 and receipt["checkpoint_sha256"] == sha(path_for(side, kind, seed))
                records.append(dict(side=side, kind=kind, seed=seed, trained=expected))
    write(OUT / "training_gate.json", dict(passed=True, heads=records, active_sides=list(active_sides())))


def model_spec(part):
    records = read(ASSETS / "vectors/train.json")["models"] if part in ("2010", "2014") else read(ASSETS / "vectors/validation.json")["models"]
    record = next(x for x in records if x["cutoff"].startswith(part)) if part in ("2010", "2014") else records[0]
    snap = ROOT / ("outputs/dataset_v2/snapshots/BQ_F0_r2" if part in ("2010", "2014") else
                   "outputs/dataset_v2/standard_v1/snapshots/" + ("history" if part == "history" else "validation"))
    anchor = ASSETS / "anchor_vectors" / ("train_" + part + ".npy" if part in ("2010", "2014") else "final2018.npy")
    return record, snap, anchor


def identity_gate():
    rows = []
    for part in ("2010", "2014", "validation"):
        record, snap, anchor = model_spec(part)
        for file, key in (("config.yaml", "config_sha256"), ("preprocessing.json", "preprocessing_sha256"), ("epoch_8.pt", "checkpoint_sha256")):
            p = Path(record["run"]) / file
            actual = sha(p)
            assert actual == record[key], (p, actual, record[key])
            rows.append(dict(path=str(p), sha256=actual))
        a = np.load(anchor)
        assert a.shape == (128, 128) and np.isfinite(a).all()
        manifest = read(snap / "manifest.json")
        for name, expected in manifest["files"].items():
            assert sha(snap / name) == expected, snap / name
        rows.append(dict(path=str(anchor), sha256=sha(anchor)))
    heads = [policy.PolicyHead(k) for k in KINDS]
    sizes = [sum(p.numel() for p in h.parameters()) for h in heads]
    assert len(set(sizes)) == 1 and max(sizes) <= 200000
    write(OUT / "identity.json", dict(passed=True, encoder_files=rows, head_parameters=sizes[0],
                                      encoder_training=False, vector_cache_requires_export=True))


def export(part):
    sys.path.insert(0, str(LIB / "src"))
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import make_batch
    record, snapshot, anchor = model_spec(part)
    run = Path(record["run"])
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(cache_path=str(snapshot / "weekly.parquet"), market_path=str(snapshot / "market_features.csv"),
               universe_path=str(snapshot / "universe.csv"), scores_only=True,
               frozen_preprocessing=read(run / "preprocessing.json"))
    data = arrays(cfg)
    net = build_model(cfg, data[8], data[9]).eval()
    net.load_state_dict(torch.load(run / "epoch_8.pt", map_location="cpu", weights_only=True))
    for p in net.parameters():
        p.requires_grad_(False)
    dates = pd.DatetimeIndex(data[6])
    if part in ("2010", "2014"):
        ix = np.flatnonzero((dates.year >= int(part)) & (dates.year < int(part) + 4))
    else:
        if part == "validation":
            requested = pd.DatetimeIndex(pd.read_csv(ROOT / "outputs/rank_risk_v1/a005/validation_calendar.csv", parse_dates=["date"]).date)
        else:
            requested = pd.DatetimeIndex(pd.read_csv(ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv", parse_dates=["date"]).date)
        ix = dates.get_indexer(requested)
        assert (ix >= 0).all()
    assert pd.Timestamp(record["cutoff"]).tz_localize(None) <= dates[ix].min()
    kernel = torch.from_numpy(np.load(anchor))
    directory = OUT / ("chunks_" + part)
    directory.mkdir(exist_ok=True)
    chunks, started = [], time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(ix), 4):
            loc = ix[start:start + 4]
            p = directory / (f"{start:04d}.npz")
            receipt = p.with_suffix(".json")
            if not p.exists() or not receipt.exists():
                _, z, score, _ = net(*make_batch(data, loc, cfg, torch.device("cpu")))
                h = (torch.nn.functional.normalize(z, dim=-1) @ kernel.T).cpu().numpy()
                save_npz(p, dates=dates[loc].to_numpy(), symbols=np.asarray(data[7], dtype="U20"),
                         h=h.astype("float32"), available=data[4][loc], score=score.cpu().numpy())
                write(receipt, dict(sha256=sha(p), checkpoint_sha256=record["checkpoint_sha256"]))
            else:
                r = read(receipt)
                assert r["sha256"] == sha(p) and r["checkpoint_sha256"] == record["checkpoint_sha256"]
            chunks.append(p)
            if start % 20 == 0:
                print("export", part, start, len(ix), round(time.monotonic() - started, 1), flush=True)
    values = []
    for p in chunks:
        with np.load(p) as pack:
            values.append({k: pack[k] for k in pack.files})
    keys = ("dates", "h", "available", "score")
    merged = {k: np.concatenate([v[k] for v in values]) for k in keys}
    merged["symbols"] = values[0]["symbols"]
    path = OUT / ("embeddings_" + part + ".npz")
    save_npz(path, **merged)
    write(path.with_suffix(".json"), dict(sha256=sha(path), weeks=len(merged["dates"]), checkpoint=record,
                                       chunks=[dict(file=str(p), sha256=sha(p)) for p in chunks], elapsed=time.monotonic() - started))


def tensor(value, dtype=torch.float64):
    return torch.as_tensor(value, dtype=dtype)


def empty_state(symbols, batch):
    return dict(previous=torch.zeros(batch, symbols, dtype=torch.float64), held=torch.zeros(batch, symbols, dtype=torch.float64),
                trading=torch.zeros(batch, dtype=torch.float64), last=-1,
                entry_alive=torch.ones(batch, dtype=torch.bool), settlement_alive=torch.ones(batch, dtype=torch.bool))


def expand_state(state, batch):
    return {k: v.expand(batch, *v.shape[1:]).clone() if torch.is_tensor(v) else v for k, v in state.items()}


def decision_state(panel, i, state, side, borrow):
    count = state["previous"].shape[0]
    if state["last"] < 0:
        return torch.zeros_like(state["previous"]), state["entry_alive"]
    assert state["last"] == i - 1
    mode = int(panel["mark_mode"][i])
    if mode == 2:
        assert panel["exit_ns"][i - 1] <= panel["decision_ns"][i]
        return state["previous"], state["settlement_alive"]
    assert mode == 1 and panel["entry_ns"][i - 1] <= panel["decision_ns"][i] < panel["exit_ns"][i - 1]
    returns = tensor(panel["mark_returns"][i]).expand(count, -1)
    held = state["held"]
    assert not ((held > 0) & ~torch.isfinite(returns)).any(), "missing quote for a real held position"
    marked_nav = 1 + (1 if side == "L" else -1) * (held * torch.nan_to_num(returns)).sum(-1) - state["trading"]
    if side == "S":
        marked_nav = marked_nav - held.sum(-1) * borrow * float(panel["elapsed_days"][i]) / 365
    # The old interval's full settlement can still be in the future at this Friday.
    alive = state["entry_alive"] & torch.isfinite(marked_nav) & (marked_nav > 0)
    safe_held = torch.where(alive[:, None], held, torch.zeros_like(held))
    result = ledger.decision_mark_torch(safe_held, returns, torch.where(alive, state["trading"], 0.),
                                        1 if side == "L" else -1, borrow, float(panel["elapsed_days"][i]))
    return result["marked_weights"], alive


def features(panel, i, state, side, borrow):
    ids = np.asarray(panel["roster_" + side][i])
    ids = ids[ids >= 0]
    marked, alive = decision_state(panel, i, state, side, borrow)
    batch = marked.shape[0]
    h = tensor(panel["h"][i, ids], torch.float32)
    good = tensor(panel["available"][i, ids], torch.bool)
    score = np.asarray(panel["policy_score_" + side][i, ids], dtype=float)
    finite = np.isfinite(score)
    score = np.where(finite, (score - np.nanmean(score)) / (np.nanstd(score) + 1e-6), 0.) if len(score) and finite.any() else np.zeros(len(ids))
    score = tensor(np.clip(score, -6, 6), torch.float32)
    core = torch.where(good[:, None], h, 0.).expand(batch, -1, -1)
    p = marked[:, ids]
    stock = torch.cat((core, score.expand(batch, -1)[..., None],
                       ((1 if side == "L" else -1) * p).float()[..., None],
                       (p > 0).float()[..., None],
                       ((~good) | tensor(~finite, torch.bool)).float().expand(batch, -1)[..., None]), -1)
    pool = tensor(panel["pool"][i], torch.float32).expand(batch, -1)
    gross = marked.sum(-1)
    context = torch.cat((pool, torch.stack((gross, 1 - gross, gross - p.sum(-1), alive.double()), -1).float()), -1)
    assert stock.shape[-1] == context.shape[-1] == 132
    return ids, stock, context, alive


def teacher_action(panel, i, side, batch):
    ids = panel["roster_" + side][i]
    ids = ids[ids >= 0]
    q = tensor(panel["teacher_" + side][i, :len(ids)])
    assert not len(q) or torch.allclose(q.sum(), q.new_tensor(1.), atol=1e-10, rtol=0)
    cap = min(1., len(ids) / (20 if side == "L" else 10)) * (1. if side == "L" else .72)
    desired = torch.zeros(batch, len(panel["symbols"]), dtype=torch.float64)
    desired[:, ids] = cap * q
    return desired


def settle(panel, i, state, desired, side, fee, borrow, alive):
    entry_alive = state["settlement_alive"] & alive
    previous = torch.where(entry_alive[:, None], state["previous"], 0.)
    desired = torch.where(entry_alive[:, None], desired, 0.)
    result = ledger.settle_torch(previous, desired, tensor(panel["returns_" + side][i]),
                                 panel["fill_" + side][i], 1 if side == "L" else -1, fee, borrow, float(panel["borrow_days"][i]))
    net = result["net"]
    settled_alive = entry_alive & torch.isfinite(net) & (net > -1)
    following = torch.where(settled_alive[:, None], result["next_previous"], 0.)
    new = dict(previous=following, held=result["held"], trading=result["trading_cost"], last=i,
               entry_alive=entry_alive, settlement_alive=settled_alive)
    return new, result


def teachers(panel, side, fee=30):
    state, warms, returns = empty_state(len(panel["symbols"]), 1), [], []
    borrow = .12 if fee == 30 else .0835
    with torch.no_grad():
        for i in range(len(panel["dates"])):
            warms.append({k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()})
            # Verify the teacher's decision marks even though its action ignores them.
            _, alive = decision_state(panel, i, state, side, borrow)
            assert alive.all(), "teacher bankruptcy at decision"
            state, result = settle(panel, i, state, teacher_action(panel, i, side, 1), side, fee, borrow, alive)
            assert state["settlement_alive"].all(), "teacher bankruptcy at settlement"
            returns.append(float(result["net"][0]))
    return warms, tensor(returns)


def deploy(head, panel, i, ids, stock, context, side, seed):
    if head.kind == "FLOW":
        noise = policy.stable_noise(str(panel["dates"][i]), panel["symbols"][ids], seed, side).to(stock.dtype)
        return policy.euler(head, noise.expand(stock.shape[0], -1), stock, context)
    return head.mean(stock, context)


def deploy_gross(head, panel, i, stock, context, side, seed):
    if head.kind == "FLOW":
        noise = policy.stable_noise(str(panel["dates"][i]), ["__GROSS__"], seed, side).to(stock.dtype)
        return policy.euler(head, noise.expand(stock.shape[0], -1), stock, context)
    return head.mean(stock, context)


def rollout(head, panel, start, side, seed, warm, generator=None, stochastic=False, gross_head=None):
    batch = 4 if stochastic else 1
    state = expand_state(warm, batch)
    nets, samples = [], []
    for i in range(start, start + 6):
        ids, stock, context, alive = features(panel, i, state, side, .12)
        desired = torch.zeros(batch, len(panel["symbols"]), dtype=torch.float64)
        if len(ids):
            query, condition = (stock.detach(), context.detach()) if stochastic else (stock, context)
            if gross_head is not None:
                with torch.no_grad():
                    z = deploy(head, panel, i, ids, query, condition, side, seed)
                gross_stock = query.mean(1, keepdim=True)
                if stochastic:
                    fn = policy.flow_rollout if gross_head.kind == "FLOW" else policy.gaussian_rollout
                    states, logs = fn(gross_head, gross_stock, condition, generator)
                    zg = states[:, -1, 0]
                    samples.append((states, logs, gross_stock, condition))
                else:
                    zg = deploy_gross(gross_head, panel, i, gross_stock, condition, side, seed)[:, 0]
                cap = .72 * min(1., len(ids) / 10)
                g = cap * (1 + .25 * zg).clamp(0, 1)
                allocated = policy.decode(z, side, gross=g).abs()
            elif stochastic:
                fn = policy.flow_rollout if head.kind == "FLOW" else policy.gaussian_rollout
                states, logs = fn(head, query, condition, generator)
                allocated = policy.decode(states[:, -1], side).abs()
                samples.append((states, logs, query, condition))
            else:
                z = deploy(head, panel, i, ids, query, condition, side, seed)
                allocated = policy.decode(z, side).abs()
            desired[:, ids] = allocated * alive[:, None]
        state, result = settle(panel, i, state, desired, side, 30, .12, alive)
        nets.append(torch.where(state["settlement_alive"], result["net"], result["net"].new_full(result["net"].shape, -1.)))
    return torch.stack(nets, -1), samples


def load_panel(phase):
    import allocflow_data as data
    panel = data.load_panel(OUT, phase)
    h, available = panel["h"], panel["available"]
    panel["pool"] = np.stack([h[i, available[i]].mean(0) if available[i].any() else np.zeros(128) for i in range(len(h))]).astype("float32")
    return panel


def path_for(side, kind, seed, cash=False):
    return OUT / (f"{'cash_' if cash else ''}{side}_{kind}_{seed}.pt")


def loaded_head(side, kind, seed, cash=False, stage=None):
    receipt = read(OUT / (f"cash_{kind}_{seed}.json" if cash else f"{side}_{kind}_{seed}.json"))
    assert receipt["checkpoint_sha256"] == sha(path_for(side, kind, seed, cash))
    ck = torch.load(path_for(side, kind, seed, cash), map_location="cpu", weights_only=False)
    head = policy.PolicyHead(kind)
    key = "il" if stage == "IL" else "net"
    head.load_state_dict(ck[key])
    return head.eval(), ck


def train(side, kind, seed, cash=False):
    if side not in active_sides():
        name = f"cash_{kind}_{seed}.json" if cash else f"{side}_{kind}_{seed}.json"
        return write(OUT / name, dict(status="not_triggered", trained=False, reason="side outside the a005 short-only trigger"))
    if cash:
        write(OUT / f"cash_{kind}_{seed}.json", dict(status="not_triggered", trained=False, reason="a005 fixes gross exposure"))
        return
    panel = load_panel("train")
    starts = panel["window_starts_" + side]
    assert len(starts) >= 16, "too few complete training paths"
    warms, teacher_returns = teachers(panel, side)
    torch.manual_seed(seed)
    head = policy.PolicyHead(kind)
    core = None
    if cash:
        core, _ = loaded_head(side, kind, seed)
        for p in core.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    path = path_for(side, kind, seed, cash)
    il_steps = 100 if cash else 300
    begin, il_state, logs, ref = 0, None, [], None
    if path.exists():
        ck = torch.load(path, weights_only=False, map_location="cpu")
        assert ck["panel_sha256"] == sha(OUT / "train_panel.npz")
        head.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        begin, il_state, logs = ck["step"], ck.get("il"), ck["logs"]
        torch.set_rng_state(ck["torch_rng"])
    if begin >= il_steps:
        ref = copy.deepcopy(head)
        ref.load_state_dict(il_state)
        ref.eval().requires_grad_(False)
    started = time.monotonic()
    for step in range(begin, il_steps + 200):
        rng = np.random.default_rng(seed * 100000 + step)
        generator = torch.Generator().manual_seed(seed * 100000 + step)
        head.train()
        if step < il_steps:
            losses = []
            stocks, contexts, targets, noises, times = [], [], [], [], []
            for i in rng.integers(len(panel["dates"]), size=16):
                ids, stock, context, alive = features(panel, int(i), warms[i], side, .12)
                if not len(ids):
                    continue
                q = tensor(panel["teacher_" + side][i, :len(ids)])[None]
                target = policy.teacher_latent(q).float()
                if cash:
                    stock = stock.mean(1, keepdim=True)
                    target = torch.zeros(1, 1)
                    if kind == "FLOW":
                        eps = torch.randn(1, 1, generator=generator)
                        tau = .999 * torch.rand(1, generator=generator)
                        x = (1 - tau[:, None]) * eps
                        v = head(x, tau, stock, context)
                        endpoint = x + (1 - tau[:, None]) * v
                        loss = (v + eps).square().mean()
                    else:
                        endpoint = head.mean(stock, context)
                        loss = endpoint.square().mean()
                    g = (1 + .25 * endpoint).clamp(0, 1)
                    loss = loss + .1 * torch.nn.functional.huber_loss(72 * g, 72 * torch.ones_like(g), delta=1.)
                else:
                    stocks.append(stock); contexts.append(context); targets.append(target)
                    if kind == "FLOW":
                        # Preserve the old per-example noise/time draw order.
                        noises.append(torch.randn(target.shape, generator=generator))
                        times.append(.999 * torch.rand(target.shape[0], generator=generator))
                if cash:
                    losses.append(loss)
            if cash:
                assert losses
                loss = torch.stack(losses).mean()
            else:
                assert stocks and len({s.shape[1] for s in stocks}) == 1
                loss = policy.imitation_loss(head, torch.cat(targets), torch.cat(stocks), torch.cat(contexts), side, generator,
                                             **(dict(flow_noise=torch.cat(noises), flow_time=torch.cat(times)) if kind == "FLOW" else {}))
        else:
            losses = []
            for start in rng.choice(starts, size=2, replace=True):
                start = int(start)
                if kind == "DET":
                    rets, _ = rollout(head, panel, start, side, seed, warms[start])
                    loss_path = -ledger.sixweek_reward_torch(rets, teacher_returns[start:start + 6]).mean()
                else:
                    with torch.no_grad():
                        rets, samples = rollout(core if cash else head, panel, start, side, seed, warms[start], generator, True, head if cash else None)
                        reward = ledger.sixweek_reward_torch(rets, teacher_returns[start:start + 6])
                        advantage = ((reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6)).clamp(-5, 5)
                    pieces = []
                    for states, old_log, stock, context in samples:
                        new_log = policy.recompute(head, states, stock, context)
                        ratio = (new_log - old_log).exp()
                        a = advantage[:, None]
                        clipped = torch.minimum(ratio * a, ratio.clamp(.999, 1.001) * a)
                        pieces.append((-clipped + .004 * policy.reference_kl(head, ref, states, stock, context)).mean())
                    assert pieces
                    loss_path = torch.stack(pieces).mean()
                losses.append(loss_path)
            loss = torch.stack(losses).mean()
        assert torch.isfinite(loss), (side, kind, seed, step)
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        assert torch.isfinite(norm)
        opt.step()
        if step + 1 == il_steps:
            il_state = copy.deepcopy(head.state_dict())
            ref = copy.deepcopy(head).eval().requires_grad_(False)
            opt = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
        logs.append(dict(step=step + 1, stage="IL" if step < il_steps else "reward", loss=float(loss.detach()), grad_norm=float(norm)))
        if (step + 1) % 50 == 0:
            checkpoint(path, dict(net=head.state_dict(), il=il_state, opt=opt.state_dict(), step=step + 1, logs=logs,
                                  torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                                  sampler_seed=seed * 100000 + step, panel_sha256=sha(OUT / "train_panel.npz")))
            print("train", side, kind, seed, "cash" if cash else "fixed", step + 1, float(loss.detach()), round(time.monotonic() - started, 1), flush=True)
    receipt = dict(status="complete", trained=True, side=side, kind=kind, seed=seed, cash=cash, steps=il_steps + 200,
                   checkpoint_sha256=sha(path), parameters=sum(p.numel() for p in head.parameters()), elapsed=time.monotonic() - started)
    write(OUT / (f"cash_{kind}_{seed}.json" if cash else f"{side}_{kind}_{seed}.json"), receipt)


def selfcheck():
    """Finite forward, asset-order and exact optimizer/RNG resume before publication."""
    torch.manual_seed(9)
    stock, context = torch.randn(2, 10, 132), torch.randn(2, 132)
    for kind in KINDS:
        head = policy.PolicyHead(kind)
        target = policy.teacher_latent(policy.bounded_weights(torch.randn(2, 10) * .1)).float()
        opt = torch.optim.AdamW(head.parameters(), lr=.001)
        for step in range(4):
            loss = policy.imitation_loss(head, target, stock, context, "S", torch.Generator().manual_seed(step))
            opt.zero_grad(); loss.backward(); opt.step()
            if step == 1:
                saved = copy.deepcopy(dict(net=head.state_dict(), opt=opt.state_dict()))
        twin = policy.PolicyHead(kind)
        twin.load_state_dict(saved["net"])
        twin_opt = torch.optim.AdamW(twin.parameters(), lr=.001)
        twin_opt.load_state_dict(saved["opt"])
        for step in range(2, 4):
            loss = policy.imitation_loss(twin, target, stock, context, "S", torch.Generator().manual_seed(step))
            twin_opt.zero_grad(); loss.backward(); twin_opt.step()
        assert all(torch.equal(a, b) for a, b in zip(head.parameters(), twin.parameters())), kind
    panel = synthetic_panel()
    warm, teacher_r = teachers(panel, "S")
    # A future settlement outcome cannot change the still-open Friday state.
    a = empty_state(20, 1)
    a, _ = settle(panel, 0, a, teacher_action(panel, 0, "S", 1), "S", 30, .12, a["entry_alive"])
    changed = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in panel.items()}
    changed["returns_S"][0] = 2.
    b = empty_state(20, 1)
    b, _ = settle(changed, 0, b, teacher_action(changed, 0, "S", 1), "S", 30, .12, b["entry_alive"])
    assert not b["settlement_alive"].all()
    fa, fb = features(panel, 1, a, "S", .12), features(changed, 1, b, "S", .12)
    assert torch.equal(fa[1], fb[1]) and torch.equal(fa[2], fb[2])
    for kind in ("GAUSS", "FLOW"):
        torch.manual_seed(19)
        head = policy.PolicyHead(kind)
        reference = copy.deepcopy(head).eval().requires_grad_(False)
        opt = torch.optim.AdamW(head.parameters(), lr=.0001)
        original = copy.deepcopy(head.state_dict())
        def update(net, optimizer, step):
            with torch.no_grad():
                rets, samples = rollout(net, panel, 0, "S", 42, warm[0], torch.Generator().manual_seed(100 + step), True)
                rewards = ledger.sixweek_reward_torch(rets, teacher_r)
                adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
            terms = []
            for states, old, stocks, ctx in samples:
                log = policy.recompute(net, states, stocks, ctx)
                terms.append((-(log - old).exp() * adv[:, None] + .004 * policy.reference_kl(net, reference, states, stocks, ctx)).mean())
            loss = torch.stack(terms).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            assert torch.isfinite(loss)
        update(head, opt, 0)
        saved = copy.deepcopy(dict(net=head.state_dict(), opt=opt.state_dict()))
        update(head, opt, 1)
        twin = policy.PolicyHead(kind)
        twin.load_state_dict(saved["net"])
        twin_opt = torch.optim.AdamW(twin.parameters(), lr=.0001)
        twin_opt.load_state_dict(saved["opt"])
        update(twin, twin_opt, 1)
        assert all(torch.equal(a, b) for a, b in zip(head.parameters(), twin.parameters())), kind
        assert any(not torch.equal(original[k], v) for k, v in head.state_dict().items()), kind
    return dict(optimizer_resume_exact=True, policy_gradient_resume_exact=True,
                future_settlement_does_not_change_friday_input=True, synthetic_updates_only=True)


def synthetic_panel():
    rng = np.random.default_rng(17)
    dates = pd.date_range("2016-01-08", periods=6, freq="7D").to_numpy()
    clock = dates.astype("datetime64[ns]").astype("int64")
    h = rng.normal(size=(6, 20, 128)).astype("float32")
    p = dict(dates=dates, symbols=np.asarray([f"S{i:02}" for i in range(20)]), h=h,
             pool=h.mean(1), available=np.ones((6, 20), dtype=bool), score=rng.normal(size=(6, 20)),
             decision_ns=clock + 15 * 3600 * 10**9, entry_ns=clock + (3 * 24 + 9.5) * 3600 * 10**9,
             exit_ns=clock + (10 * 24 + 9.5) * 3600 * 10**9,
             mark_mode=np.asarray([0, 1, 1, 1, 1, 1]), elapsed_days=np.full(6, 4.229166666666667),
             mark_returns=np.broadcast_to(np.linspace(-.01, .01, 20), (6, 20)).copy(), borrow_days=np.full(6, 7.))
    for side, n in (("L", 20), ("S", 10)):
        p["roster_" + side] = np.tile(np.arange(n), (6, 1))
        p["teacher_" + side] = np.full((6, n), 1 / n)
        p["returns_" + side] = rng.normal(0, .025, (6, 20))
        p["fill_" + side] = np.ones((6, 20), dtype=bool)
        p["policy_score_" + side] = p["score"].copy()
    return p


def evaluate_book(panel, heads, seeds, side, fee, cash_heads=None):
    state = empty_state(len(panel["symbols"]), 1)
    weeks, targets, events = [], [], []
    borrow = .12 if fee == 30 else .0835
    with torch.no_grad():
        for i, day in enumerate(panel["dates"]):
            ids, stock, context, alive = features(panel, i, state, side, borrow)
            assert alive.all(), "decision bankruptcy: candidate rejected"
            weights = []
            for j, (head, seed) in enumerate(zip(heads, seeds)):
                if not len(ids):
                    weights.append(torch.empty(1, 0, dtype=torch.float64)); continue
                z = deploy(head, panel, i, ids, stock, context, side, seed)
                gross = None
                if cash_heads is not None:
                    zh = deploy_gross(cash_heads[j], panel, i, stock.mean(1, keepdim=True), context, side, seed)[:, 0]
                    gross = .72 * min(1., len(ids) / 10) * (1 + .25 * zh).clamp(0, 1)
                weights.append(policy.decode(z, side, gross).abs())
            desired = torch.zeros_like(state["previous"])
            if len(ids):
                desired[:, ids] = torch.stack(weights).mean(0)
            state, result = settle(panel, i, state, desired, side, fee, borrow, alive)
            assert state["settlement_alive"].all(), "settlement bankruptcy: candidate rejected"
            row = dict(date=pd.Timestamp(day), fee=fee, entry_at=pd.Timestamp(int(panel["entry_ns"][i]), tz="UTC"),
                       exit_at=pd.Timestamp(int(panel["exit_ns"][i]), tz="UTC"),
                       intended_gross=float(desired.sum()), **{k: float(result[k][0]) for k in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost")})
            row.update(long_w=float(result["held"].sum()) if side == "L" else 0., short_w=float(result["held"].sum()) if side == "S" else 0.)
            weeks.append(row)
            for j in ids:
                targets.append(dict(date=pd.Timestamp(day), symbol=str(panel["symbols"][j]), target=float(desired[0, j])))
                events.append(dict(date=pd.Timestamp(day), fee=fee, side=1 if side == "L" else -1, symbol=str(panel["symbols"][j]),
                                   desired=float(desired[0, j]), filled=float(result["held"][0, j]), asset_r=float(np.nan_to_num(panel["returns_" + side][i, j]))))
    return pd.DataFrame(weeks), pd.DataFrame(targets), pd.DataFrame(events)


def fixed_book(panel, orders, side, fee):
    """Reprice already-decided targets; this does not call a policy or alter dates."""
    state, rows = empty_state(len(panel["symbols"]), 1), []
    for i, day in enumerate(panel["dates"]):
        state, result = settle(panel, i, state, tensor(orders[i])[None], side, fee,
                               .12 if fee == 30 else .0835, state["settlement_alive"])
        assert state["settlement_alive"].all()
        rows.append(dict(date=pd.Timestamp(day), fee=fee,
                         entry_at=pd.Timestamp(int(panel["entry_ns"][i]), tz="UTC"),
                         exit_at=pd.Timestamp(int(panel["exit_ns"][i]), tz="UTC"),
                         **{k: float(result[k][0]) for k in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost")}))
    return pd.DataFrame(rows)


def audit_targets(phase, weeks, targets):
    """Independently replay every exported book with the original frozen parent."""
    import importlib.util
    path = ROOT / "outputs/rank_risk_v1/a005/source/rank_risk_parent.py"
    spec = importlib.util.spec_from_file_location("allocflow_independent_parent", path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    frame = pd.read_parquet(ROOT / f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear/L20.parquet")
    errors = []
    for (arm, fee), w in weeks.groupby(["arm", "fee"]):
        side = 1 if arm.startswith("L") else -1
        intended = targets[targets.arm.eq(arm) & targets.fee.eq(fee)]
        by_date = {d: {(side, str(r.symbol)): float(r.target) for r in g.itertuples()} for d, g in intended.groupby("date")}
        dates = pd.DatetimeIndex(w.date)
        original, _ = parent.replay(frame[frame.date.isin(dates)], dates, (20, 10, 0., 0.), fee,
                                    .12 if fee == 30 else .0835, target_picker=lambda g, *_: by_date.get(g.date.iloc[0], {}))
        keys = ["net", "gross_ret", "turnover", "trading_cost", "borrow_cost"]
        error = float(np.abs(w[keys].to_numpy() - original[keys].to_numpy()).max())
        assert error <= 1e-10, (arm, fee, error)
        errors.append(dict(arm=arm, fee=int(fee), rows=len(w), max_abs_error=error))
    return errors


def performance(frame):
    r = frame.net.to_numpy(float)
    nav = np.r_[1., np.cumprod(1 + r)]
    elapsed = (frame.exit_at.max() - frame.entry_at.min()).total_seconds() / 86400
    return dict(cagr=float(np.expm1(np.log1p(r).sum() * 365.2425 / elapsed)), weekly_bps=float(r.mean() * 1e4),
                sharpe=float(r.mean() / r.std(ddof=1) * np.sqrt(52)) if r.std(ddof=1) > 1e-12 else 0.,
                max_drawdown=float((1 - nav / np.maximum.accumulate(nav)).max()), mean_turnover=float(frame.turnover.mean()))


def business(candidate, control):
    a, b = performance(candidate), performance(control)
    return all(a[k] > b[k] for k in ("cagr", "weekly_bps", "sharpe")) and a["max_drawdown"] < b["max_drawdown"]


def paired_interval(candidate, control):
    a = candidate.set_index("date").net.sort_index()
    b = control.set_index("date").net.sort_index()
    assert a.index.equals(b.index)
    delta = (a - b).to_numpy(float)
    assert len(delta) >= 8
    rng = np.random.default_rng(20261210)
    starts = rng.integers(0, len(delta) - 7, size=(5000, math.ceil(len(delta) / 8)))
    ids = (starts[..., None] + np.arange(8)).reshape(5000, -1)[:, :len(delta)]
    means = delta[ids].mean(1)
    point = delta.mean()
    lo, hi = np.quantile(means, [.025, .975])
    p = (1 + int(((means - point) >= point).sum())) / 5001
    return dict(mean_delta_bps=float(point * 1e4), lower95_bps=float(lo * 1e4), upper95_bps=float(hi * 1e4),
                p_one_sided=float(p), weeks=len(delta))


def statistics(weeks):
    import allocflow_data as data
    rows = []
    for arm in ("L_FLOW_RL_ens", "S_FLOW_RL_ens", "S_CASH_FLOW_RL_ens"):
        side = arm[0]
        for control in ("incumbent", "GAUSS"):
            candidate = weeks[weeks.arm.eq(arm) & weeks.fee.eq(30)]
            if candidate.empty:
                rows.append(dict(arm=arm, control=control, p_one_sided=1., skipped=True)); continue
            b = data.baseline_weeks(ROOT, "validation", "L_TAIL40" if side == "L" else "S_DIRECT90") if control == "incumbent" else weeks[weeks.arm.eq(arm.replace("FLOW", "GAUSS"))]
            rows.append(dict(arm=arm, control=control, skipped=False, **paired_interval(candidate, b[b.fee.eq(30)])))
    order = sorted(range(6), key=lambda i: rows[i]["p_one_sided"])
    running = 0.
    for rank, index in enumerate(order):
        running = min(1., max(running, (6 - rank) * rows[index]["p_one_sided"]))
        rows[index].update(p_holm=running, positive_evidence=bool(running <= .05 and rows[index].get("mean_delta_bps", 0) > 0))
    pd.DataFrame(rows).to_csv(OUT / "paired_intervals.csv", index=False)
    return rows


def validation(cash=False):
    import allocflow_data as data
    if cash:
        return write(OUT / "cash_validation.json", dict(status="not_triggered", trained=False, reason="a005 fixes gross exposure"))
    if not active_sides():
        return write(OUT / "fixed_validation.json", dict(status="not_triggered", summary={}, cash_trigger=False))
    panel = load_panel("validation")
    all_weeks, all_targets, all_events, summary = [], [], [], {}
    sides = ("S",) if cash else active_sides()
    for side in sides:
        for kind in (("GAUSS", "FLOW") if cash else KINDS):
            for stage in (("RL",) if cash else ("IL", "RL")):
                heads = [loaded_head(side, kind, seed, cash, stage)[0] for seed in SEEDS]
                core = [loaded_head(side, kind, seed)[0] for seed in SEEDS] if cash else heads
                members = [("ens", core, list(SEEDS), heads if cash else None)]
                if stage == "RL":
                    members += [(str(seed), [core[j]], [seed], [heads[j]] if cash else None) for j, seed in enumerate(SEEDS)]
                for member, models, seeds, gross_models in members:
                    arm = f"{side}_{'CASH_' if cash else ''}{kind}_{stage}_{member}"
                    for fee in (10, 30):
                        w, t, e = evaluate_book(panel, models, seeds, side, fee, gross_models)
                        all_weeks.append(w.assign(arm=arm)); all_targets.append(t.assign(arm=arm, fee=fee)); all_events.append(e.assign(arm=arm))
                        summary[arm + "_" + str(fee)] = performance(w)
                        print("validation", arm, fee, summary[arm + "_" + str(fee)], flush=True)
    weeks, targets, events = (pd.concat(a, ignore_index=True) for a in (all_weeks, all_targets, all_events))
    stem = "cash_validation" if cash else "fixed_validation"
    audits = audit_targets("validation", weeks, targets)
    # Same frozen high-fee intentions isolate repricing from closed-loop state changes.
    repriced, controls = [], []
    for arm, intents in targets[targets.fee.eq(30)].groupby("arm"):
        side = arm[0]
        orders = intents.pivot(index="date", columns="symbol", values="target").reindex(
            index=pd.DatetimeIndex(panel["dates"]), columns=panel["symbols"]).fillna(0.).to_numpy()
        for fee in (10, 30):
            repriced.append(fixed_book(panel, orders, side, fee).assign(arm=arm))
        if cash:
            b = data.baseline_orders(ROOT, "validation", "S_DIRECT90", panel["symbols"], pd.DatetimeIndex(panel["dates"]))
            normalized = np.divide(b, b.sum(1, keepdims=True), out=np.zeros_like(b), where=b.sum(1, keepdims=True) > 0)
            for fee in (10, 30):
                source = targets[targets.arm.eq(arm) & targets.fee.eq(fee)]
                gross = source.groupby("date").target.sum().reindex(pd.DatetimeIndex(panel["dates"]), fill_value=0).to_numpy()
                controls.append(fixed_book(panel, normalized * gross[:, None], "S", fee).assign(arm=arm + "_same_g_incumbent"))
    weeks.to_parquet(OUT / (stem + "_weeks.parquet"), index=False)
    targets.to_parquet(OUT / (stem + "_targets.parquet"), index=False)
    events.to_parquet(OUT / (stem + "_events.parquet"), index=False)
    pd.concat(repriced, ignore_index=True).to_parquet(OUT / (stem + "_repriced.parquet"), index=False)
    if controls:
        pd.concat(controls, ignore_index=True).to_parquet(OUT / "cash_same_g_control.parquet", index=False)
    trigger = False
    write(OUT / (stem + ".json"), dict(summary=summary, cash_trigger=bool(trigger), independent_audit=audits,
                                      weeks_sha256=sha(OUT / (stem + "_weeks.parquet"))))


def select():
    import allocflow_data as data
    if not active_sides():
        return write(OUT / "selection.json", dict(selected={}, business_gates={}, mechanism_gates={}, statistical_tests=[]))
    fixed = pd.read_parquet(OUT / "fixed_validation_weeks.parquet")
    if read(OUT / "fixed_validation.json")["cash_trigger"]:
        fixed = pd.concat([fixed, pd.read_parquet(OUT / "cash_validation_weeks.parquet")], ignore_index=True)
    selected, gates = {}, {}
    for side in active_sides():
        baseline = data.baseline_weeks(ROOT, "validation", "L_TAIL40" if side == "L" else "S_DIRECT90")
        candidates = [f"{side}_FLOW_RL_ens"] + (["S_CASH_FLOW_RL_ens"] if side == "S" and read(OUT / "fixed_validation.json")["cash_trigger"] else [])
        eligible = []
        for arm in candidates:
            w = fixed[fixed.arm.eq(arm)]
            ok = all(business(w[w.fee.eq(f)], baseline[baseline.fee.eq(f)]) for f in (10, 30))
            if side == "S":
                risk = data.baseline_weeks(ROOT, "validation", "S_STATIC90")
                ok = ok and all(performance(w[w.fee.eq(f)])["max_drawdown"] <= performance(risk[risk.fee.eq(f)])["max_drawdown"] for f in (10, 30))
            seed_prefix = arm.rsplit("_", 1)[0]
            ok = ok and all(fixed.query("arm == @m and fee == 30").net.mean() > baseline[baseline.fee.eq(30)].net.mean()
                            for m in (seed_prefix + "_42", seed_prefix + "_43"))
            gates[arm] = bool(ok)
            if ok:
                gain = min(performance(w[w.fee.eq(f)])["cagr"] - performance(baseline[baseline.fee.eq(f)])["cagr"] for f in (10, 30))
                eligible.append((gain, "CASH" not in arm, arm))
        selected[side] = max(eligible)[2] if eligible else None
    mechanism = {}
    for arm in gates:
        f = fixed[fixed.arm.eq(arm)]
        g = fixed[fixed.arm.eq(arm.replace("FLOW", "GAUSS"))]
        mechanism[arm] = all(performance(f[f.fee.eq(fee)])["weekly_bps"] > performance(g[g.fee.eq(fee)])["weekly_bps"]
                             and performance(f[f.fee.eq(fee)])["cagr"] >= performance(g[g.fee.eq(fee)])["cagr"]
                             and performance(f[f.fee.eq(fee)])["sharpe"] >= performance(g[g.fee.eq(fee)])["sharpe"]
                             and performance(f[f.fee.eq(fee)])["max_drawdown"] <= performance(g[g.fee.eq(fee)])["max_drawdown"] for fee in (10, 30))
    write(OUT / "selection.json", dict(selected=selected, business_gates=gates, mechanism_gates=mechanism,
                                       statistical_tests=statistics(fixed),
                                       fixed_validation=sha(OUT / "fixed_validation.json"), historical_exposure="previously_read"))


def history():
    import allocflow_data as data
    lock = read(OUT / "selection.json")
    if not any(lock["selected"].values()):
        return write(OUT / "history.json", dict(status="not_entered", reason="no candidate passed validation", candidate_history_read=False))
    export("history")
    data.prepare_panel(ROOT, OUT, "test", native_sides=[s for s, arm in lock["selected"].items() if arm])
    panel = load_panel("test")
    bridge = data.baseline_bridge(ROOT, OUT, "test", panel)
    weeks, targets, events, controls, accepted, summary = [], [], [], [], {}, {}
    for side, arm in lock["selected"].items():
        if arm is None:
            accepted[side] = False; continue
        cash = "CASH" in arm
        heads = [loaded_head(side, "FLOW", seed)[0] for seed in SEEDS]
        gross_heads = [loaded_head(side, "FLOW", seed, True)[0] for seed in SEEDS] if cash else None
        reference = data.baseline_weeks(ROOT, "test", "L_TAIL40" if side == "L" else "S_DIRECT90")
        passed = []
        for fee in (10, 30):
            w, t, e = evaluate_book(panel, heads, list(SEEDS), side, fee, gross_heads)
            weeks.append(w.assign(arm=arm)); targets.append(t.assign(arm=arm, fee=fee)); events.append(e.assign(arm=arm))
            base = reference[reference.fee.eq(fee)]
            gate = business(w, base)
            gate = gate and performance(w[w.date.dt.year <= 2025])["cagr"] > performance(base[base.date.dt.year <= 2025])["cagr"]
            if side == "S":
                risk = data.baseline_weeks(ROOT, "test", "S_STATIC90")
                gate = gate and performance(w)["max_drawdown"] <= performance(risk[risk.fee.eq(fee)])["max_drawdown"]
            passed.append(gate)
            summary[arm + "_" + str(fee)] = dict(**performance(w), **paired_interval(w, base), passed=bool(gate))
            if cash:
                b = data.baseline_orders(ROOT, "test", "S_DIRECT90", panel["symbols"], pd.DatetimeIndex(panel["dates"]))
                q = np.divide(b, b.sum(1, keepdims=True), out=np.zeros_like(b), where=b.sum(1, keepdims=True) > 0)
                gross = t.groupby("date").target.sum().reindex(pd.DatetimeIndex(panel["dates"]), fill_value=0).to_numpy()
                control = fixed_book(panel, q * gross[:, None], side, fee)
                controls.append(control.assign(arm=arm + "_same_g_incumbent"))
                summary[arm + "_" + str(fee)]["same_g_control"] = dict(**performance(control), **paired_interval(w, control))
        accepted[side] = bool(all(passed))
    all_weeks, all_targets = pd.concat(weeks, ignore_index=True), pd.concat(targets, ignore_index=True)
    audit = audit_targets("test", all_weeks, all_targets)
    for name, frames in (("weeks", weeks), ("targets", targets), ("events", events)):
        pd.concat(frames, ignore_index=True).to_parquet(OUT / ("history_" + name + ".parquet"), index=False)
    if controls:
        pd.concat(controls, ignore_index=True).to_parquet(OUT / "history_same_g_control.parquet", index=False)
    write(OUT / "history.json", dict(status="complete", previously_read_history=True, accepted=accepted, summary=summary,
                                    baseline_bridge=bridge, independent_audit=audit, selection_sha256=sha(OUT / "selection.json")))


def report():
    lock = read(OUT / "selection.json")
    history_result = read(OUT / "history.json")
    if not active_sides():
        return write(OUT / "complete.json", dict(stage="complete", status="not_triggered", selected={}, history=history_result,
                                                 reason="short-only action-space trial not triggered", condition=read(OUT / "condition.json")))
    frames = [pd.read_parquet(OUT / "fixed_validation_weeks.parquet")]
    if read(OUT / "fixed_validation.json")["cash_trigger"]:
        frames.append(pd.read_parquet(OUT / "cash_validation_weeks.parquet"))
    weeks = pd.concat(frames, ignore_index=True)
    detail = []
    for (arm, fee), group in weeks.groupby(["arm", "fee"]):
        for period, part in [("all", group), *group.groupby(group.date.dt.year)]:
            detail.append(dict(arm=arm, fee=int(fee), period=str(period), **performance(part),
                               gross_bps=float(part.gross_ret.mean() * 1e4), trading_bps=float(part.trading_cost.mean() * 1e4),
                               borrow_bps=float(part.borrow_cost.mean() * 1e4)))
    pd.DataFrame(detail).to_csv(OUT / "validation_metrics.csv", index=False)
    original = pd.read_parquet(PARENT / "fixed_validation_weeks.parquet")
    paired = []
    for (arm, fee), group in weeks.groupby(["arm", "fee"]):
        baseline = original[original.arm.eq(arm) & original.fee.eq(fee)]
        if not baseline.empty:
            paired.append(dict(arm=arm, fee=int(fee), **paired_interval(group, baseline),
                               parent_cagr=performance(baseline)["cagr"], current_cagr=performance(group)["cagr"]))
    pd.DataFrame(paired).to_csv(OUT / "between_attempts.csv", index=False)
    write(OUT / "complete.json", dict(stage="complete", selected=lock["selected"],
                                      history=history_result, business_gates=lock["business_gates"], mechanism_gates=lock["mechanism_gates"],
                                      statistics=lock["statistical_tests"],
                                      condition=read(OUT / "condition.json"), active_sides=list(active_sides()),
                                      limitations=["Both market windows previously exposed", "No live trading", "Two head seeds only",
                                                   "Repeated development: within-attempt Holm tests are exploratory"],
                                      selection_sha256=sha(OUT / "selection.json"),
                                      files={p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != "complete.json"
                                             and p.suffix in (".json", ".csv", ".parquet")}))


def restore_native_short_history():
    """Restore the same fixed e8 scorer only after a short candidate is locked."""
    import allocflow_data as data_module
    selection = read(OUT / "selection.json")
    if not selection["selected"].get("S"):
        return write(OUT / "native_history.json", dict(status="not_required", reason="no locked short candidate"))
    path = OUT / "native_short_test_e8.parquet"
    receipt_path = path.with_suffix(".json")
    if path.exists() and receipt_path.exists():
        gate = data_module.native_identity_gate(ROOT, out=OUT)
        assert gate["history_ready"]
        return write(OUT / "native_history.json", dict(status="complete", reused=True, scores_sha256=sha(path)))
    sys.path.insert(0, str(LIB / "src"))
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import make_batch
    spec = data_module.native_model_spec(ROOT, "S")
    run = Path(spec["run"])
    base_cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
    preprocessing = read(run / "preprocessing.json")
    checkpoint_sha = sha(run / "epoch_8.pt")
    cfg_sha, prep_sha = sha(run / "config.yaml"), sha(run / "preprocessing.json")
    model = None

    def setup(phase):
        nonlocal model
        snapshot = ROOT / "outputs/dataset_v2/standard_v1/snapshots" / phase
        cfg = dict(base_cfg, cache_path=str(snapshot / "weekly.parquet"), market_path=str(snapshot / "market_features.csv"),
                   universe_path=str(snapshot / "universe.csv"), scores_only=True, frozen_preprocessing=preprocessing)
        values = arrays(cfg)
        if model is None:
            model = build_model(cfg, values[8], values[9]).eval().requires_grad_(False)
            model.load_state_dict(torch.load(run / "epoch_8.pt", map_location="cpu", weights_only=True), strict=True)
        return cfg, values, snapshot

    # A deterministic, predeclared validation subset proves scorer identity.
    cfg, values, _ = setup("validation")
    calendar = pd.DatetimeIndex(pd.read_csv(ROOT / "outputs/rank_risk_v1/a005/validation_calendar.csv", parse_dates=["date"]).date)
    chosen = calendar[np.linspace(0, len(calendar) - 1, 8, dtype=int)]
    dates, symbols = pd.DatetimeIndex(values[6]), pd.Index(values[7])
    indices = dates.get_indexer(chosen)
    assert (indices >= 0).all()
    reference = pd.read_parquet(ROOT / "outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/validation.parquet",
                                filters=[("epoch", "=", 8)])
    reference["date"] = pd.to_datetime(reference.date)
    expected = reference.pivot(index="date", columns="symbol", values="mu_log").reindex(index=chosen, columns=symbols).to_numpy()
    expected_mask = reference.pivot(index="date", columns="symbol", values="available").reindex(index=chosen, columns=symbols).to_numpy(bool)
    actual = []
    with torch.inference_mode():
        for start in range(0, len(indices), 4):
            output = model(*make_batch(values, indices[start:start + 4], cfg, torch.device("cpu")))
            actual.append(output["mu_log"].cpu().numpy())
    actual = np.concatenate(actual)
    assert np.array_equal(values[4][indices], expected_mask), "native validation availability differs"
    error = float(np.max(np.abs(actual[expected_mask] - expected[expected_mask])))
    assert np.isfinite(error) and error <= 1e-6, ("native validation bridge", error)
    bridge = dict(passed=True, max_abs_error=error, weeks=8, tolerance=1e-6,
                  reference_sha256=sha(ROOT / "outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/validation.parquet"))
    write(OUT / "native_short_validation_bridge.json", bridge)
    del values
    cfg, values, snapshot = setup("history")
    requested = pd.DatetimeIndex(pd.read_csv(ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv", parse_dates=["date"]).date)
    dates, symbols = pd.DatetimeIndex(values[6]), np.asarray(values[7], dtype="U20")
    indices = dates.get_indexer(requested)
    assert (indices >= 0).all()
    directory = OUT / "chunks_native_short_test"
    directory.mkdir(exist_ok=True)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(indices), 4):
            loc = indices[start:start + 4]
            chunk = directory / f"{start:04d}.npz"
            receipt = chunk.with_suffix(".json")
            if not chunk.exists() or not receipt.exists():
                output = model(*make_batch(values, loc, cfg, torch.device("cpu")))
                save_npz(chunk, dates=dates[loc].to_numpy(), mu_log=output["mu_log"].cpu().numpy(), available=values[4][loc])
                write(receipt, dict(sha256=sha(chunk), checkpoint_sha256=checkpoint_sha))
            else:
                previous = read(receipt)
                assert previous["sha256"] == sha(chunk) and previous["checkpoint_sha256"] == checkpoint_sha
            chunks.append(chunk)
            if start % 20 == 0:
                print("native short fixed-e8 history", start, len(indices), flush=True)
    frames = []
    for chunk in chunks:
        with np.load(chunk) as pack:
            frames.append(pd.DataFrame(dict(date=np.repeat(pack["dates"], len(symbols)), symbol=np.tile(symbols, len(pack["dates"])),
                                            mu_log=pack["mu_log"].ravel(), available=pack["available"].ravel(), epoch=8)))
    temp = path.with_suffix(".partial.parquet")
    pd.concat(frames, ignore_index=True).to_parquet(temp, index=False)
    os.replace(temp, path)
    write(receipt_path, dict(kind="allocflow_native_short_e8_v1", scores_sha256=sha(path), stage="history",
                            family="P6_MUON_SQRELU", seed=42, epochs=[8], run=str(run), config_sha256=cfg_sha,
                            preprocessing_sha256=prep_sha, checkpoint_sha256=checkpoint_sha,
                            snapshot_sha256=sha(snapshot / "manifest.json"), validation_bridge=bridge))
    assert data_module.native_identity_gate(ROOT, out=OUT)["history_ready"]
    write(OUT / "native_history.json", dict(status="complete", scores_sha256=sha(path), validation_bridge=bridge))


def publish():
    import durable_research_worker as worker
    import allocflow_data as data_module
    central = ROOT / "outputs/research_worker_v1"
    assert not (OUT / "jobs.json").exists(), "publish a new attempt rather than mutate a frozen job"
    bundle = Path(__file__).resolve().parents[1]
    required_parent = [PARENT / name for name in ("complete.json", "manifest.json", "jobs.json", *PARENT_SHARED)]
    assert all(path.is_file() for path in required_parent), "freeze a005 only after the parent report and exact shared assets exist"
    files = [bundle / "scripts" / n for n in ("run_allocflow_transfer.py", "allocflow_policy.py", "allocflow_ledger.py", "allocflow_data.py")]
    files += [bundle / "tests" / n for n in ("test_allocflow_policy.py", "test_allocflow_ledger.py", "test_allocflow_native_scores.py", "test_allocflow_box_revision.py")]
    files += [bundle / PROTOCOL, bundle / REVISION,
              bundle / "docs/research_20261210_allocflow_transfer_a002_protocol.md",
              bundle / "docs/research_20261210_allocflow_transfer_a003_protocol.md",
              bundle / "docs/research_20261211_allocflow_transfer_recovery_a004.md",
              bundle / "docs/evidence/20261210_allocflow_transfer_execution/a005_action_space_geometry.json",
              bundle / "docs/evidence/20261210_allocflow_transfer_execution/short_roster_correction.json"]
    source = OUT / "source"
    for path in files:
        dest = source / path.relative_to(bundle)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    inputs = [ROOT / "outputs/rank_risk_v1/a005/source/rank_risk_parent.py", PARENT / "manifest.json", PARENT / "jobs.json", PARENT / "complete.json"]
    inputs += [PARENT / name for name in PARENT_SHARED]
    inputs += data_module.native_score_inputs(ROOT)
    inputs += [PARENT / ("embeddings_" + part + suffix) for part in ("2010", "2014", "validation") for suffix in (".npz", ".json")]
    inputs += [PARENT / (phase + "_panel" + suffix) for phase in ("train", "validation") for suffix in (".npz", ".json")]
    for part in ("2010", "2014", "validation", "history"):
        record, snap, anchor = model_spec(part)
        inputs += [Path(record["run"]) / n for n in ("config.yaml", "preprocessing.json", "epoch_8.pt")]
        inputs += [anchor, snap / "manifest.json", *[snap / n for n in read(snap / "manifest.json")["files"]]]
    inputs += list(LIB.rglob("*.py"))
    inputs += [ROOT / p for p in ("outputs/tail_rerank_v1/oof_source.parquet",
               "outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet",
               "data/akshare_580_daily/daily_hfq/daily.parquet", "data/akshare_580_daily/daily_raw/daily.parquet",
               "outputs/rank_risk_v1/a005/validation_calendar.csv", "outputs/bce_final_audit_v1/complete_calendar_signals.csv")]
    inputs += [ROOT / "outputs/rank_risk_v1/a005" / p for p in ("complete.json", "test_weeks.parquet")]
    for directory in ("pure_hybrid_rosters_v1/a001", "pure_backbone_execution_v1/a002", "pure_short_underwater_v1/a001", "announcement_drift_v1/a001", "hybrid_benchmark_v1/a001"):
        folder = ROOT / "outputs" / directory
        complete = read(folder / "complete.json") if (folder / "complete.json").exists() else None
        inputs += list(folder.glob("*.parquet")) + list(folder.glob("*.json"))
    for phase in ("validation", "test"):
        inputs += [ROOT / f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear/L20.parquet"]
    inputs += [ASSETS / "vectors" / (n + ".json") for n in ("train", "validation", "test")]
    hashes = {str(p.resolve()): sha(p) for p in sorted(set(inputs + list(source.rglob("*")))) if p.is_file()}
    write(OUT / "manifest.json", dict(files=hashes, python=sys.version,
                                      versions={n: importlib.metadata.version(n) for n in ("numpy", "pandas", "torch", "pyarrow", "PyYAML")},
                                      authorizes="2026-12-10 user: 那你试试; 效果差则找原因修改继续训练",
                                      derived_from="a004; short-only fixed-gross action-space trial after parent short business failure",
                                      code_scope="new experiment only"))
    stages = [("preflight", ["identity.json", "preflight.json", "condition.json"]), ("reuse", ["reuse.json"])]
    stages += [("panels", ["train_panel.json", "validation_panel.json", "validation_baseline_bridge.json"])]
    stages += [(f"train_{s}_{k}_{seed}", [f"{s}_{k}_{seed}.json"]) for s in SIDES for k in KINDS for seed in SEEDS]
    stages += [("training_gate", ["training_gate.json"])]
    stages += [("fixed_validation", ["fixed_validation.json"])]
    stages += [(f"cash_{k}_{seed}", [f"cash_{k}_{seed}.json"]) for k in ("GAUSS", "FLOW") for seed in SEEDS]
    stages += [("cash_validation", ["cash_validation.json"]), ("select", ["selection.json"]),
               ("native_history", ["native_history.json"]), ("history", ["history.json"]), ("report", ["complete.json"])]
    jobs = []
    for stage, products in stages:
        jobs.append(dict(id=f"allocflow_transfer_{ATTEMPT}_" + stage, attempt="allocflow-transfer-" + ATTEMPT, resource="cpu",
                         cwd=str(source.resolve()), hash_manifest=str((OUT / "manifest.json").resolve()), priority=66, resume_safe=True,
                         commands=[[sys.executable, "-B", "-u", str((source / "scripts/run_allocflow_transfer.py").resolve()), stage]],
                         outputs=[str((OUT / x).resolve()) for x in products],
                         needs_states=[jobs[-1]["id"]] if jobs else ["allocflow_transfer_a005_publish", "allocflow_transfer_a004_report"],
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")))
    worker.validate_jobs(worker.original.scan_jobs(central) + jobs)
    write(OUT / "jobs.json", jobs)
    for job in jobs:
        worker.publish_job(central, job)
    print("published", len(jobs), "frozen jobs", flush=True)


def main(action):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if action == "publish":
        return publish()
    if action == "preflight":
        condition_gate()
        if not active_sides():
            write(OUT / "identity.json", dict(status="not_triggered"))
            return write(OUT / "preflight.json", dict(status="not_triggered", passed=True))
        import allocflow_data as data_module
        native = data_module.native_identity_gate(ROOT)
        assert native["validation_passed"]
        identity_gate(); write(OUT / "preflight.json", dict(**selfcheck(), native_scores=native)); return
    if action == "reuse":
        return reuse_embeddings()
    if action.startswith("export_"):
        return export(action.split("_", 1)[1])
    if action == "panels":
        if not active_sides():
            for name in ("train_panel.json", "validation_panel.json", "validation_baseline_bridge.json"):
                write(OUT / name, dict(status="not_triggered"))
            return
        reuse_parent_data()
        return read(OUT / "validation_baseline_bridge.json")
    if action == "training_gate":
        return training_gate()
    if action.startswith("train_"):
        _, side, kind, seed = action.split("_"); return train(side, kind, int(seed))
    if action.startswith("cash_") and action != "cash_validation":
        _, kind, seed = action.split("_"); return train("S", kind, int(seed), True)
    if action == "fixed_validation":
        return validation()
    if action == "cash_validation":
        return validation(True)
    if action == "select":
        return select()
    if action == "history":
        return history()
    if action == "native_history":
        return restore_native_short_history()
    if action == "report":
        return report()
    raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1])
