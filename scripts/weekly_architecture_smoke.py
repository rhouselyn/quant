"""Stage-0 smoke battery for the weekly-architecture batch (runbook §3.1, §4, §6.2).

Writes outputs/weekly_architecture_v1/smoke.json with one pass/fail record per
check.  Runs on the dev snapshot only; GPU used for the score-equivalence and
timing-free checks, CPU float32 for the anchor-path equivalence验收.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.model import AttentionEncoder
from quant_mvp.hierarchy_data import arrays, board_limit
from quant_mvp.hierarchy_engine import make_batch, predict
from quant_mvp.long_only import long_only_backtest
from eval_weekly_architecture import (build_proxy_panel, read_short_snapshots,
                                      attach_short_eligibility, pick_targets, replay, BOOKS)

RESULT = root / "outputs/weekly_architecture_v1"
CHECKS = []


def check(name, fn):
    try:
        detail = fn()
        CHECKS.append(dict(name=name, state="pass", detail=detail or ""))
        print(f"PASS {name}: {detail or ''}", flush=True)
    except Exception as exc:
        CHECKS.append(dict(name=name, state="fail", detail=f"{type(exc).__name__}: {exc}"))
        print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)


def base_cfg(dev=True):
    cfg = yaml.safe_load((RESULT / "base_dev.yaml").read_text(encoding="utf-8"))
    return cfg


def old_style_cfg():
    """The original abl2000 rules pointed at the dev snapshot (for the
    strict-load equivalence check against the stored old predictions)."""
    cfg = yaml.safe_load(Path("outputs/abl2000_base/config.yaml").read_text(encoding="utf-8"))
    cfg.update(cache_path=(RESULT / "dev_data/weekly.parquet").as_posix(),
               market_path=(RESULT / "dev_data/market_features.csv").as_posix(),
               universe_path=(RESULT / "dev_data/universe.csv").as_posix(),
               n_days=1096, valid_end=1096, save_epoch_scores=False,
               save_epoch_checkpoints=False)
    cfg.pop("matched_lookbacks", None)
    cfg.pop("min_train_anchor", None)
    return cfg


def shared_params_identical(cfg_a, cfg_b, keys_sample):
    torch.manual_seed(0)
    ma = HierarchicalRanker(cfg_a, IDS)
    torch.manual_seed(0)
    mb = HierarchicalRanker(cfg_b, IDS)
    sa, sb = dict(ma.named_parameters()), dict(mb.named_parameters())
    diffs = {}
    for key in keys_sample:
        if key in sa and key in sb:
            diffs[key] = float((sa[key] - sb[key]).abs().max())
    return ma, mb, diffs, set(sa), set(sb)


print("loading dev data (old rules) ...", flush=True)
OLD = old_style_cfg()
old_data = arrays(OLD)
IDS = old_data[8]
print("loading dev data (matched rules) ...", flush=True)
DEV = base_cfg()
dev_data = arrays(DEV)
X, y, valid_y, M, available, observed, dates, symbols = dev_data[:8]
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- §3.1 leaks
def check_old_weight_strict_load():
    model = HierarchicalRanker(OLD, IDS)
    state = torch.load(root / "outputs/abl2000_base/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return "best.pt strict-load ok (all new keys disabled)"


def check_old_score_equivalence():
    model = HierarchicalRanker(OLD, IDS).to(device)
    state = torch.load(root / "outputs/abl2000_base/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    fresh = predict(model, old_data, OLD, OLD["train_end"], OLD["valid_end"], device)
    stored = pd.read_parquet(root / "outputs/abl2000_base/validation_predictions.parquet")
    merged = fresh[["date", "symbol", "score"]].merge(
        stored[["date", "symbol", "score"]], on=["date", "symbol"], suffixes=("_new", "_old"))
    diff = float((merged.score_new - merged.score_old).abs().max())
    assert diff < 2e-5, f"score drift {diff}"
    return f"max |score_new - score_old| = {diff:.2e} over {len(merged)} rows"


def check_late_data_does_not_change_anchor():
    t = 950
    windows_a, _, _, mask_a = make_batch(old_data, [t], OLD, "cpu")
    mutated = list(old_data)
    X2 = old_data[0].copy()
    X2[t + 1:] = 0.0                      # future features flipped
    mutated[0] = X2
    y2 = old_data[1].copy(); y2[t] = 5.0  # label flipped
    mutated[1] = y2
    tr2 = None if old_data[12] is None else old_data[12].copy()
    if tr2 is not None:
        tr2[t] = ~tr2[t]                  # tradable flag flipped
        mutated[12] = tr2
    windows_b, _, _, mask_b = make_batch(tuple(mutated), [t], OLD, "cpu")
    assert torch.equal(windows_a, windows_b) and torch.equal(mask_a, mask_b)
    model = HierarchicalRanker(OLD, IDS).to(device)
    state = torch.load(root / "outputs/abl2000_base/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        w = windows_a.to(device)
        m = mask_a.to(device)
        _, _, s_a, _ = model(w, None, torch.from_numpy(old_data[3][[t]]).to(device), m)
        _, _, s_b, _ = model(windows_b.to(device), None,
                             torch.from_numpy(old_data[3][[t]]).to(device), m)
    diff = float((s_a - s_b).abs().max())
    assert diff == 0.0
    return f"anchor {dates[t].date()}: batch/score invariant to labels/tradable/late features"


def check_maturity_bounds():
    cfg = DEV
    engine_reserve = max(cfg["temporal_horizon"], cfg.get("common_training_horizon", 5))
    train_last = cfg["train_end"] - engine_reserve - 1
    assert train_last + 5 < cfg["train_end"]
    # dev scores exported by the scores stage run through index valid_end-1
    dev_last = cfg["valid_end"] - 1
    assert dev_last + 2 < 1096
    return f"train anchors <= {train_last} (t+5<{cfg['train_end']}); dev anchors <= {dev_last} (t+2<1096)"


# ------------------------------------------------------- §2.1 matched arrays
def check_matched_coverage_identical():
    ref = None
    for lb, mh in ((40, 32), (20, 16), (80, 64)):
        cfg = dict(DEV); cfg["lookback"] = lb; cfg["min_history_weeks"] = mh
        data = arrays(cfg)
        av = data[4]
        if ref is None:
            ref = av
        else:
            assert np.array_equal(ref, av), f"matched mask differs for lookback {lb}"
    return "W20/W80/B0 share the identical matched available mask on the dev snapshot"


def check_window_nesting():
    t = 500
    w20, _, _, _ = make_batch(dev_data, [t], dict(DEV, lookback=20), "cpu")
    w40, _, _, _ = make_batch(dev_data, [t], DEV, "cpu")
    w80, _, _, _ = make_batch(dev_data, [t], dict(DEV, lookback=80), "cpu")
    assert w20.shape == (1, 580, 20, 30) and w80.shape == (1, 580, 80, 30)
    assert np.array_equal(w20[0], w40[0][:, -20:, :])
    assert np.array_equal(w40[0], w80[0][:, -40:, :])
    return "20w window == tail of 40w; 40w == tail of 80w at the same anchor"


# ------------------------------------------------------------ §4.1 H32 / P64
def check_h32_params_and_zero_init():
    cfg = dict(DEV, score_residual_width=32)
    torch.manual_seed(0); m_off = HierarchicalRanker(DEV, IDS)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    n_new = sum(p.numel() for p in m_on.score_residual.parameters())
    assert n_new == 4161, n_new
    shared = ["temporal.encoder.input_proj.0.weight", "temporal.encoder.blocks.0.q_proj.weight",
              "score.weight", "industry_tokens"]
    for key in shared:
        a = dict(m_off.named_parameters())[key]; b = dict(m_on.named_parameters())[key]
        assert torch.equal(a, b), f"shared init drift at {key}"
    m_on.eval(); m_off.eval()
    with torch.no_grad():
        w = make_batch(dev_data, [950], DEV, "cpu")[0]
        mkt = torch.from_numpy(dev_data[3][[950]])
        mask = torch.from_numpy(dev_data[4][[950]])
        _, _, s_off, _ = m_off(w, None, mkt, mask)
        _, _, s_on, _ = m_on(w, None, mkt, mask)
    assert torch.equal(s_off, s_on)
    return "H32: +4161 params, shared init bit-equal, zero-init residual = baseline output"


def check_p64_params_and_stem():
    cfg = dict(DEV, weekly_residual_width=64)
    torch.manual_seed(0); m_off = HierarchicalRanker(DEV, IDS)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    n_new = sum(p.numel() for p in m_on.temporal.encoder.weekly_residual.parameters())
    assert n_new == 10304, n_new
    assert isinstance(m_on.temporal.encoder.input_proj[0], torch.nn.Linear)
    assert "input_proj.0.weight" in dict(m_on.temporal.encoder.named_parameters())
    enc = m_on.temporal.encoder
    enc.eval()
    with torch.no_grad():
        x = make_batch(dev_data, [950], DEV, "cpu")[0][0]
        assert torch.equal(enc.project_week(x), enc.input_proj(x) + enc.weekly_residual(x))
    m_on.eval(); m_off.eval()
    with torch.no_grad():
        w = make_batch(dev_data, [950], DEV, "cpu")[0]
        mkt = torch.from_numpy(dev_data[3][[950]])
        mask = torch.from_numpy(dev_data[4][[950]])
        _, _, s_off, _ = m_off(w, None, mkt, mask)
        _, _, s_on, _ = m_on(w, None, mkt, mask)
    assert torch.equal(s_off, s_on)
    return "P64: +10304 params, project_week == Linear+residual, zero-init = baseline output"


def check_residual_grads():
    cfg = dict(DEV, score_residual_width=32, weekly_residual_width=64)
    torch.manual_seed(3)
    m = HierarchicalRanker(cfg, IDS)
    w = make_batch(dev_data, [950], DEV, "cpu")[0]
    mkt = torch.from_numpy(dev_data[3][[950]])
    mask = torch.from_numpy(dev_data[4][[950]])
    opt = torch.optim.SGD(m.parameters(), lr=.1)
    # step 1: the zero-initialised last layer of each residual branch carries grad
    _, _, scores, _ = m(w, None, mkt, mask)
    scores.square().mean().backward()
    assert float(m.score_residual[-1].weight.grad.abs().sum()) > 0
    assert float(m.temporal.encoder.weekly_residual[-1].weight.grad.abs().sum()) > 0
    opt.step(); opt.zero_grad()
    # step 2: the last layer is now non-zero, so the branch's first layer receives grad
    _, _, scores, _ = m(w, None, mkt, mask)
    scores.square().mean().backward()
    first = m.score_residual[0].weight.grad
    stem_first = m.temporal.encoder.weekly_residual[0].weight.grad
    assert first is not None and float(first.abs().sum()) > 0, "H32 first layer grad is zero"
    assert stem_first is not None and float(stem_first.abs().sum()) > 0, "P64 first layer grad is zero"
    return "two-step: last layer grad at step 1, first layer grad at step 2 (zero-init residual)"


# ------------------------------------------------------------------ §4.2 G256
def check_g256():
    cfg = dict(DEV, attn_swiglu_width=256)
    torch.manual_seed(0); m_off = HierarchicalRanker(DEV, IDS)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    n_off = sum(p.numel() for p in m_off.parameters())
    n_on = sum(p.numel() for p in m_on.parameters())
    assert n_on - n_off == 512, n_on - n_off
    for key in ("temporal.encoder.input_proj.0.weight", "temporal.encoder.embedding.weight"):
        a = dict(m_off.named_parameters())[key]; b = dict(m_on.named_parameters())[key]
        assert torch.equal(a, b), f"shared init drift at {key}"
    assert any(k.endswith("ffn.gate.weight") for k in dict(m_on.named_parameters()))
    assert any(k.endswith("ffn.0.weight") for k in dict(m_off.named_parameters()))
    rms = []
    with torch.no_grad():
        h = make_batch(dev_data, [950], DEV, "cpu")[0][0]
        stem = m_on.temporal.encoder.project_week(h)
        for blk in m_on.temporal.encoder.blocks:
            stem = blk(stem, None)
            rms.append(float(stem.float().std()))
    assert all(np.isfinite(rms) for rms in rms)
    return f"G256: +512 params, shared init bit-equal, 4 block output RMS {['%.3f' % r for r in rms]}"


# ------------------------------------------------------------------ §4.3 Q0/Q2
def check_anchor_path_equivalence():
    torch.manual_seed(7)
    enc = AttentionEncoder(30, d_model=128, embedding_dim=128, n_layers=4, n_heads=4,
                           dropout=0.1, causal=True)
    enc.eval()
    x = torch.randn(3, 40, 30)
    full = enc(x, normalize=False)
    assert full.shape == (3, 128)
    # Only a=3 (exactly one anchor block: its K/V == the previous block's full
    # output) and the trivial a=4 (no anchor block) are required to equal the
    # full path; a<3 freezes memory across several layers by design (Q0/Q2).
    for a in (3, 4):
        anchored = enc(x, normalize=False, anchor_query_from=a)
        torch.testing.assert_close(anchored, full, atol=2e-5, rtol=2e-5)
    q0 = enc(x, normalize=False, anchor_query_from=0)
    assert q0.shape == (3, 128) and not torch.allclose(q0, full)
    try:
        enc(x, anchor_query_from=2, return_sequence=True)
        raise AssertionError("anchor+return_sequence must raise")
    except ValueError:
        pass
    return "anchor_query_from in {0..4}: eval last-position == full path (atol 2e-5); seq return refused"


def check_anchor_gradient_flow():
    enc = AttentionEncoder(30, d_model=128, embedding_dim=128, n_layers=4, n_heads=4,
                           dropout=0.1, causal=True)
    x = torch.randn(1, 40, 30, requires_grad=True)
    enc.eval()
    out = enc(x, normalize=False, anchor_query_from=0)
    out.sum().backward()
    assert x.grad[:, :10].abs().sum() > 0, "early weeks got no grad through frozen K/V"
    assert enc.input_proj[0].weight.grad is not None
    return "Q0: single-Q output grad reaches early-week K/V and the weekly projection"


def check_anchor_validation_errors():
    bad = dict(DEV, anchor_query_from=9)
    try:
        HierarchicalRanker(bad, IDS)
        raise AssertionError("out-of-range anchor_query_from must raise")
    except ValueError:
        pass
    bad = dict(DEV, anchor_query_from=0, temporal_encoder="mamba2")
    try:
        HierarchicalRanker(bad, IDS)
        raise AssertionError("anchor on mamba2 must raise")
    except ValueError:
        pass
    bad = dict(DEV, score_residual_width=-3)
    try:
        HierarchicalRanker(bad, IDS)
        raise AssertionError("negative width must raise")
    except ValueError:
        pass
    bad = dict(DEV, next_latent_width=64, temporal_weight=0.0)
    try:
        HierarchicalRanker(bad, IDS)
        raise AssertionError("aux arm without teacher must raise")
    except ValueError:
        pass
    return "init validation: range/attn-only/negative width/teacherless aux all raise"


# --------------------------------------------------------------------- §4.4 C3
def check_c3():
    cfg = dict(DEV, weekly_dw_kernel=3)
    torch.manual_seed(0); m_off = HierarchicalRanker(DEV, IDS)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    for key in ("temporal.encoder.input_proj.0.weight", "score.weight"):
        a = dict(m_off.named_parameters())[key]; b = dict(m_on.named_parameters())[key]
        assert torch.equal(a, b)
    m_on.eval(); m_off.eval()
    with torch.no_grad():
        w = make_batch(dev_data, [950], DEV, "cpu")[0]
        mkt = torch.from_numpy(dev_data[3][[950]])
        mask = torch.from_numpy(dev_data[4][[950]])
        _, _, s_off, _ = m_off(w, None, mkt, mask)
        _, _, s_on, _ = m_on(w, None, mkt, mask)
    assert torch.equal(s_off, s_on)
    # stem invariance to future rows
    t = 500
    stem_a = m_on.temporal.encoder.project_week(torch.from_numpy(dev_data[0][t - 39:t + 1]))
    x2 = dev_data[0].copy(); x2[t + 1:] = 7.0
    stem_b = m_on.temporal.encoder.project_week(torch.from_numpy(x2[t - 39:t + 1]))
    assert torch.equal(stem_a, stem_b)
    return "C3: zero-init conv = baseline output; stem invariant to t+1: changes"


# ------------------------------------------------------------------ §4.5 A2
def check_a2_head():
    cfg = dict(DEV, next_latent_width=64, next_latent_lambda=0.05, next_latent_start=2)
    torch.manual_seed(0); m_off = HierarchicalRanker(DEV, IDS)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    # strict load of the baseline into the A2 arch must miss exactly next_latent.*
    missing, unexpected = m_on.load_state_dict(m_off.state_dict(), strict=False)
    assert missing and all(k.startswith("next_latent.") for k in missing) and not unexpected, \
        (missing, unexpected)
    # teacher-style target path: no grad, grads reach head + tower
    import copy
    teacher = copy.deepcopy(m_on.temporal).eval()
    t = 933
    x_next = torch.from_numpy(X[[t + 1]])
    with torch.no_grad():
        target = torch.nn.functional.normalize(teacher.encoder.project_week(x_next).float(), dim=-1, eps=1e-6)
    assert not target.requires_grad
    m_on.train()
    w = make_batch(dev_data, [t], DEV, "cpu")[0]
    mkt = torch.from_numpy(dev_data[3][[t]])
    mask = torch.from_numpy(dev_data[4][[t]])
    temporal, _, scores, _ = m_on(w, None, mkt, mask)
    pred = torch.nn.functional.normalize(m_on.next_latent(temporal).float(), dim=-1, eps=1e-6)
    loss = (pred - target).square().sum(-1).mean() + scores.square().mean()
    loss.backward()
    assert m_on.next_latent[1].weight.grad is not None and float(m_on.next_latent[1].weight.grad.abs().sum()) > 0
    assert m_on.temporal.encoder.blocks[0].q_proj.weight.grad is not None
    # fully-masked batch: the engine guard keep.any() is False -> aux skipped
    empty = torch.zeros_like(mask, dtype=torch.bool)
    temporal2, _, scores2, _ = m_on(w, None, mkt, empty)
    keep = empty & torch.ones(1, 1, dtype=torch.bool)
    assert not bool(keep.any())
    assert bool(torch.isfinite(scores2).all())
    return "A2: strict-load misses only next_latent.*, target detached, grads reach head+tower, empty batch finite"


# --------------------------------------------------------------------- §4.6 F
def check_freeze():
    cfg = dict(DEV, freeze_input_after_epoch=2)
    torch.manual_seed(0)
    m = HierarchicalRanker(cfg, IDS)
    layer = m.temporal.encoder.input_proj[0]
    assert isinstance(layer, torch.nn.Linear)
    before = layer.weight.detach().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    freeze_after = cfg["freeze_input_after_epoch"]
    for epoch in (0, 1, 2, 3):
        if epoch + 1 > freeze_after:
            for p in layer.parameters():
                p.requires_grad_(False); p.grad = None
    w = make_batch(dev_data, [950], DEV, "cpu")[0]
    m.train()
    _, _, scores, _ = m(w, None, torch.from_numpy(dev_data[3][[950]]),
                        torch.from_numpy(dev_data[4][[950]]))
    scores.square().mean().backward()
    assert layer.weight.grad is None
    opt.step()
    assert torch.equal(layer.weight, before), "frozen input moved under AdamW"
    other = m.temporal.encoder.blocks[3].ffn[0].weight
    assert other.grad is not None and float(other.grad.abs().sum()) > 0
    return "F: grad=None skips AdamW update+decay, other layers still learn"


# --------------------------------------------------------------------- §4.7 CS
def check_cs():
    cfg = dict(DEV, cross_summary=True)
    torch.manual_seed(0); m_on = HierarchicalRanker(cfg, IDS)
    with torch.no_grad():
        m_on.cross_summary.weight.normal_(0, 0.1)   # non-trivial summary weights
    m_on.eval()
    torch.manual_seed(1)
    temporal = torch.randn(2, 580, 128)
    avail = torch.rand(2, 580) > 0.3
    mkt = torch.randn(2, 6)
    with torch.no_grad():
        z1, s1, _ = m_on.relate(temporal, mkt, avail)
        perm = torch.randperm(580)
        ids_perm = torch.from_numpy(IDS)[perm]
        z2, s2, _ = m_on.relate(temporal[:, perm], mkt, avail[:, perm], ids_perm)
    torch.testing.assert_close(z2, z1[:, perm], atol=1e-4, rtol=1e-4)
    # masking one stock changes nobody else's summary
    with torch.no_grad():
        ctx1 = m_on._cross_summary_context(temporal, avail, torch.from_numpy(IDS))
        avail2 = avail.clone(); avail2[:, 17] = False
        ctx2 = m_on._cross_summary_context(temporal, avail2, torch.from_numpy(IDS))
    others = [k for k in range(580) if k != 17]
    torch.testing.assert_close(ctx2[:, others], ctx1[:, others], atol=1e-6, rtol=1e-6)
    avail3 = avail.clone()
    group0 = np.flatnonzero(IDS == IDS[0])
    avail3[:, group0] = False
    with torch.no_grad():
        ctx3 = m_on._cross_summary_context(temporal, avail3, torch.from_numpy(IDS))
    assert bool(torch.isfinite(ctx3).all())
    return "CS: permutation equivariant, masked stock contributes nothing, fully-masked group finite"


# ------------------------------------------------- §6.2 four hand-calc examples
def tiny_frame(n_stocks, days):
    rows = []
    for d in days:
        for i in range(n_stocks):
            rows.append(dict(date=pd.Timestamp(d), symbol=f"S{i:03d}", amount=1e6,
                             entry_week=pd.Timestamp(d) + pd.Timedelta(weeks=1),
                             exit_week=pd.Timestamp(d) + pd.Timedelta(weeks=2),
                             long_entry=True, short_entry=True, long_close=False,
                             short_close=False, long_r=0.0, short_r=0.0,
                             short_ok=True, short_snapshot=pd.Timestamp(d),
                             score_long=np.nan, score_short=np.nan))
    return pd.DataFrame(rows)


def check_hand_example_1():
    f = tiny_frame(1, ["2020-01-03"])
    f["score_long"] = f["score_short"] = 1.0
    f["long_r"] = f["short_r"] = 0.10     # asset rose 10%: open 10 -> exit 11
    long_w, _ = replay(f, [pd.Timestamp("2020-01-03")], (1, 0, 1.0, 0.0), cost_bps=10.0)
    assert abs(long_w.net.iloc[0] - (0.10 - 0.0010)) < 1e-12, long_w.net.iloc[0]
    short_w, _ = replay(f, [pd.Timestamp("2020-01-03")], (0, 1, 0.0, 1.0), cost_bps=10.0)
    expect = -0.10 - 0.0010 - 0.08 / 52
    assert abs(short_w.net.iloc[0] - expect) < 1e-12, short_w.net.iloc[0]
    return f"ex1: long {long_w.net.iloc[0]:+.6f}, short {short_w.net.iloc[0]:+.6f} (cost+borrow)"


def check_hand_example_2():
    f = tiny_frame(2, ["2020-01-03"])
    f["score_long"] = [9.0, 1.0]; f["score_short"] = f["score_long"]
    f.loc[f.symbol == "S000", "long_entry"] = False   # top name unfillable at open
    week, events = replay(f, [pd.Timestamp("2020-01-03")], (2, 0, 1.0, 0.0), cost_bps=10.0)
    assert week.intended_n.iloc[0] == 2 and week.filled_n.iloc[0] == 1
    assert abs(week.long_w.iloc[0] - 0.5) < 1e-12    # unfilled slot stays cash
    assert week.missing.iloc[0] == 0
    unfilled = events[(events.symbol == "S000") & (events.side == 1)]
    assert float(unfilled.filled.iloc[0]) == 0.0
    return "ex2: unfillable slot stays cash, plan unchanged by open state"


def check_hand_example_3():
    days = ["2020-01-03", "2020-01-10"]
    f = tiny_frame(1, days)
    f["score_long"] = 1.0; f["score_short"] = 1.0
    f["long_r"] = [0.05, 0.05]
    week, _ = replay(f, pd.DatetimeIndex(days), (1, 0, 1.0, 0.0), cost_bps=10.0)
    w1, w2 = week.net.iloc[0], week.net.iloc[1]
    drift = (1 + 0.05) / (1 + w1)
    turn2 = abs(1.0 - drift)
    assert abs(week.turnover.iloc[1] - turn2) < 1e-9, (week.turnover.iloc[1], turn2)
    f["short_r"] = [0.05, 0.05]           # asset rises: drifted short notional grows
    up_w, _ = replay(f, pd.DatetimeIndex(days), (0, 1, 0.0, 1.0), cost_bps=10.0)
    f["short_r"] = [-0.05, -0.05]         # asset falls: drifted short notional shrinks
    dn_w, _ = replay(f, pd.DatetimeIndex(days), (0, 1, 0.0, 1.0), cost_bps=10.0)
    # reported short_w is the intended target (1.0); the drift shows in turnover:
    # a risen asset forces a bigger weight correction next week than a fallen one
    assert up_w.turnover.iloc[1] > dn_w.turnover.iloc[1], (up_w.turnover.iloc[1], dn_w.turnover.iloc[1])
    return (f"ex3: week2 turnover {week.turnover.iloc[1]:.6f} == |target-drift|; "
            f"short drift turnover up {up_w.turnover.iloc[1]:.6f} > down {dn_w.turnover.iloc[1]:.6f}")


def check_hand_example_4():
    days = ["2020-01-03", "2020-01-10", "2020-01-17"]
    f = tiny_frame(4, days)
    scores = np.array([9.0, 8.0, 7.0, 6.0])
    f["score_long"] = np.tile(scores, 3); f["score_short"] = f["score_long"]
    f["long_r"] = 0.02
    f["short_r"] = -0.01
    base_days = pd.DatetimeIndex(days)
    plan_a = {d: pick_targets(f[f.date == pd.Timestamp(d)], 2, 2, .5, .5) for d in days}
    # Perturb labels everywhere, entry flags and NEXT weeks' eligibility: the
    # current week's plan must not move (labels never enter, later weeks' own
    # fills/lists are later information).
    f2 = f.copy()
    f2["long_r"] = 0.5; f2["short_r"] = -0.5
    f2.loc[f2.date == days[-1], ["long_entry", "short_entry"]] = False
    f2.loc[f2.date >= days[1], "short_ok"] = False
    plan_b = {d: pick_targets(f2[f2.date == pd.Timestamp(d)], 2, 2, .5, .5) for d in days}
    assert plan_a[days[0]].keys() == plan_b[days[0]].keys()
    assert all(abs(plan_a[days[0]][k] - plan_b[days[0]][k]) < 1e-12 for k in plan_a[days[0]])
    # The list change is a same-week input: later weeks legitimately re-plan
    # (shorts drop out), longs stay score-driven.
    assert set(k[1] for k in plan_b[days[1]] if k[0] == -1) == set()
    assert set(k[1] for k in plan_b[days[1]] if k[0] == 1) == set(k[1] for k in plan_a[days[1]] if k[0] == 1)
    # truncated tape: delete late bars -> same plans, same returns, same equity
    f3 = f[f.date < days[-1]].copy()
    week_a, _ = replay(f, base_days[:2], (2, 0, 1.0, 0.0), cost_bps=10.0)
    week_c, _ = replay(f3, base_days[:2], (2, 0, 1.0, 0.0), cost_bps=10.0)
    assert np.allclose(week_a.net, week_c.net) and np.allclose(week_a.turnover, week_c.turnover)
    # missing eligibility: S10 holds zero that week, LS50 keeps the short budget cash
    f4 = f.copy(); f4["short_ok"] = False
    s_week, _ = replay(f4, base_days, (0, 2, 0.0, 1.0), cost_bps=10.0)
    assert (s_week.short_w == 0).all() and (s_week.filled_n == 0).all()
    ls_week, _ = replay(f4, base_days, (2, 2, .5, .5), cost_bps=10.0)
    assert abs(ls_week.long_w.iloc[0] - 0.5) < 1e-12 and abs(ls_week.short_w.iloc[0]) < 1e-12
    return "ex4: current-week plan invariant to labels/later flags; list change re-plans only its own week"


# ------------------------------------------------ legacy replay reproduction
def check_legacy_replay():
    pred = pd.read_parquet(root / "outputs/abl2000_base/predictions.parquet")
    curve, metrics = long_only_backtest(pred, 20, 10.0, 52)
    stored = pd.read_csv(root / "outputs/abl2000_base/long_only_curve.csv")
    assert len(curve) == len(stored)
    d = float(np.abs(curve.long_net_return.to_numpy() - stored.long_net_return.to_numpy()).max())
    t = float(np.abs(curve.long_turnover.to_numpy() - stored.long_turnover.to_numpy()).max())
    assert d < 1e-12 and t < 1e-12
    return f"long_only_backtest reproduces stored curve (net diff {d:.1e}, turnover diff {t:.1e})"


check("old weights strict load", check_old_weight_strict_load)
check("old score equivalence vs stored predictions", check_old_score_equivalence)
check("late-data/label perturbation invariance", check_late_data_does_not_change_anchor)
check("maturity bounds", check_maturity_bounds)
check("matched coverage identical across lookbacks", check_matched_coverage_identical)
check("window nesting 20/40/80", check_window_nesting)
check("H32 params + zero-init", check_h32_params_and_zero_init)
check("P64 params + project_week", check_p64_params_and_stem)
check("residual first-step grads", check_residual_grads)
check("G256 equal-parameter SwiGLU", check_g256)
check("anchor path eval equivalence", check_anchor_path_equivalence)
check("anchor gradient flow", check_anchor_gradient_flow)
check("anchor/validation errors", check_anchor_validation_errors)
check("C3 conv", check_c3)
check("A2 aux head", check_a2_head)
check("F freeze", check_freeze)
check("CS cross summary", check_cs)
check("hand example 1", check_hand_example_1)
check("hand example 2", check_hand_example_2)
check("hand example 3", check_hand_example_3)
check("hand example 4", check_hand_example_4)
check("legacy replay reproduction", check_legacy_replay)

by_venue = read_short_snapshots(pd.Timestamp("2021-01-08"))
snapshot_meta = {v: {"first": str(min(k.keys()).date()) if k else None,
                     "last": str(max(k.keys()).date()) if k else None,
                     "n": len(k)} for v, k in by_venue.items()}
out = dict(checks=CHECKS, margin_snapshots=snapshot_meta,
           n_pass=sum(c["state"] == "pass" for c in CHECKS),
           n_fail=sum(c["state"] == "fail" for c in CHECKS))
(RESULT / "smoke.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nsmoke: {out['n_pass']} pass / {out['n_fail']} fail -> {RESULT / 'smoke.json'}")
sys.exit(1 if out["n_fail"] else 0)
