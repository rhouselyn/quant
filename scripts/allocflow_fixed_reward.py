"""Train-only daily adaptation of AllocFlow Eq.4, using the frozen a004 policy.

The paper uses 24 hourly bars and sqrt(8760). This archive supplies daily bars:
we explicitly use 24 exchange sessions and sqrt(252), with population std and
epsilon=1e-8. Fixed weights dot simple bar returns; no fees or holdings drift.
"""
from contextlib import contextmanager
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import torch


CUTOFF = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
QUOTE_PATH = "data/akshare_580_daily/daily_hfq/daily.parquet"
CALENDAR_PATH = "data/ashare_v2/calendar/sina_trade_dates.parquet"
HORIZON = 24


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


@contextmanager
def _aliases(modules):
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _Runtime:
    def __init__(self, runner, modules):
        self._runner, self._modules = runner, modules
        self.policy, self.ledger, self.data = [modules["allocflow_" + n] for n in ("policy", "ledger", "data")]
        self.fixed_paths = {}

    def __getattr__(self, name):
        value = getattr(self._runner, name)
        if isinstance(value, types.FunctionType) and value.__module__ == self._runner.__name__:
            @functools.wraps(value)
            def call(*args, **kwargs):
                with _aliases(self._modules):
                    return value(*args, **kwargs)
            return call
        return value


def load_runtime(root):
    """Return a004 runner functions with scoped frozen imports, never a005's box."""
    root = Path(root).resolve()
    out = root / "outputs/allocflow_transfer_small_v1/a004"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    modules = {}
    tag = hashlib.sha256(str(root).encode()).hexdigest()[:12]
    for short in ("policy", "ledger", "data", "runner"):
        filename = "run_allocflow_transfer.py" if short == "runner" else "allocflow_" + short + ".py"
        path = out / "source/scripts" / filename
        if _sha(path) != manifest["files"][str(path)]:
            raise ValueError(f"frozen a004 source SHA mismatch: {path}")
        spec = importlib.util.spec_from_file_location(f"_fixed_reward_{tag}_{short}", path)
        module = importlib.util.module_from_spec(spec)
        previous_root = os.environ.get("QUANT_PROJECT_ROOT")
        try:
            os.environ["QUANT_PROJECT_ROOT"] = str(root)
            with _aliases(modules):
                spec.loader.exec_module(module)
        finally:
            if previous_root is None:
                os.environ.pop("QUANT_PROJECT_ROOT", None)
            else:
                os.environ["QUANT_PROJECT_ROOT"] = previous_root
        modules["allocflow_" + short] = module
    runner = modules.pop("allocflow_runner")
    runner.ROOT, runner.OUT = root, out
    return _Runtime(runner, modules)


def fixed_sharpe(weights, asset_returns, bars_per_year=252, eps=1e-8):
    """Eq.4 reward [...], weights [...,N], simple returns [...,24,N]."""
    weights = torch.as_tensor(weights).double()
    returns = torch.as_tensor(asset_returns, dtype=torch.float64, device=weights.device)
    if weights.ndim < 1 or returns.ndim < 2 or returns.shape[-2:] != (HORIZON, weights.shape[-1]):
        raise ValueError("fixed reward requires 24 bars and an aligned nonempty asset axis")
    if not weights.shape[-1] or not torch.isfinite(weights).all() or not torch.isfinite(returns).all():
        raise ValueError("fixed reward requires finite weights and returns")
    if eps <= 0 or bars_per_year <= 0:
        raise ValueError("positive epsilon and annualization required")
    normalized = .85 * weights / (weights.abs().sum(-1, keepdim=True) + eps)
    pnl = (normalized.unsqueeze(-2) * returns).sum(-1)
    reward = np.sqrt(bars_per_year) * pnl.mean(-1) / (pnl.std(-1, correction=0) + eps)
    if not torch.isfinite(reward).all():
        raise ValueError("nonfinite fixed reward")
    return reward


def return_paths(panel, side, quotes, calendar):
    """Build every registered training start without removing dates or names.

    Unfilled entries remain cash for all 24 bars. Filled holdings without a fresh
    positive-volume close use their last mark (entry open initially); resumption
    realizes the entire intervening move. An invalid filled entry is a data gate.
    """
    if side not in ("L", "S"):
        raise ValueError("side must be L or S")
    symbols = pd.Index(panel["symbols"])
    dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().drop_duplicates().sort_values()
    dates = dates[(dates >= "2010-01-01") & (dates < CUTOFF.tz_localize(None))]
    frame = quotes.copy()
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    frame = frame[frame.date.ge("2010-01-01") & frame.date.lt("2018-01-01") & frame.symbol.isin(symbols)]
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate daily quote keys")
    opened = frame.pivot(index="date", columns="symbol", values="open").reindex(index=dates, columns=symbols).to_numpy(float)
    closed = frame.pivot(index="date", columns="symbol", values="close").reindex(index=dates, columns=symbols).to_numpy(float)
    volume = frame.pivot(index="date", columns="symbol", values="volume").reindex(index=dates, columns=symbols).to_numpy(float)
    observed = np.isfinite(closed) & (closed > 0) & np.isfinite(volume) & (volume > 0)
    starts = np.asarray(panel["window_starts_" + side], dtype=np.int64)
    shape = (len(starts), HORIZON, len(symbols))
    returns, stale = np.zeros(shape), np.zeros(shape, dtype=bool)
    entered = np.zeros((len(starts), len(symbols)), dtype=bool)
    bar_ns = np.full((len(starts), HORIZON), np.iinfo(np.int64).min, dtype=np.int64)
    eligible, records = np.ones(len(starts), dtype=bool), []
    for row, start in enumerate(starts):
        if not 0 <= start < len(panel["dates"]):
            raise ValueError("unregistered training start")
        entry = pd.Timestamp(int(panel["entry_ns"][start]), tz="UTC").tz_convert("Asia/Shanghai")
        decision = pd.Timestamp(int(panel["decision_ns"][start]), tz="UTC").tz_convert("Asia/Shanghai")
        if not pd.Timestamp("2010-01-01", tz="Asia/Shanghai") <= decision < entry < CUTOFF:
            raise ValueError("training decision/entry exceeds causal cutoff")
        ids = np.asarray(panel["roster_" + side][start]); ids = ids[ids >= 0]
        begin = dates.get_indexer([entry.tz_localize(None).normalize()])[0]
        record = dict(start=int(start), roster=len(ids), entry_at=entry.isoformat(), eligible=True)
        if begin < 0 or begin + HORIZON > len(dates):
            eligible[row] = False
            record.update(eligible=False, reason="insufficient_train_calendar")
            records.append(record)
            continue
        ends = dates[begin:begin + HORIZON].tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15)
        if not (ends[0] > entry and ends[-1] < CUTOFF):
            raise ValueError("bar timestamps precede entry or exceed training cutoff")
        bar_ns[row] = ends.tz_convert("UTC").asi8
        entered[row, ids] = np.asarray(panel["fill_" + side][start], bool)[ids]
        invalid = entered[row] & (~np.isfinite(opened[begin]) | (opened[begin] <= 0))
        record.update(unfilled_entries=int(len(ids) - entered[row].sum()), invalid_filled_entry=int(invalid.sum()))
        if invalid.any():
            eligible[row] = False
            record.update(eligible=False, reason="invalid_filled_entry_open")
            records.append(record)
            continue
        selected = np.flatnonzero(entered[row])
        marks = np.where(observed[begin:begin + HORIZON, selected], closed[begin:begin + HORIZON, selected], np.nan)
        chain = pd.DataFrame(np.vstack((opened[begin, selected], marks))).ffill().to_numpy()
        returns[row, :, selected] = (chain[1:] / chain[:-1] - 1).T
        stale[row, :, selected] = (~observed[begin:begin + HORIZON, selected]).T
        record.update(stale_held_bars=int(stale[row].sum()), end_at=ends[-1].isoformat())
        records.append(record)
    if not np.isfinite(returns).all():
        raise ValueError("nonfinite bar-return bridge")
    return dict(starts=starts, returns=returns, eligible=eligible, entered=entered, stale=stale,
                bar_ns=bar_ns, bars_per_year=252, eps=1e-8,
                coverage=dict(registered=len(starts), eligible=int(eligible.sum()), excluded=int((~eligible).sum()),
                              daily_bars=HORIZON, frequency="daily", std_correction=0, records=records))


def build_return_paths(root, panel, side):
    """Read only 2010-17 adjusted daily quotes and the independent calendar."""
    root = Path(root)
    quotes = pd.read_parquet(root / QUOTE_PATH, columns=["date", "symbol", "open", "close", "volume"],
                             filters=[("date", ">=", pd.Timestamp("2010-01-01")), ("date", "<", pd.Timestamp("2018-01-01"))])
    calendar = pd.read_parquet(root / CALENDAR_PATH, columns=["trade_date"])
    result = return_paths(panel, side, quotes, calendar.trade_date)
    result["coverage"]["sources"] = {rel: _sha(root / rel) for rel in (QUOTE_PATH, CALENDAR_PATH)}
    return result


def fixed_draws(runtime, head, panel, start, side, seed, warm, generator):
    """One first-state draw of four books, one common 24-daily-bar reward path."""
    paths = runtime.fixed_paths[side]
    positions = np.flatnonzero(paths["starts"] == start)
    if len(positions) != 1 or not paths["eligible"][positions[0]]:
        raise ValueError("fixed reward path unavailable; report the data-gate reason")
    state = runtime.expand_state(warm, 4)
    ids, stock, context, alive = runtime.features(panel, start, state, side, .12)
    if not alive.all() or not len(ids):
        raise ValueError("fixed reward needs a live, nonempty registered first state")
    sample = runtime.policy.flow_rollout if head.kind == "FLOW" else runtime.policy.gaussian_rollout
    states, old_log = sample(head, stock.detach(), context.detach(), generator)
    weights = runtime.policy.decode(states[:, -1], side)
    returns = paths["returns"][positions[0]][:, ids]
    reward = fixed_sharpe(weights, returns, paths["bars_per_year"], paths["eps"])
    return reward, [(states, old_log, stock.detach(), context.detach())]
