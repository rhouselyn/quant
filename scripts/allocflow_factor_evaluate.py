"""Validation-only reward x OPD evaluation; no selection or history stage."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SIDES, REWARDS, SEEDS, FEES = ("L", "S"), ("sixweek", "sharpe"), (42, 43), (10, 30)
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS, BLOCK = 20261210, 5000, 8
LEDGER_KEYS = ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost")
BOOK_COLUMNS = ("date", "fee", "entry_at", "exit_at", *LEDGER_KEYS, "long_w", "short_w")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _shared_state(path):
    """Allow the worker's atomic state replacement while observing on Windows."""
    if os.name != "nt":
        return _read(path)
    import ctypes
    import msvcrt
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                               wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except Exception:
        api.CloseHandle(handle)
        raise
    with os.fdopen(descriptor, "rb") as stream:
        return json.loads(stream.read().decode("utf-8-sig"))


def _guard_writes(root, paths):
    """Outputs may be retried, but never overwrite an active frozen input."""
    targets = {Path(p).resolve() for p in paths}
    checked = []
    central = Path(root) / "outputs/research_worker_v1/queue/state"
    for state_file in central.glob("*.json"):
        state = _shared_state(state_file).get("state", "")
        if not (state in {"running", "waiting", "recovering", "blocked"} or state.startswith("waiting_")):
            continue
        job_file = state_file.parent.parent / "inbox" / state_file.name
        if not job_file.exists():
            raise RuntimeError(f"Active job has no immutable definition: {state_file}")
        manifest = Path(_read(job_file)["hash_manifest"])
        members = {Path(p).resolve() for p in _read(manifest)["files"]}
        if targets & members:
            raise RuntimeError(f"Write intersects active manifest: {manifest}: {targets & members}")
        checked.append(str(manifest))
    return sorted(set(checked))


def _paired_dates(frame, dates):
    index = pd.DatetimeIndex(frame.date)
    assert index.is_unique and index.is_monotonic_increasing
    assert index.equals(dates), "Every book must use identical ordered validation dates"
    assert np.isfinite(frame[list(LEDGER_KEYS)].to_numpy(float)).all()
    assert (frame.net > -1).all()


def _bootstrap_ids(size):
    assert size >= BLOCK
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    starts = rng.integers(0, size - BLOCK + 1, size=(BOOTSTRAP_DRAWS, math.ceil(size / BLOCK)))
    return (starts[..., None] + np.arange(BLOCK)).reshape(BOOTSTRAP_DRAWS, -1)[:, :size]


def _interval(experiment, dates, delta, ids):
    """Retain original paired CI; replace its one-sided p with centered two-sided p."""
    delta = np.asarray(delta, dtype=float)
    assert delta.shape == (len(dates),) and np.isfinite(delta).all()
    candidate = pd.DataFrame(dict(date=dates, net=delta))
    control = pd.DataFrame(dict(date=dates, net=np.zeros(len(delta))))
    values = experiment.paired_interval(candidate, control)
    values.pop("p_one_sided")
    point = delta.mean()
    centered = delta[ids].mean(axis=1) - point
    values["p_two_sided"] = float((1 + np.count_nonzero(np.abs(centered) >= abs(point))) / (BOOTSTRAP_DRAWS + 1))
    return values


def _holm(rows):
    primary = [i for i, row in enumerate(rows) if row["primary"]]
    assert len(primary) == 6, "Family is two sides x three ensemble effects at 30 bps"
    running = 0.
    for rank, index in enumerate(sorted(primary, key=lambda i: rows[i]["p_two_sided"])):
        running = min(1., max(running, (len(primary) - rank) * rows[index]["p_two_sided"]))
        rows[index].update(p_holm=running, holm_applied=True)


def _contrasts(experiment, weeks, dates):
    ids, rows = _bootstrap_ids(len(dates)), []
    for side in SIDES:
        for fee in FEES:
            for member in ("ens", "42", "43"):
                def net(reward, opd):
                    frame = weeks[(weeks.side == side) & (weeks.fee == fee) & (weeks.member == member)
                                  & (weeks.reward == reward) & (weeks.opd == opd) & (weeks.policy == "FLOW")]
                    _paired_dates(frame, dates)
                    return frame.net.to_numpy(float)

                a, b, c, d = net("sixweek", 0), net("sixweek", 1), net("sharpe", 0), net("sharpe", 1)
                contrasts = {
                    "reward_at_OPD0": c - a, "reward_at_OPD1": d - b,
                    "OPD_at_sixweek": b - a, "OPD_at_sharpe": d - c,
                    "interaction": (d - c) - (b - a),
                    "reward_main": .5 * ((c - a) + (d - b)),
                    "OPD_main": .5 * ((b - a) + (d - c)),
                }
                for policy in ("IL", "Strong"):
                    control = weeks[(weeks.side == side) & (weeks.fee == fee) & (weeks.policy == policy)
                                    & (weeks.member == ("ens" if policy == "Strong" else member))]
                    _paired_dates(control, dates)
                    for reward in REWARDS:
                        for opd in (0, 1):
                            contrasts[f"{reward}_OPD{opd}_minus_{policy}"] = net(reward, opd) - control.net.to_numpy(float)
                for name, delta in contrasts.items():
                    primary = member == "ens" and fee == 30 and name in {"reward_main", "OPD_main", "interaction"}
                    rows.append(dict(side=side, fee=fee, member=member, contrast=name, primary=primary,
                                     p_holm=1., holm_applied=False, **_interval(experiment, dates, delta, ids)))
    _holm(rows)
    return pd.DataFrame(rows)


def _state_equal(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def _head(experiment, state):
    assert all(torch.isfinite(value).all() for value in state.values())
    head = experiment.policy.PolicyHead("FLOW")
    head.load_state_dict(state, strict=True)
    return head.eval()


def evaluate(root, out):
    """Evaluate complete factor checkpoints under project root into attempt out."""
    import allocflow_fixed_reward as fixed

    root, out = Path(root).resolve(), Path(out).resolve()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    experiment = fixed.load_runtime(root)
    parent = root / "outputs/allocflow_transfer_small_v1/a004"
    assert Path(experiment.OUT).resolve() == parent
    assert experiment.ATTEMPT == "a004"
    data = experiment.data

    artifact_names = ("weeks.parquet", "targets.parquet", "events.parquet", "metrics.csv", "contrasts.csv")
    _guard_writes(root, [out / name for name in (*artifact_names, "result.json")])
    inputs = {str(Path(__file__).resolve()): _sha(__file__),
              str(Path(fixed.__file__).resolve()): _sha(fixed.__file__)}
    if (out / "manifest.json").exists():
        inputs[str(out / "manifest.json")] = _sha(out / "manifest.json")
    for name in ("complete.json", "manifest.json", "validation_panel.npz", "validation_panel.json",
                 "fixed_validation_weeks.parquet"):
        path = parent / name
        inputs[str(path)] = _sha(path)
    completed = _read(parent / "complete.json")
    assert completed["stage"] == "complete"
    for name in ("validation_panel.json", "fixed_validation_weeks.parquet"):
        assert _sha(parent / name) == completed["files"][name]
    assert _sha(parent / "validation_panel.npz") == _read(parent / "validation_panel.json")["sha256"]
    for path, expected in _read(parent / "manifest.json")["files"].items():
        assert _sha(path) == expected, ("frozen parent drift", path)
        inputs[str(path)] = expected

    checkpoints, originals, reused = {}, {}, {}
    for side in SIDES:
        for seed in SEEDS:
            original_path = parent / f"{side}_FLOW_{seed}.pt"
            original_receipt = parent / f"{side}_FLOW_{seed}.json"
            for path in (original_path, original_receipt):
                inputs[str(path)] = _sha(path)
            assert _sha(original_receipt) == completed["files"][original_receipt.name]
            assert _read(original_receipt)["checkpoint_sha256"] == _sha(original_path)
            original = torch.load(original_path, map_location="cpu", weights_only=False)
            originals[side, seed] = original
            for reward in REWARDS:
                for opd in (0, 1):
                    stem = f"{side}_{reward}_{'OPD' if opd else 'NOOPD'}_{seed}"
                    path, receipt_path = out / (stem + ".pt"), out / (stem + ".json")
                    receipt = _read(receipt_path)
                    assert receipt["status"] == "complete" and receipt["checkpoint_sha256"] == _sha(path)
                    assert (receipt["side"], receipt["seed"], receipt["reward"], receipt["opd"]) == (side, seed, reward, bool(opd))
                    assert receipt["steps"] == 200
                    for entry in (path, receipt_path):
                        inputs[str(entry)] = _sha(entry)
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    assert _state_equal(checkpoint["il"], original["il"]), "All arms must share the frozen IL control"
                    checkpoints[side, reward, opd, seed] = checkpoint
                    if reward == "sixweek" and opd == 0:
                        reused[side, seed] = _state_equal(checkpoint["net"], original["net"])
                        if receipt.get("reused_verified_parent"):
                            assert reused[side, seed], "A declared original branch reuse must preserve net exactly"

    for side in SIDES:
        arm = "L_TAIL40" if side == "L" else "S_DIRECT90"
        directory = root / "outputs" / data.BASELINES[arm][0]
        path = data._receipt_file(directory, "validation_weeks.parquet")
        inputs[str(path)] = _sha(path)
        inputs[str(directory / "complete.json")] = _sha(directory / "complete.json")
    if (out / "result.json").exists():
        previous = _read(out / "result.json")
        if previous.get("status") == "complete":
            assert previous["inputs"] == inputs, "Completed evaluation inputs changed; create a new attempt"
            for name, digest in previous["files"].items():
                assert _sha(out / name) == digest, ("completed output changed", name)
            return previous

    panel = experiment.load_panel("validation")
    dates = pd.DatetimeIndex(panel["dates"])
    assert len(dates) == 153 and dates.is_unique and dates.is_monotonic_increasing
    old_weeks = pd.read_parquet(parent / "fixed_validation_weeks.parquet")
    all_weeks, all_targets, all_events, metrics, bridges = [], [], [], [], []

    def record(w, t, e, side, fee, member, policy, reward="", opd=0):
        _paired_dates(w, dates)
        arm = f"{side}_{reward}_OPD{opd}_{member}" if policy == "FLOW" else f"{side}_{policy}_{member}"
        metadata = dict(arm=arm, side=side, member=member, policy=policy, reward=reward, opd=int(opd))
        all_weeks.append(w[list(BOOK_COLUMNS)].assign(**metadata))
        if t is not None:
            assert np.isfinite(t.target.to_numpy(float)).all()
            all_targets.append(t.assign(fee=fee, **metadata))
            assert np.isfinite(e[["desired", "filled", "asset_r"]].to_numpy(float)).all()
            all_events.append(e.assign(**metadata))
        metrics.append(dict(fee=fee, **metadata, **experiment.performance(w)))
        print("validation", arm, fee, "weeks", len(w), flush=True)
        return arm

    for side in SIDES:
        members = (("ens", SEEDS), ("42", (42,)), ("43", (43,)))
        for member, seeds in members:
            il_heads = [_head(experiment, originals[side, seed]["il"]) for seed in seeds]
            for fee in FEES:
                record(*experiment.evaluate_book(panel, il_heads, seeds, side, fee), side, fee, member, "IL")
            for reward in REWARDS:
                for opd in (0, 1):
                    heads = [_head(experiment, checkpoints[side, reward, opd, seed]["net"]) for seed in seeds]
                    for fee in FEES:
                        w, t, e = experiment.evaluate_book(panel, heads, seeds, side, fee)
                        arm = record(w, t, e, side, fee, member, "FLOW", reward, opd)
                        if reward == "sixweek" and opd == 0:
                            original = old_weeks[old_weeks.arm.eq(f"{side}_FLOW_RL_{member}") & old_weeks.fee.eq(fee)]
                            _paired_dates(original, dates)
                            values, reference = w[list(LEDGER_KEYS)].to_numpy(float), original[list(LEDGER_KEYS)].to_numpy(float)
                            exact = all(reused[side, seed] for seed in seeds)
                            if exact:
                                np.testing.assert_array_equal(values, reference)
                            else:
                                np.testing.assert_allclose(values, reference, atol=1e-10, rtol=0)
                            bridges.append(dict(arm=arm, fee=fee, reused_original_net=exact,
                                                exact=bool(np.array_equal(values, reference)),
                                                max_abs_error=float(np.abs(values - reference).max())))
        baseline = data.baseline_weeks(root, "validation", "L_TAIL40" if side == "L" else "S_DIRECT90")
        for fee in FEES:
            record(baseline[baseline.fee.eq(fee)], None, None, side, fee, "ens", "Strong")

    weeks, targets, events = (pd.concat(rows, ignore_index=True) for rows in (all_weeks, all_targets, all_events))
    metric_frame = pd.DataFrame(metrics)
    contrasts = _contrasts(experiment, weeks, dates)
    audited = weeks[weeks.policy.ne("Strong")]
    audits = experiment.audit_targets("validation", audited, targets)
    assert len(audits) == 60 and len(weeks) == 64 * len(dates) and len(metric_frame) == 64
    assert len(bridges) == 12 and len(contrasts) == 180
    expected_targets = 30 * sum(int((panel["roster_" + side] >= 0).sum()) for side in SIDES)
    assert len(targets) == len(events) == expected_targets
    assert not weeks.duplicated(["arm", "fee", "date"]).any()
    assert not targets.duplicated(["arm", "fee", "date", "symbol"]).any()
    assert not events.duplicated(["arm", "fee", "date", "symbol"]).any()
    for frame in (weeks, targets, events, metric_frame, contrasts):
        assert np.isfinite(frame.select_dtypes(include="number").to_numpy(float)).all()
    assert all(_sha(path) == expected for path, expected in inputs.items()), "Inputs changed during evaluation"
    _guard_writes(root, [out / name for name in (*artifact_names, "result.json")]
                  + [out / (name + ".tmp") for name in (*artifact_names, "result.json")])
    out.mkdir(parents=True, exist_ok=True)
    frames = dict(zip(artifact_names, (weeks, targets, events, metric_frame, contrasts)))
    for name, frame in frames.items():
        target = out / name
        temporary = out / (name + ".tmp")
        if name.endswith(".parquet"):
            frame.to_parquet(temporary, index=False)
            assert len(pd.read_parquet(temporary)) == len(frame)
        else:
            frame.to_csv(temporary, index=False)
            assert len(pd.read_csv(temporary)) == len(frame)
        os.replace(temporary, target)
    result = dict(schema_version=1, status="complete", phase="validation", history_entered=False, selection_performed=False,
                  strong_baselines=dict(L="L_TAIL40", S="S_DIRECT90"),
                  effect_directions=dict(reward="sharpe minus sixweek", OPD="1 minus 0",
                                         interaction="OPD increment at sharpe minus OPD increment at sixweek"),
                  bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, block_weeks=BLOCK,
                                 test="two-sided centered moving-block bootstrap; plus-one correction"),
                  primary_family="side x ensemble reward_main/OPD_main/interaction at fee30; Holm six tests",
                  supplementary_holm="p_holm=1 is placeholder where holm_applied is false",
                  inputs=inputs, files={name: _sha(out / name) for name in artifact_names},
                  rows={name: len(frame) for name, frame in frames.items()}, books=64, validation_weeks=len(dates),
                  target_audits=audits, original_sixweek_noopd_bridge=bridges,
                  primary_tests=contrasts[contrasts.primary].to_dict("records"))
    experiment.write(out / "result.json", result)
    return result


def selfcheck():
    ids = _bootstrap_ids(17)
    assert ids.shape == (5000, 17) and ids.min() >= 0 and ids.max() < 17
    np.testing.assert_array_equal(ids, _bootstrap_ids(17))
    rows = [dict(primary=True, p_two_sided=p) for p in (.001, .01, .03, .04, .2, .8)]
    _holm(rows)
    np.testing.assert_allclose([row["p_holm"] for row in rows], [.006, .05, .12, .12, .4, .8])
    delta = np.zeros(17)
    assert (1 + np.count_nonzero(np.abs(delta[ids].mean(1)) >= 0)) / 5001 == 1
    a, b, c, d = (np.full(17, n, dtype=float) for n in (1, 3, 4, 9))
    np.testing.assert_array_equal((d - c) - (b - a), np.full(17, 3.))
    np.testing.assert_array_equal(.5 * ((c - a) + (d - b)), np.full(17, 4.5))
    class ToyExperiment:
        @staticmethod
        def paired_interval(candidate, control):
            assert pd.Index(candidate.date).equals(pd.Index(control.date))
            delta = candidate.net.to_numpy() - control.net.to_numpy()
            lo, hi = np.quantile(delta[_bootstrap_ids(len(delta))].mean(1), [.025, .975])
            return dict(mean_delta_bps=float(delta.mean() * 1e4), lower95_bps=float(lo * 1e4),
                        upper95_bps=float(hi * 1e4), weeks=len(delta), p_one_sided=0.)
    dates = pd.date_range("2018-01-05", periods=17, freq="7D")
    for value in (-.001, 0., .001):
        result = _interval(ToyExperiment, dates, np.full(17, value), ids)
        assert result["p_two_sided"] == (1. if value == 0 else 1 / 5001)
        assert "p_one_sided" not in result
    rows = []
    for side in SIDES:
        for fee in FEES:
            for member in ("ens", "42", "43"):
                for reward, opd, value in (("sixweek", 0, 1), ("sixweek", 1, 3), ("sharpe", 0, 4), ("sharpe", 1, 9)):
                    rows.append(pd.DataFrame(dict(date=dates, net=value / 1e4, gross_ret=0., turnover=0.,
                                                  trading_cost=0., borrow_cost=0., side=side, fee=fee,
                                                  member=member, policy="FLOW", reward=reward, opd=opd)))
                rows.append(pd.DataFrame(dict(date=dates, net=0., gross_ret=0., turnover=0., trading_cost=0.,
                                              borrow_cost=0., side=side, fee=fee, member=member,
                                              policy="IL", reward="", opd=0)))
            rows.append(pd.DataFrame(dict(date=dates, net=0., gross_ret=0., turnover=0., trading_cost=0.,
                                          borrow_cost=0., side=side, fee=fee, member="ens",
                                          policy="Strong", reward="", opd=0)))
    contrasts = _contrasts(ToyExperiment, pd.concat(rows, ignore_index=True), dates)
    assert len(contrasts) == 180 and contrasts.primary.sum() == 6 and contrasts.holm_applied.sum() == 6
    np.testing.assert_allclose(contrasts[contrasts.contrast.eq("interaction")].mean_delta_bps, 3.)
    np.testing.assert_allclose(contrasts[contrasts.contrast.eq("reward_main")].mean_delta_bps, 4.5)
    print("factor evaluation selfcheck passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        assert args.root is not None and args.out is not None
        print(json.dumps(evaluate(args.root, args.out), ensure_ascii=False, allow_nan=False))
