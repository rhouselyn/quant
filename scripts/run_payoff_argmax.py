"""Replay the locked three-state heads with argmax actions instead of a 0.60 gate."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch

import run_payoff_gate as parent

ROOT = parent.ROOT
OUT = Path(__file__).resolve().parent.parent
PRIOR = ROOT / "outputs/payoff_gate_v1/a002"
SEEDS = (42, 43, 44)
ORIGINAL_ACTION = parent.action
ORIGINAL_METRICS = parent.probability_metrics
ORIGINAL_DUMP = parent.dump
INPUTS = ["prepared.npz", "prepared.json", "training_labels.parquet",
          *[f"{name}_{s}.{ext}" for s in SEEDS for name, ext in (("head", "pt"), ("trained", "json"))]]


def action(prob, original, split=False):
    if not np.isfinite(original):
        return 0., 0.
    p = np.asarray(prob)
    assert p.shape == (3,) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert abs(p.sum() - 1.) < 1e-6
    state = int(np.argmax(p))  # Exact ties retain the registered class order: loss, gain, mixed.
    if state == 0:
        return 0., 0.
    if split and state == 1:
        return .5, .5
    return (1., 0.) if original > 0 else (0., 1.)


def probability_metrics(prob, payoff):
    result, calibration = ORIGINAL_METRICS(prob, payoff)
    target = payoff.reindex(prob.index)
    valid = target.valid.to_numpy(bool)
    y = target.state.to_numpy()[valid]
    predicted = prob.to_numpy()[valid].argmax(1)
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (y, predicted), 1)
    result.update(decision_rule="argmax; ties loss, gain, mixed", confusion_true_by_pred=confusion.tolist(),
                  predicted_counts=np.bincount(predicted, minlength=3).tolist())
    for k, name in ((0, "loss"), (1, "gain")):
        hit = predicted == k
        result[name] = dict(triggered=int(hit.sum()), true_count=int((y == k).sum()),
                            true_positive=int(((y == k) & hit).sum()),
                            precision=float((y[hit] == k).mean()) if hit.any() else None,
                            recall=float(hit[y == k].mean()) if (y == k).any() else None)
    return result, calibration


def dump(name, value):
    if name == "fit.json":
        value = dict(value, threshold=None, decision_rule="argmax", parent_attempt=str(PRIOR),
                     weights_refitted=False, class_tie_order=["joint_loss", "joint_gain", "mixed"])
    ORIGINAL_DUMP(name, value)


def bind():
    # Bind the copied parent module inside this job; parent files and the old attempt stay immutable.
    parent.OUT = OUT
    parent.action = action
    parent.probability_metrics = probability_metrics
    parent.dump = dump


def selfcheck():
    assert ORIGINAL_ACTION([.40, .35, .25], 1) == (1., 0.)
    assert action([.40, .35, .25], 1) == (0., 0.)
    assert action([.30, .40, .30], -1, True) == (.5, .5)
    assert action([.30, .40, .30], -1, False) == (0., 1.)
    assert action([.30, .30, .40], 1, True) == (1., 0.)
    assert action([.40, .40, .20], -1, True) == (0., 0.)
    assert action([.20, .40, .40], -1, True) == (.5, .5)
    assert action([1., 0., 0.], np.nan, True) == (0., 0.)
    return dict(low_confidence_argmax=True, exact_ties_fixed=True, old_cash_preserved=True)


def preflight():
    checks = selfcheck()
    assert parent.sha(OUT / "prepared.npz") == parent.read(OUT / "prepared.json")["sha256"]
    prob = parent.probabilities("validation")
    expected = pd.read_csv(PRIOR / "validation_signals.csv", parse_dates=["date"]).set_index("date")
    pd.testing.assert_frame_equal(prob, expected, check_exact=False, rtol=0, atol=1e-7, check_dtype=False, check_names=False)
    signature = parent.read(PRIOR / "fit.json")
    for s in SEEDS:
        info = parent.read(OUT / f"trained_{s}.json")
        assert info == signature["heads"][str(s)]
        assert parent.sha(OUT / f"head_{s}.pt") == info["sha256"]
    signal = parent.study.calendar("validation")
    rows = []
    for d, z in signal.items():
        p = prob.loc[d].to_numpy() if d in prob.index else np.array([0., 0., 1.])
        for split, arm in ((False, "CASH"), (True, "CASH_HALF")):
            old, new = ORIGINAL_ACTION(p, z, split), action(p, z, split)
            rows.append(dict(date=d, arm=arm, predicted_state=int(np.argmax(p)) if np.isfinite(z) else -1,
                             old_long=old[0], old_short=old[1], long_share=new[0], short_share=new[1],
                             changed=old != new, old_cash=not np.isfinite(z)))
    frame = pd.DataFrame(rows)
    parent.save(OUT / "decision_bridge.csv", lambda p: frame.to_csv(p, index=False))
    dump("ready.json", dict(**checks, unchanged_probabilities=True, pretrained_steps={str(s): signature["heads"][str(s)]["selected_step"] for s in SEEDS},
                             changed_weeks=frame.groupby("arm").changed.sum().astype(int).to_dict()))


def report():
    parent.report()
    metrics = parent.read(OUT / "validation_probability_metrics.json")
    actions = pd.read_csv(OUT / "validation_actions.csv", parse_dates=["date"])
    signal = parent.study.calendar("validation")
    counts = {}
    for arm, g in actions.groupby("arm"):
        active = g.date.map(signal.notna())
        counts[arm] = dict(cash=int((active & g.long_share.eq(0) & g.short_share.eq(0)).sum()),
                           split=int((active & g.long_share.eq(.5) & g.short_share.eq(.5)).sum()),
                           original_cash=int((~active).sum()))
    files = {n: parent.sha(OUT / n) for n in INPUTS}
    assert all(v == parent.sha(PRIOR / n) for n, v in files.items())
    dump("summary.json", dict(rule="argmax", counts=counts, probability_metrics=metrics,
                              selected=parent.read(OUT / "selection.json")["selected"],
                              reused_inputs_sha256=files, weights_unchanged=True,
                              output_complete_sha256=parent.sha(OUT / "complete.json")))


def publish():
    import difflib
    import inspect
    import durable_research_worker as worker
    out = ROOT / "outputs/payoff_argmax_v1/a001"
    source = out / "source"
    assert not out.exists(), "Publish a new attempt instead of replacing evidence"
    old_manifest = parent.read(PRIOR / "manifest.json")
    complete = parent.read(PRIOR / "complete.json")
    assert parent.read(ROOT / "outputs/research_worker_v1/queue/state/payoff_gate_a002_report.json")["state"] == "done"
    source.mkdir(parents=True)
    modules = ["run_payoff_gate.py", "payoff_gate_labels.py", "weekly_policy_study.py", "run_cross_rank_expert.py",
               "hybrid_book_benchmark.py", "rank_risk_parent.py"]
    for name in modules:
        p = PRIOR / "source" / name
        assert parent.sha(p) == old_manifest["files"][str(p)]
        shutil.copy2(p, source)
    for p in (Path(__file__), ROOT / "tests/test_payoff_argmax.py", ROOT / "docs/research_20261204_payoff_argmax_protocol.md"):
        shutil.copy2(p, source)
    for name in INPUTS:
        p = PRIOR / name
        if name in complete["files"]: assert parent.sha(p) == complete["files"][name]
        shutil.copy2(p, out / name)
    worker.write(out / "rule_lock.json", dict(rule="argmax", classes=["loss", "gain", "mixed"], tie_order=[0, 1, 2],
                 arms=["BASE", "CASH", "CASH_HALF"], parent_attempt=str(PRIOR), retrain=False, threshold=None,
                 primary_benchmark="hybrid_benchmark_v1/a001", validation_then_unique_history=True))
    (out / "policy_action.diff").write_text("".join(difflib.unified_diff(
        inspect.getsource(ORIGINAL_ACTION).splitlines(keepends=True), inspect.getsource(action).splitlines(keepends=True),
        fromfile="payoff_gate_a002/action", tofile="payoff_argmax_a001/action")), encoding="utf8")
    paths = [*source.iterdir(), *(out / n for n in INPUTS), out / "rule_lock.json", out / "policy_action.diff",
             *(PRIOR / n for n in ("manifest.json", "fit.json", "complete.json", "validation_signals.csv", "validation_probability_metrics.json")),
             *(PRIOR / n for n in INPUTS)]
    files = dict(old_manifest["files"])
    files.update({str(p): parent.sha(p) for p in paths})
    manifest = out / "manifest.json"
    worker.write(manifest, dict(attempt="a001", parent=str(PRIOR), files=files, python=sys.version,
                               versions={k: importlib.metadata.version(k) for k in ("numpy", "torch", "pandas", "scikit-learn", "pyarrow", "scipy")}))
    central = ROOT / "outputs/research_worker_v1"
    products = {"preflight": ["ready.json", "decision_bridge.csv"],
                "validation": ["fit.json", "selection.json", "validation_metrics.csv", "validation_weeks.parquet", "validation_signals.csv", "validation_actions.csv"],
                "history": ["complete.json", "test_metrics.csv", "test_weeks.parquet"],
                "report": ["results.md", "report.json", "summary.json"]}
    jobs = []
    for stage, names in products.items():
        jobs.append(dict(id=f"payoff_argmax_a001_{stage}", attempt="payoff-argmax-a001", priority=66, resource="cpu", resume_safe=True,
                         cwd=str(source), hash_manifest=str(manifest), needs_states=[jobs[-1]["id"]] if jobs else ["payoff_gate_a002_report"],
                         commands=[[sys.executable, "-B", "-u", str(source / Path(__file__).name), stage]], outputs=[str(out / n) for n in names],
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")))
    worker.validate_jobs(worker.original.scan_jobs(central) + jobs)
    worker.write(out / "jobs.json", jobs)
    for job in jobs: worker.publish_job(central, job)
    print(out / "jobs.json", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
    else:
        bind()
        {"preflight": preflight, "validation": lambda: parent.evaluate("validation"),
         "history": lambda: parent.evaluate("test"), "report": report}[sys.argv[1]]()
