"""OPD direction and exact optimizer recovery using tiny synthetic policies."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


SPEC = importlib.util.spec_from_file_location("allocflow_factor_train_test", Path(__file__).parents[1] / "scripts/allocflow_factor_train.py")
train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train)
torch.set_num_threads(1)


class TinyFlow(torch.nn.Module):
    def __init__(self, kind="FLOW"):
        super().__init__()
        self.kind = kind
        self.weight = torch.nn.Parameter(torch.tensor(.2, dtype=torch.float64))


class TinyPolicy:
    PolicyHead = TinyFlow

    @staticmethod
    def recompute(head, states, stock, context):
        mean = head.weight * stock[:, 0, 0]
        return (-.5 * (states[:, 1, 0] - mean).square())[:, None]

    @staticmethod
    def reference_kl(head, ref, states, stock, context):
        return (.5 * ((head.weight-ref.weight.detach()) * stock[:, 0, 0]).square())[:, None]


def sample(head, start, generator):
    stock = torch.full((4, 1, 1), 1 + start / 50, dtype=torch.float64)
    context = torch.zeros((4, 1), dtype=torch.float64)
    with torch.no_grad():
        action = head.weight * stock[:, 0, 0] + torch.randn(4, generator=generator, dtype=torch.float64)
        states = torch.stack((torch.zeros_like(action), action), 1)[..., None]
        old = TinyPolicy.recompute(head, states, stock, context)
    return action, [(states, old, stock, context)]


def test_opd_sign_clipping_and_no_reference_gradient():
    for preference, expected_sign in ((2., -1), (-2., 1), (100., -1)):
        current = torch.zeros((4, 4), requires_grad=True)
        old = torch.zeros((4, 4), requires_grad=True)
        reference = torch.full((4, 4), preference, requires_grad=True)
        loss, b = train.opd_surrogate(current, old, reference)
        loss.mean().backward()
        assert (current.grad * expected_sign > 0).all()
        assert b.abs().max() <= 5 and reference.grad is None and old.grad is None
    current = torch.full((4, 4), .1, requires_grad=True)
    penalty, _ = train.opd_surrogate(current, torch.zeros_like(current), torch.ones_like(current))
    penalty.mean().backward()
    assert (current.grad == 0).all()  # Positive-preference probability is already clipped.


def test_opd_first_step_zero_later_nonzero_and_frozen_il():
    head = TinyFlow()
    ref = copy.deepcopy(head).eval().requires_grad_(False)
    original = copy.deepcopy(ref.state_dict())
    reward, samples = sample(head, 3, torch.Generator().manual_seed(42))
    base, _ = train.sample_loss(TinyPolicy, head, ref, samples, reward, False)
    added, signal = train.sample_loss(TinyPolicy, head, ref, samples, reward, True)
    assert signal == 0. and torch.equal(base, added)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
    assert train._step(added, head, optimizer) > 0
    reward, samples = sample(head, 3, torch.Generator().manual_seed(43))
    later, signal = train.sample_loss(TinyPolicy, head, ref, samples, reward, True)
    assert signal > 0
    train._step(later, head, optimizer)
    assert all(parameter.grad is None for parameter in ref.parameters())
    for key, value in original.items():
        assert torch.equal(ref.state_dict()[key], value)
    assert all(torch.isfinite(parameter.grad).all() for parameter in head.parameters())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    root = Path("\\\\?\\" + str(tmp_path.resolve())) if os.name == "nt" else tmp_path
    parent = root / "a004"
    parent.mkdir()
    (parent / "train_panel.npz").write_bytes(b"synthetic panel identity")
    helper = root / "fixed_reward.py"; helper.write_text("# synthetic fixed-reward source", encoding="utf8")
    files = {}
    for name in ("run_allocflow_transfer.py", "allocflow_policy.py", "allocflow_ledger.py", "allocflow_data.py"):
        path = parent / "source/scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text("# frozen synthetic a004 " + name, encoding="utf8")
        files[str(path.resolve())] = train._sha(path)
    dump(parent / "manifest.json", {"files": files})
    starts = np.arange(20, dtype=np.int64)
    panel = {"window_starts_L": starts, "window_starts_S": starts}
    warms, teacher = [None] * 26, torch.zeros(26, dtype=torch.float64)
    def rollout(head, panel, start, side, seed, warm, generator, stochastic):
        reward, samples = sample(head, start, generator)
        return reward[:, None].expand(-1, 6), samples
    runtime = SimpleNamespace(OUT=parent, policy=TinyPolicy, load_panel=lambda phase: panel,
                              teachers=lambda panel, side: (warms, teacher), rollout=rollout,
                              ledger=SimpleNamespace(sixweek_reward_torch=lambda returns, teacher: returns.mean(-1)))
    fixed = SimpleNamespace(__file__=str(helper), load_runtime=lambda root: runtime,
        build_return_paths=lambda root, panel, side: {"starts": starts, "eligible": np.ones(len(starts), bool)},
        fixed_draws=lambda r, head, panel, start, side, seed, warm, generator: sample(head, start, generator))
    monkeypatch.setitem(sys.modules, "allocflow_fixed_reward", fixed)
    # Produce an actual identical tiny 200-step parent trajectory for reuse proof.
    head, reference = TinyFlow(), TinyFlow().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
    logs = [dict(step=i, stage="IL", loss=0., grad_norm=0.) for i in range(1, 301)]
    for i in range(200):
        loss, _, np_rng, _ = train._draw_loss(runtime, fixed, head, reference, panel, starts, warms, teacher, "L", 42, "sixweek", False, i)
        norm = train._step(loss, head, optimizer)
        logs.append(dict(step=i+301, stage="reward", loss=float(loss.detach()), grad_norm=norm))
    state = dict(net=head.state_dict(), il=reference.state_dict(), opt=optimizer.state_dict(), step=500, logs=logs,
                 sampler_seed=42*100000+499, panel_sha256=train._sha(parent / "train_panel.npz"),
                 numpy_rng=np_rng, torch_rng=torch.get_rng_state())
    path = parent / "L_FLOW_42.pt"
    with path.open("wb") as handle: torch.save(state, handle)
    dump(path.with_suffix(".json"), dict(status="complete", trained=True, steps=500, side="L", kind="FLOW", seed=42,
                                         cash=False, checkpoint_sha256=train._sha(path)))
    return root, runtime, fixed, state


def assert_same(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right): assert_same(a, b)
    else:
        assert left == right


def test_identical_sixweek_noopd_reuses_verified_parent_not_new_updates(synthetic, monkeypatch):
    root, runtime, fixed, parent = synthetic
    original_draw = train._draw_loss
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[-1]); return original_draw(*args, **kwargs)
    monkeypatch.setattr(train, "_draw_loss", counted)
    receipt = train.train(root, root / "reuse", "L", 42, "sixweek", False)
    assert calls == [0] and receipt["steps"] == 200 and receipt["reused_verified_parent"]
    assert receipt["parent_first_update_bridge"]["passed"] and receipt["parent_first_update_bridge"]["tolerance"] == 0.
    cp = torch.load(root / "reuse/L_sixweek_NOOPD_42.pt", map_location="cpu", weights_only=False)
    assert_same(cp["net"], parent["net"]); assert_same(cp["il"], parent["il"]); assert_same(cp["opt"], parent["opt"])
    assert train.train(root, root / "reuse", "L", 42, "sixweek", False) == receipt


def test_real_updates_and_atomic_interruption_resume_are_exact(synthetic, monkeypatch):
    root, _, _, parent = synthetic
    saved = train._atomic_checkpoint
    def interrupt(path, state):
        saved(path, state)
        if state["step"] == 25: raise RuntimeError("synthetic interruption after atomic commit")
    monkeypatch.setattr(train, "_atomic_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        train.train(root, root / "resume", "L", 42, "sharpe", True)
    monkeypatch.setattr(train, "_atomic_checkpoint", saved)
    resumed = train.train(root, root / "resume", "L", 42, "sharpe", True)
    continuous = train.train(root, root / "continuous", "L", 42, "sharpe", True)
    assert resumed["steps"] == continuous["steps"] == 200 and not resumed["reused_verified_parent"]
    a = torch.load(root / "resume/L_sharpe_OPD_42.pt", map_location="cpu", weights_only=False)
    b = torch.load(root / "continuous/L_sharpe_OPD_42.pt", map_location="cpu", weights_only=False)
    assert_same(a, b)
    assert_same(a["il"], parent["il"])
    assert a["logs"][0]["opd_preference_abs"] == 0.
    assert max(row["opd_preference_abs"] for row in a["logs"][1:]) > 0.
    assert not torch.equal(a["net"]["weight"], a["il"]["weight"])


def test_missing_fixed_paths_and_mismatched_resume_identity_fail_closed(synthetic):
    root, runtime, fixed, _ = synthetic
    fixed.build_return_paths = lambda *args: {"starts": [0], "eligible": [True]}
    with pytest.raises(ValueError, match="all original starts"):
        train.train(root, root / "badcoverage", "L", 42, "sharpe", True)
    head, ref = TinyFlow(), TinyFlow().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
    identity = dict(seed=42, updates=200, panel_sha256="panel", source="fixed")
    state = train._training_state(head, ref, optimizer, 0, [], identity, {}, None)
    path = root / "identity.pt"; train._atomic_checkpoint(path, state)
    with pytest.raises(ValueError, match="source/IL/sampler"):
        train.restore_checkpoint(path, head, ref, optimizer, {**identity, "source": "changed"})
