"""Reward/OPD factorial training from immutable a004 FLOW imitation endpoints.

Production work starts only through train(); import and unit helpers do not
touch project data. The frozen a004 runtime supplies all original policy math.
"""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


UPDATES = 200
SAVE_EVERY = 25


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def arm_name(side, seed, reward, opd):
    if side not in ("L", "S") or seed not in (42, 43) or reward not in ("sixweek", "sharpe") or type(opd) is not bool:
        raise ValueError("registered side/seed/reward/boolean OPD required")
    return f"{side}_{reward}_{'OPD' if opd else 'NOOPD'}_{seed}"


def _atomic_checkpoint(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
    os.replace(temporary, path)


def _atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(temporary, path)


def opd_surrogate(new_log, old_log, reference_log):
    """Negative clipped objective: positive reference preference raises log p."""
    old_log, reference_log = old_log.detach(), reference_log.detach()
    preference = (reference_log - old_log).clamp(-5, 5)
    ratio = (new_log - old_log).exp()
    return -torch.minimum(ratio * preference, ratio.clamp(.999, 1.001) * preference), preference


def _reference_log(policy, head, reference, states, stock, context):
    # Dropout is zero. Matching train/eval arithmetic avoids a spurious first-
    # step OPD signal caused solely by Transformer inference fast paths.
    mode = reference.training
    reference.train(head.training)
    try:
        with torch.no_grad():
            return policy.recompute(reference, states, stock, context)
    finally:
        reference.train(mode)


def sample_loss(policy, head, reference, samples, rewards, opd):
    """Original a004 clipped policy gradient/KL, optionally plus OPD at 0.1."""
    rewards = rewards.detach()
    if rewards.shape != (4,) or not torch.isfinite(rewards).all() or not samples:
        raise ValueError("four finite candidate rewards and sampled transitions required")
    advantage = ((rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)).clamp(-5, 5)
    pieces, preferences = [], []
    for states, old_log, stock, context in samples:
        states, old_log, stock, context = [value.detach() for value in (states, old_log, stock, context)]
        new_log = policy.recompute(head, states, stock, context)
        ratio = (new_log - old_log).exp()
        a = advantage[:, None]
        clipped = torch.minimum(ratio * a, ratio.clamp(.999, 1.001) * a)
        # Keep this expression/order identical to the original NOOPD objective.
        terms = -clipped + .004 * policy.reference_kl(head, reference, states, stock, context)
        if opd:
            penalty, preference = opd_surrogate(new_log, old_log, _reference_log(policy, head, reference, states, stock, context))
            terms = terms + .1 * penalty
            preferences.append(preference.abs().mean())
        pieces.append(terms.mean())
    loss = torch.stack(pieces).mean()
    signal = float(torch.stack(preferences).mean()) if preferences else 0.
    return loss, signal


def _identity(root, runtime, fixed, parent_path, side, seed, reward, opd):
    parent = Path(runtime.OUT)
    manifest_path = parent / "manifest.json"
    manifest = _read(manifest_path)
    frozen_sources = {}
    for name in ("run_allocflow_transfer.py", "allocflow_policy.py", "allocflow_ledger.py", "allocflow_data.py"):
        path = (parent / "source/scripts" / name).resolve()
        actual = _sha(path)
        if manifest["files"].get(str(path)) != actual:
            raise ValueError(f"a004 frozen source fingerprint differs: {path}")
        frozen_sources[str(path)] = actual
    return dict(arm=arm_name(side, seed, reward, opd), seed=seed, side=side, reward=reward, opd=opd,
                updates=UPDATES, original_global_step_start=300, paths_per_update=2, candidates=4,
                lr=.0001, weight_decay=.01, clip_norm=1., ratio_clip=.001, kl_weight=.004, opd_weight=.1 if opd else 0.,
                parent_checkpoint_sha256=_sha(parent_path), parent_receipt_sha256=_sha(parent_path.with_suffix(".json")),
                parent_manifest_sha256=_sha(manifest_path), panel_sha256=_sha(parent / "train_panel.npz"),
                frozen_sources=frozen_sources, trainer_source_sha256=_sha(__file__), reward_source_sha256=_sha(fixed.__file__))


def _validate_parent(parent, side, seed, panel_sha):
    path = Path(parent) / f"{side}_FLOW_{seed}.pt"
    receipt = _read(path.with_suffix(".json"))
    if (receipt.get("status") != "complete" or receipt.get("trained") is not True or receipt.get("steps") != 500
            or receipt.get("side") != side or receipt.get("kind") != "FLOW" or receipt.get("seed") != seed
            or receipt.get("cash") is not False or receipt.get("checkpoint_sha256") != _sha(path)):
        raise ValueError("original a004 FLOW checkpoint receipt differs")
    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"il", "net", "opt", "torch_rng", "numpy_rng", "logs", "step", "sampler_seed", "panel_sha256"}
    if (required - state.keys() or state["step"] != 500 or state["panel_sha256"] != panel_sha
            or state["sampler_seed"] != seed * 100000 + 499
            or [row.get("step") for row in state["logs"]] != list(range(1, 501))):
        raise ValueError("original a004 training identity/budget differs")
    for group in state["opt"]["param_groups"]:
        if (group["lr"] != .0001 or group["weight_decay"] != .01 or tuple(group["betas"]) != (.9, .999) or group["eps"] != 1e-8):
            raise ValueError("original reward optimizer hyperparameters differ")
    return path, state


def _draw_loss(runtime, fixed, head, reference, panel, starts, warms, teacher, side, seed, reward, opd, step):
    draw_seed = seed * 100000 + 300 + step
    rng = np.random.default_rng(draw_seed)
    generator = torch.Generator().manual_seed(draw_seed)
    head.train()
    losses, signals = [], []
    for start in rng.choice(starts, size=2, replace=True):
        start = int(start)
        with torch.no_grad():
            if reward == "sixweek":
                returns, samples = runtime.rollout(head, panel, start, side, seed, warms[start], generator, True)
                rewards = runtime.ledger.sixweek_reward_torch(returns, teacher[start:start+6])
            else:
                rewards, samples = fixed.fixed_draws(runtime, head, panel, start, side, seed, warms[start], generator)
        loss, signal = sample_loss(runtime.policy, head, reference, samples, rewards, opd)
        losses.append(loss); signals.append(signal)
    return torch.stack(losses).mean(), float(np.mean(signals)), rng.bit_generator.state, generator.get_state()


def _step(loss, head, optimizer):
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite factor loss")
    optimizer.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
    if not torch.isfinite(norm):
        raise ArithmeticError("nonfinite factor gradient")
    optimizer.step()
    return float(norm)


def _training_state(head, reference, optimizer, step, logs, identity, numpy_rng, generator_rng, reused=False):
    return dict(net=head.state_dict(), il=reference.state_dict(), opt=optimizer.state_dict(), step=step, logs=logs,
                torch_rng=torch.get_rng_state(), numpy_rng=numpy_rng, generator_rng=generator_rng,
                next_draw_seed=identity["seed"] * 100000 + 300 + step, identity=identity,
                panel_sha256=identity["panel_sha256"], reused_parent=reused)


def restore_checkpoint(path, head, reference, optimizer, identity):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (state.get("identity") != identity or not 0 <= state.get("step", -1) <= identity["updates"]
            or state.get("next_draw_seed") != identity["seed"] * 100000 + 300 + state["step"]
            or len(state.get("logs", [])) != state["step"]
            or any(not torch.equal(value, state["il"][key]) for key, value in reference.state_dict().items())):
        raise ValueError("factor checkpoint source/IL/sampler identity differs")
    head.load_state_dict(state["net"])
    optimizer.load_state_dict(state["opt"])
    torch.set_rng_state(state["torch_rng"])
    return state


def train(root, out, side, seed, reward, opd):
    """Run a registered 200-update arm, or verify/reuse exact original NOOPD."""
    name = arm_name(side, seed, reward, opd)
    import allocflow_fixed_reward as fixed
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    runtime = fixed.load_runtime(root)
    panel = runtime.load_panel("train")
    panel_sha = _sha(Path(runtime.OUT) / "train_panel.npz")
    parent_path, parent = _validate_parent(runtime.OUT, side, seed, panel_sha)
    identity = _identity(root, runtime, fixed, parent_path, side, seed, reward, opd)
    starts = panel["window_starts_" + side]
    if len(starts) < 16:
        raise ValueError("too few original sixweek starts")
    if reward == "sharpe":
        paths = fixed.build_return_paths(root, panel, side)
        eligible = dict(zip(np.asarray(paths["starts"]).tolist(), np.asarray(paths["eligible"]).tolist()))
        if any(not eligible.get(int(start), False) for start in starts):
            raise ValueError("fixed reward does not cover all original starts; do not change the sampling set")
        runtime.fixed_paths = {side: paths}
    warms, teacher = runtime.teachers(panel, side)
    torch.manual_seed(seed)
    head = runtime.policy.PolicyHead("FLOW")
    head.load_state_dict(parent["il"])
    reference = copy.deepcopy(head).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0001, weight_decay=.01)
    checkpoint, receipt_path = out / (name + ".pt"), out / (name + ".json")
    begin, logs, reused, bridge = 0, [], False, None
    if checkpoint.exists():
        state = restore_checkpoint(checkpoint, head, reference, optimizer, identity)
        begin, logs, reused = state["step"], state["logs"], state.get("reused_parent", False)
        bridge = state.get("parent_first_update_bridge")
        if receipt_path.exists():
            receipt = _read(receipt_path)
            if begin != UPDATES or receipt.get("checkpoint_sha256") != _sha(checkpoint) or receipt.get("identity") != identity:
                raise ValueError("published factor receipt differs")
            return receipt
    elif receipt_path.exists():
        raise ValueError("factor receipt exists without checkpoint")
    elif reward == "sixweek" and not opd:
        # This reproduces the first original RL loss and preclip gradient norm;
        # exact equality plus immutable final-state/optimizer identity permits
        # reusing the already completed, identical 200 updates.
        loss, _, numpy_rng, generator_rng = _draw_loss(runtime, fixed, head, reference, panel, starts, warms, teacher, side, seed, reward, False, 0)
        optimizer.zero_grad(); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        expected = parent["logs"][300]
        bridge = dict(passed=float(loss.detach()) == expected["loss"] and float(norm) == expected["grad_norm"],
                      original_step=301, loss=float(loss.detach()), grad_norm=float(norm),
                      original_loss=expected["loss"], original_grad_norm=expected["grad_norm"], tolerance=0.)
        if bridge["passed"]:
            head.load_state_dict(parent["net"])
            optimizer.load_state_dict(parent["opt"])
            torch.set_rng_state(parent["torch_rng"])
            logs = [{**row, "parent_step": row["step"], "step": row["step"] - 300} for row in parent["logs"][300:]]
            state = _training_state(head, reference, optimizer, UPDATES, logs, identity, parent["numpy_rng"], None, True)
            state["parent_first_update_bridge"] = bridge
            _atomic_checkpoint(checkpoint, state)
            begin, reused = UPDATES, True
    for step in range(begin, UPDATES):
        loss, signal, numpy_rng, generator_rng = _draw_loss(runtime, fixed, head, reference, panel, starts, warms, teacher, side, seed, reward, opd, step)
        norm = _step(loss, head, optimizer)
        logs.append(dict(step=step+1, stage="reward", loss=float(loss.detach()), grad_norm=norm, opd_preference_abs=signal))
        if (step + 1) % SAVE_EVERY == 0 or step + 1 == UPDATES:
            state = _training_state(head, reference, optimizer, step+1, logs, identity, numpy_rng, generator_rng)
            state["parent_first_update_bridge"] = bridge
            _atomic_checkpoint(checkpoint, state)
            print(name, step+1, float(loss.detach()), flush=True)
    receipt = dict(status="complete", trained=True, steps=UPDATES, side=side, seed=seed, reward=reward, opd=opd,
                   checkpoint_sha256=_sha(checkpoint), identity=identity, reused_verified_parent=reused,
                   parent_first_update_bridge=bridge, imitation_training=False, frozen_reference="original a004 IL",
                   optimizer_start="fresh AdamW at original RL step300", original_total_steps=500 if reused else None)
    _atomic_json(receipt_path, receipt)
    return receipt
