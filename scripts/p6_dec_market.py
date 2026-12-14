"""Freeze the December P6 mean-readout and label interventions into a private checkout."""
from pathlib import Path
import os
import shutil

import torch


def selected_arm(cfg):
    saved = cfg.get("p6_dec_arm")
    requested = os.environ.get("P6_DEC_ARM")
    if saved and requested and saved != requested:
        raise ValueError(f"checkpoint arm {saved!r} differs from runtime arm {requested!r}")
    return saved or requested or "A"


def group_mean(values, group, count):
    return values.new_zeros(len(count)).index_add(0, group, values) / count.clamp_min(1)


def component_targets(y, effective_group):
    """Market/industry averages on mature labels only, with decision-time group IDs."""
    _, group, count = torch.unique(effective_group, return_inverse=True, return_counts=True)
    industry = group_mean(y, group, count)[group] - y.mean()
    return industry, y - industry


def tail_membership(y):
    """Each tail gets exactly k names in fractional mass, including boundary ties."""
    n = y.numel()
    k = min(n // 2, max(1, (2 * n + 5) // 10))
    if not k or y.min() == y.max():
        return None
    def side(cutoff, strict):
        tied = y == cutoff
        return strict.to(y.dtype) + tied * ((k - strict.sum()).to(y.dtype) / tied.sum())
    ordered = y.sort().values
    low, high = ordered[k - 1], ordered[n - k]
    return side(low, y < low) + side(high, y > high)


def separate_mean_loss(output, y, keep, s_ref, arm):
    dates = []
    for t, mask in enumerate(keep):
        if not mask.any():
            continue
        target = y[t, mask]
        if arm in ("B", "D"):
            sector, stock = component_targets(target, output["effective_group"][t, mask])
            sector_error = (output["industry_log"][t, mask] - sector) / s_ref
            stock_hat = output["market_log"][t, mask] + output["alpha_log"][t, mask]
            stock_error = (stock_hat - stock) / s_ref
            dates.append(0.5 * (sector_error.square() + stock_error.square()).mean())
        else:
            membership = tail_membership(target)
            if membership is None:
                continue
            weights = {"T0": torch.ones_like(membership), "T1": membership,
                       "T2": 1 + membership}[arm]
            error = (output["mu_log"][t, mask] - target) / s_ref
            dates.append(0.5 * (weights * error.square()).sum() / weights.sum())
    return torch.stack(dates).mean() if dates else y.new_zeros(())


def stock_market_component(stock_readout, alpha, group, count, arm):
    # For serialization, retain a common market contribution. In C/D the unprojected
    # stock head may contain between-industry differences. In M2 these are projected out.
    common = stock_readout.sum() / count.sum().clamp_min(1)
    center = group_mean(stock_readout, group, count)[group] if arm == "M2" else common
    return common, alpha + (stock_readout - center)


def _edit_once(text, old, new):
    if text.count(new) == 1:
        return text
    if text.count(old) != 1:
        raise ValueError(f"unexpected frozen source at {old[:90]!r}")
    return text.replace(old, new, 1)


def patch_source(source: Path):
    """Apply only to an isolated copy of outputs/optimizer_activation_v1/frozen_source."""
    source = Path(source).resolve()
    repo = Path(__file__).resolve().parents[1]
    if source in (repo, repo / "outputs/optimizer_activation_v1/frozen_source"):
        raise ValueError("patch_source needs a private source copy")
    package = source / "src/quant_mvp"
    financial, engine = (package / name for name in ("financial_return.py", "hierarchy_engine.py"))
    contents = financial.read_text(encoding="utf-8")
    changes = [
        ("from .model import AttentionEncoder",
         "from .p6_dec_market import selected_arm, separate_mean_loss, stock_market_component\n"
         "from .model import AttentionEncoder"),
        ("        self.family = cfg.get", "        self.dec_arm = selected_arm(cfg)\n        self.family = cfg.get"),
        ("                m = self.market_head(cm).squeeze(-1) + dm",
         "                stock_market = self.dec_arm in ('C', 'D', 'M2')\n"
         "                m = self.market_head(z[t, mask] if stock_market else cm).squeeze(-1) + dm"),
        ("                a = self.alpha_head(z[t, mask]).squeeze(-1) + da",
         "                a = self.alpha_head(z[t, mask]).squeeze(-1) + (da * 0 if self.dec_arm == 'M3' else da)"),
        ("                mu = m + delta[inv] + alpha",
         "                if stock_market:\n"
         "                    m, alpha = stock_market_component(m, alpha, inv, count, self.dec_arm)\n"
         "                mu = m + delta[inv] + alpha"),
        ("*, mean_s_ref=None, industry_projection_weight=0.):",
         "*, mean_s_ref=None, industry_projection_weight=0., dec_arm='A'):"),
        ("        loss = loss + .5 * ((target - mu) / mean_s_ref).square()",
         "        if dec_arm not in ('B', 'D', 'T0', 'T1', 'T2'):\n"
         "            loss = loss + .5 * ((target - mu) / mean_s_ref).square()"),
        ("    if industry_projection_weight:\n",
         "    if mean_s_ref is not None and dec_arm in ('B', 'D', 'T0', 'T1', 'T2'):\n"
         "        objective = objective + separate_mean_loss(output, y, keep, mean_s_ref, dec_arm)\n"
         "    if industry_projection_weight:\n"),
    ]
    for old, new in changes:
        contents = _edit_once(contents, old, new)
    engine_contents = _edit_once(engine.read_text(encoding="utf-8"),
                                 "**({'mean_s_ref':model.s_ref,", "**({'mean_s_ref':model.s_ref,'dec_arm':model.dec_arm,")
    compile(contents, str(financial), "exec")
    compile(engine_contents, str(engine), "exec")
    shutil.copyfile(__file__, package / "p6_dec_market.py")
    financial.write_text(contents, encoding="utf-8")
    engine.write_text(engine_contents, encoding="utf-8")


def preflight(source, run, device="cpu"):
    """Paired gradient, missing-label, projection, checkpoint, and tie checks on the real factory."""
    import json
    import sys
    import yaml
    sys.path.insert(0, str(Path(source).resolve() / "src"))
    from quant_mvp import financial_return as fin
    if Path(fin.__file__).resolve().parents[2] != Path(source).resolve():
        raise RuntimeError("preflight must import the isolated runtime in a fresh process")
    run = Path(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    prep = json.loads((run / "preprocessing.json").read_text(encoding="utf-8"))
    weights = torch.load(run / "epoch_1.pt", map_location="cpu", weights_only=True)
    ids = [0] * 6 + [1] * 5 + [-1, -1, 2]
    weights["industry_ids"] = torch.tensor(ids)
    torch.manual_seed(211)
    model = fin.build_model(cfg, ids, prep).to(device).eval()
    model.load_state_dict(weights)
    mask = torch.ones(2, len(ids), dtype=torch.bool, device=device)
    mask[1, -1] = False
    x = torch.randn(2, len(ids), 40, cfg["n_features"], device=device)
    market = torch.randn(2, 6, device=device)
    targets = torch.randn(mask.shape, device=device) * .04
    _, stock = component_targets(targets[0], weights["industry_ids"].to(device))
    torch.testing.assert_close(stock.mean(), targets[0].mean())
    out = {}
    losses = {}
    max_reconstruction = 0.
    for arm in ("A", "B", "C", "D", "M2", "M3", "T0", "T1", "T2"):
        model.dec_arm = arm
        out[arm] = pred = model(x, None, market, mask)
        total = sum(pred[key][mask] for key in fin.CONTRIBUTIONS)
        max_reconstruction = max(max_reconstruction, (total - pred["mu_log"][mask]).abs().max().item())
        torch.testing.assert_close(total, pred["mu_log"][mask], atol=1e-8, rtol=1e-5)
        losses[arm] = fin.date_mean_nll(pred, targets, mask, model.family, mean_s_ref=model.s_ref, dec_arm=arm)
    for arm in ("B", "T0", "T1", "T2"):
        torch.testing.assert_close(out["A"]["mu_log"][mask], out[arm]["mu_log"][mask], rtol=0, atol=0)
    torch.testing.assert_close(out["C"]["mu_log"][mask], out["D"]["mu_log"][mask], rtol=0, atol=0)
    torch.testing.assert_close(losses["A"], losses["B"])
    torch.testing.assert_close(losses["A"], losses["T0"])
    params = [model.alpha_head.weight, model.market_head[-1].weight, model.industry_head[-1].weight,
              model.encoder.input_proj[0].weight] if hasattr(model.encoder, "input_proj") and isinstance(
                  model.encoder.input_proj, torch.nn.Sequential) else [model.alpha_head.weight,
              model.market_head[-1].weight, model.industry_head[-1].weight]
    a_grad, b_grad = (torch.autograd.grad(losses[arm], params) for arm in ("A", "B"))
    max_grad_error = max((a - b).abs().max().item() for a, b in zip(a_grad, b_grad))
    for a, b in zip(a_grad, b_grad):
        torch.testing.assert_close(a, b, rtol=5e-5, atol=5e-7)
    for t in range(len(mask)):
        group = out["M2"]["effective_group"][t, mask[t]]
        alpha = out["M2"]["alpha_log"][t, mask[t]]
        for g in group.unique():
            torch.testing.assert_close(alpha[group == g].mean(), alpha.new_tensor(0.), atol=1e-8, rtol=0)
    sec_diff = (out["C"]["mu_log"][mask] - out["M2"]["mu_log"][mask]).abs().max().item()
    if sec_diff <= 0:
        raise AssertionError("unprojected and projected readouts did not separate")
    # Explicit split-target arithmetic on a partially labelled group.
    toy_y = torch.tensor([[1., 4., 12., 60., 8.]], device=device)
    toy_mask = torch.tensor([[True, True, True, False, True]], device=device)
    groups = torch.tensor([[0, 0, 1, 1, 2]], device=device)
    d, q = component_targets(toy_y[toy_mask], groups[toy_mask])
    torch.testing.assert_close(d + q, toy_y[toy_mask])
    torch.testing.assert_close(d, d.new_tensor([2.5, 2.5, 12., 8.]) - 6.25)
    ties = torch.tensor([0., 0., 0., 2., 8., 8., 8., 8., 8., 8.], device=device)
    torch.testing.assert_close(tail_membership(ties), ties.new_tensor([2/3]*3 + [0.] + [1/3]*6))
    assert tail_membership(torch.ones_like(ties)) is None
    return dict(max_reconstruction=max_reconstruction, full_mask_AB_gradient_error=max_grad_error,
                unprojected_minus_projected_max=sec_diff, AB_loss_diff=(losses["A"] - losses["B"]).item())
