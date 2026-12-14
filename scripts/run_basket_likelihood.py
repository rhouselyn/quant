"""Train Bernoulli direction heads on the two basket means, with real weeks only."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import run_gaussian_direction as model
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

TEACHERS = study.ROOT/"outputs/bce_learning_curve_v1"
PROJECTION = study.ROOT/"outputs/affine_projection_v1/a001"
ARMS = ("FREE","F10","W48_FREE","W48_F10")


def direct(head, means):
    h = head.norm(head.proj(means))
    return head.output(head.final_norm(h + head.ffn(h)).flatten(1)).flatten()


def initialize(seed, arm="FREE"):
    from rank_risk_parent import LegPool
    torch.manual_seed(seed)
    if not arm.startswith("W48"):
        return LegPool(False)
    nn = torch.nn
    head = nn.Module()
    head.proj = nn.Linear(129,48)
    head.norm = nn.LayerNorm(48)
    head.ffn = nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,48))
    head.final_norm = nn.LayerNorm(48)
    head.output = nn.Linear(96,1)
    return head


def training_data(seed):
    with np.load(model.ROSTER/f"old_s{seed}_data.npz") as f:
        raw = f["base"]
        flat = raw.reshape(-1,129)
        mu,sd = flat.mean(0),flat.std(0)+1e-6
        old = torch.load(TEACHERS/f"N473_W32_B100_plain_f10_s{seed}.pt",weights_only=True)
        np.testing.assert_allclose(mu,old["mu"].numpy(),rtol=0,atol=5e-8)
        np.testing.assert_allclose(sd,old["sd"].numpy(),rtol=0,atol=5e-8)
        mu,sd = old["mu"].numpy(),old["sd"].numpy()
        arrays = [torch.from_numpy(((model.pool(v).reshape(-1,2,129)-mu)/sd).astype("float32"))
                  for v in (raw, f["vx"])]
        y,vy = [torch.from_numpy((f[k]>0).astype("float32")) for k in ("y","vy")]
    return (*arrays,y,vy),mu,sd


def fit(arm,seed,tensors,path,stop=100):
    x,v,y,vy = tensors
    head = initialize(seed,arm)
    opt = torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01)
    best,best_step,best_state,trace = float("inf"),0,None,[]
    if path.exists():
        saved = torch.load(path,weights_only=True)
        head.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        best,best_step,best_state,trace = [saved[k] for k in ("best","best_step","best_state","trace")]
    for step in range(len(trace)+1,stop+1):
        if arm.endswith("F10") and step>10:
            head.proj.requires_grad_(False)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(direct(head,x),y)
        loss.backward()
        opt.step()
        with torch.inference_mode():
            val = float(F.binary_cross_entropy_with_logits(direct(head,v),vy))
        assert np.isfinite([loss.item(),val]).all()
        trace.append([loss.item(),val])
        if val < best:
            best,best_step,best_state = val,step,copy.deepcopy(head.state_dict())
        if step%10==0 or step==stop:
            save(path,lambda p:torch.save(dict(state=head.state_dict(), optimizer=opt.state_dict(),
                 best=best,best_step=best_step,best_state=best_state,trace=trace,rng=torch.get_rng_state()),p))
    return best_step,best,trace,best_state


def preflight():
    assert model.read(PROJECTION/"complete.json")["historical_pass"] is False
    tensors,mu,sd = training_data(42)
    with np.load(model.ROSTER/"old_s42_data.npz") as f:
        raw = torch.from_numpy((f["base"][:12]-mu)/sd)
    head = initialize(42)
    old = head(raw).flatten()
    new = direct(head,tensors[0][:12])
    torch.testing.assert_close(old,new,atol=2e-6,rtol=0)
    y = tensors[2][:12]
    def grad(z):
        return torch.autograd.grad(F.binary_cross_entropy_with_logits(z,y),tuple(head.parameters()))
    for a,b in zip(grad(old),grad(new)):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=0)
    small = tuple(x[:12] for x in tensors)
    for arm in ARMS:
        a = fit(arm,42,small,model.OUT/f"smoke_{arm}_full.pt",14)
        path = model.OUT/f"smoke_{arm}_resume.pt"
        fit(arm,42,small,path,10)
        b = fit(arm,42,small,path,14)
        assert a[:3]==b[:3] and all(torch.equal(a[3][k],b[3][k]) for k in a[3])
    model.dump("ready.json",dict(exact_resume=True, forward_and_gradients=True, original_train_weeks=473))


def train(seed):
    tensors,mu,sd = training_data(seed)
    result = {}
    for arm in ARMS:
        path = model.OUT/f"{arm}_{seed}.pt"
        step,best,trace,_ = fit(arm,seed,tensors,path)
        assert len(trace)==100
        result[arm] = dict(step=step,val_bce=best,sha=sha(path),path=path.name)
    model.dump(f"trained_{seed}.json",dict(mu=mu.tolist(),sd=sd.tolist(),heads=result))


def scores(fit,x,arm):
    members = []
    for i,seed in enumerate(model.SEEDS):
        row = fit[str(seed)]
        item = row["heads"][arm]
        p = model.OUT/item["path"]
        assert sha(p)==item["sha"]
        head = initialize(seed,arm)
        head.load_state_dict(torch.load(p,weights_only=True)["best_state"])
        means = x[:,258*i:258*(i+1)].reshape(-1,2,129)
        xx = torch.tensor((means-row["mu"])/row["sd"], dtype=torch.float32)
        with torch.inference_mode():
            members.append(direct(head,xx).numpy())
    return np.mean(members,axis=0)


def run(stage):
    if stage=="preflight":
        preflight()
    elif stage.startswith("train_"):
        train(int(stage.split("_")[1]))
    else:
        if stage=="validation":
            model.dump("fit.json",{str(s):model.read(model.OUT/f"trained_{s}.json") for s in model.SEEDS})
        assert stage in ("validation","history")
        model.evaluate("validation" if stage=="validation" else "test",targets=ARMS,score_provider=scores,
                       paired_hypotheses=True,strict=True)


def publish(attempt):
    inputs = [PROJECTION/"complete.json",model.ROSTER/"dates.json",*[model.ROSTER/f"old_s{s}_data.npz" for s in model.SEEDS],
              *[model.PRIOR/f"val_{s}.pt" for s in model.SEEDS],
              *[TEACHERS/f"N473_W32_B100_plain_f10_s{s}.pt" for s in model.SEEDS]]
    deps = [Path(model.__file__),model.PRIOR/"source/rank_risk_parent.py",study.ROOT/"scripts/run_cross_rank_expert.py"]
    products = {"preflight":["ready.json"]}
    for seed in model.SEEDS:
        products[f"train_{seed}"] = [f"trained_{seed}.json",*[f"{a}_{seed}.pt" for a in ARMS]]
    products["validation"] = ["selection.json","validation_metrics.csv","validation_signals.csv","validation_weeks.parquet"]
    products["history"] = ["complete.json"]
    study.publish("basket_likelihood",attempt,Path(__file__),study.ROOT/"docs/research_20261203_basket_likelihood_strict_protocol.md",
                  deps,inputs,products,prerequisite="affine_projection_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish":
            publish(sys.argv[2])
        else:
            run(sys.argv[1])
