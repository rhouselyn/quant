"""Export only the locked R32 matrices; compare independent inference and all weekly fields."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from predict_rank_reduced import predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/rank_reduced_heads_v1/a001"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    baseline = read(ROOT/"docs/evidence/20261123_combination_baseline/manifest.json")
    for name,h in baseline["files"].items():
        assert sha(ROOT/name)==h, name
    final = read(OUT/"complete.json")
    assert "R32" in final["accepted"] and sha(OUT/"fit.json")==final["fit"]
    fitted = read(OUT/"fit.json")["R32"]
    arrays = {f"s{seed}_{k}":np.array(v,dtype=np.float64) for seed,row in fitted.items() for k,v in row.items()}
    for seed in (42,43,44):
        assert arrays[f"s{seed}_hidden"].shape==(32,32) and arrays[f"s{seed}_coef"].shape==(65,32)
    path = OUT/"R32.npz"
    if not path.exists():
        temp = OUT/"R32.tmp.npz"
        np.savez_compressed(temp,**arrays)
        temp.replace(path)
    evidence = {}
    reference = pd.read_parquet(ROOT/"outputs/p6_linear_frozen_bce_v1/weekly.parquet")
    reference = reference[(reference.arm=="P6_MUON_SQRELU_linear") & (reference["mode"]=="frozen_bce")]
    columns = ["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]
    with np.load(path,allow_pickle=False) as weights:
        assert set(weights.files)==set(arrays)
        for k in arrays:
            np.testing.assert_array_equal(arrays[k],weights[k])
        for phase in ("validation","test"):
            inputs = []
            for seed in (42,43,44):
                if phase=="validation":
                    raw = torch.load(ROOT/f"outputs/direction_head_v1/a001/val_{seed}.pt",weights_only=True).numpy()
                else:
                    with np.load(ROOT/f"outputs/bce_old_roster_vectors_v1/old_s{seed}_data.npz") as archive:
                        raw = archive["hx"]
                assert np.all(raw[:,:40,-1]==1.) and np.all(raw[:,40:,-1]==-1.)
                inputs.append(np.stack([a.mean(1,dtype=float) for a in (raw[:,:40,:128],raw[:,40:,:128])],axis=1))
            logits = predict(weights,np.stack(inputs,axis=1))
            signals = pd.read_csv(OUT/f"{phase}_signals.csv").dropna()
            np.testing.assert_allclose(logits,signals.R32,rtol=0,atol=1e-12)
            np.testing.assert_array_equal(logits>0,signals.BASE.gt(0))
            ledger = pd.read_parquet(OUT/f"{phase}_weeks.parquet")
            def ordered(arm):
                return ledger[ledger.arm==arm].set_index(["fee","date"]).sort_index()[columns]
            base,student = ordered("BASE"),ordered("R32")
            pd.testing.assert_frame_equal(base,student,check_exact=True)
            if phase=="test":
                ref = reference.rename(columns={"trade_bps":"fee"}).set_index(["fee","date"]).sort_index()[columns]
                pd.testing.assert_frame_equal(student,ref,check_exact=True)
            evidence[phase] = dict(scored=len(logits), decision_weeks=int(len(base)/2), ledger_fields_equal=columns,
                                   max_abs_logit_reproduction=float(np.max(abs(logits-signals.R32))))
    receipt = dict(parts=3, baseline_manifest_files=len(baseline["files"]), parameters=sum(a.size for a in arrays.values()),
                   checkpoint_sha256=sha(path), reader_sha256=sha(ROOT/"scripts/predict_rank_reduced.py"), phases=evidence)
    tmp = OUT/"candidate_receipt.tmp"
    tmp.write_text(json.dumps(receipt,indent=2),encoding="utf8")
    tmp.replace(OUT/"candidate_receipt.json")
    print(receipt)


if __name__=="__main__":
    main()
