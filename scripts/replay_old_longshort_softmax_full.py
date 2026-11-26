"""Select a 0–100% softmax temperature under a validation drawdown target."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_dataset_experiments import publish
from replay_old_longshort_softmax_temperature import ROOT, evaluate, legacy_inputs


def main(out):
    previous = ROOT/"outputs/old_longshort_softmax_lower_v1/report/selection.json"
    low = json.loads(previous.read_text(encoding="utf-8"))["chosen_temperature"]
    temperatures = sorted(set(np.geomspace(1e-5,2,121))|{.005,low})
    assert len({f"{t:g}" for t in temperatures})==len(temperatures)
    data,dates,baskets,*_ = legacy_inputs()

    def save(stage):
        val,val_pairs,val_weeks = evaluate("val",temperatures,data,dates,baskets,full_range=True)
        grid = pd.DataFrame(val)
        means = grid.pivot(index="arm",columns="trade_bps",values="mean_bps")
        drawdowns = grid.pivot(index="arm",columns="trade_bps",values="max_drawdown")
        improvements = drawdowns.loc["full_switch"]-drawdowns
        targets = pd.DataFrame([
            dict(temperature=t,arm=f"softmax_{t:g}",objective=means.loc[f"softmax_{t:g}"].mean(),
                 improvement_10=improvements.loc[f"softmax_{t:g}",10],
                 improvement_30=improvements.loc[f"softmax_{t:g}",30])
            for t in temperatures])
        min_improvement = targets[["improvement_10","improvement_30"]].min(axis=1)
        targets["passes_one_point"] = min_improvement.ge(.01)
        eligible = targets.loc[targets.passes_one_point]
        criterion = "at_least_one_percentage_point_each"
        if eligible.empty:
            eligible = targets.loc[min_improvement.gt(1e-10)]
            criterion = "strict_improvement_each"
        if eligible.empty:
            chosen = ()
            locked_value = 0.
            criterion = "full_switch"
        else:
            locked_value = float(eligible.loc[
                eligible.objective.ge(eligible.objective.max()-1e-8),"temperature"].max())
            chosen = (locked_value,)
        lock = dict(chosen_temperature=locked_value,criterion=criterion,
                    candidates=len(temperatures),one_point_feasible=int(targets.passes_one_point.sum()))
        (stage/"selection.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8")
        targets.to_csv(stage/"validation_grid.csv",index=False)
        print(json.dumps(lock),flush=True)
        hist,hist_pairs,hist_weeks = evaluate("test",chosen,data,dates,baskets,full_range=True)
        pd.DataFrame(val+hist).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(val_pairs+hist_pairs).to_csv(stage/"paired.csv",index=False)
        weeks = pd.concat(val_weeks+hist_weeks,ignore_index=True)
        assert len(weeks)==133*2*(1+len(temperatures))+283*2*(1+len(chosen))
        assert not weeks.duplicated(["split","date","trade_bps","arm"]).any()
        weeks.to_parquet(stage/"weekly.parquet",index=False)
        print("locked historical replay verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
