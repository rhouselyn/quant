"""Train the two Monday-anchor arms and compare against the Friday baseline.

Arms share the Friday lambda1 hyperparameters (seed 42, 15 epochs, frozen
relation gates, eta-squared penalty 1.0) and differ only in cache anchor and
feature set:

- mon_base: Monday bars, the standard 24 weekly-bar features;
- mon_path: Monday bars, those 24 plus d_on/d_in/dfront daily-path features.

The existing Friday run ``real_hierarchical_580_h5_15ep_gatefrozen0_lambda1``
is included in the final table read-only.  Validation decides nothing here -
both arms are registered comparisons, and the test split is read after both
trainings finish, same as run_hierarchy_comparison.  Single seed per arm.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train, evaluate, write_json

ARMS = [('mon_base', 'hierarchical_580_mon_base'),
        ('mon_path', 'hierarchical_580_mon_path')]
FRI_RUN = 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1'


def metrics_row(out: Path, method: str, result: dict) -> dict:
    long_only = result.get('long_only', {})
    net = long_only.get('net', {})
    curve = Path(out) / 'long_only_curve.csv'
    weekly_bps = float('nan')
    if curve.exists():
        eq = pd.read_csv(curve)['long_net_equity'].to_numpy(float)
        weekly_bps = float(np.diff(np.log(eq)).mean() * 1e4)
    return dict(method=method, run=Path(out).name, best_epoch=result.get('best_epoch'),
                rank_ic=result.get('rank_ic_mean'), net_weekly_bps=weekly_bps,
                net_ann_ret=net.get('annualized_return'), net_sharpe=net.get('sharpe'),
                net_max_dd=net.get('max_drawdown'),
                turnover=long_only.get('mean_turnover'), periods=long_only.get('periods'))


def main():
    root = Path('outputs/hierarchical_580_mon_comparison')
    root.mkdir(exist_ok=True)
    rows = []
    for key, cfg_name in ARMS:
        cfg = yaml.safe_load(Path(f'configs/{cfg_name}.yaml').read_text())
        out = Path(f'outputs/real_{cfg_name}_15ep')
        write_json(root / 'progress.json', dict(status='training', current=key, completed=rows))
        if out.exists():
            old_cfg = yaml.safe_load((out / 'config.yaml').read_text())
            if cfg != old_cfg:
                raise ValueError(f'Config differs from existing run {out}')
            result = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
            if result.get('status') != 'complete':
                raise RuntimeError(f'Incomplete run requires explicit recovery: {out}')
        else:
            trained = train(cfg, out, defer_test=True)
            result = evaluate(out)
            result['best_epoch'] = trained.get('best_epoch')
        rows.append(metrics_row(out, key, result))
        pd.DataFrame(rows).to_csv(root / 'validation_comparison.csv', index=False)
    fri = Path(f'outputs/{FRI_RUN}')
    if fri.exists():
        rows.insert(0, metrics_row(fri, 'fri_baseline',
                                   json.loads((fri / 'metrics.json').read_text(encoding='utf-8'))))
    table = pd.DataFrame(rows)
    table.to_csv(root / 'comparison.csv', index=False)
    write_json(root / 'comparison.json', dict(
        rows=rows,
        note='Monday anchor arms vs existing Friday lambda1 baseline. Same seed/hyperparameters; '
             'mon_base isolates the anchor, mon_path adds d_on/d_in/dfront. Single seed each; '
             'differences within one-head noise (~33 bps/week two-arm threshold) are not interpretable.'))
    curves = []
    for row in rows:
        curve = pd.read_csv(Path('outputs') / row['run'] / 'long_only_curve.csv')
        curves.append(curve[['date', 'long_net_equity']].rename(columns={'long_net_equity': row['method']}))
    combined = curves[0]
    for curve in curves[1:]:
        combined = combined.merge(curve, on='date', how='outer').sort_values('date')
    combined.to_csv(root / 'curves.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
