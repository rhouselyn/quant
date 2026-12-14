import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd


def test_legacy_replay_import_does_not_hide_cuda_from_encoder():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop('CUDA_VISIBLE_DEVICES', None)
    code = "import sys,os; sys.path.insert(0,'scripts'); import run_pretrained_old_bce128; assert 'CUDA_VISIBLE_DEVICES' not in os.environ"
    subprocess.run([sys.executable, '-c', code], cwd=root, env=env, check=True, timeout=60)


def test_leg_attribution_keeps_exit_cost_on_previous_leg():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_pretrained_old_bce128 import append_leg_returns
    days = pd.date_range('2020-01-03', periods=2, freq='7D')
    first_net = .1-.001
    previous_long = 1.1/(1+first_net)
    next_net = -.05-(previous_long+1)*.001-.002
    weekly = pd.DataFrame(dict(date=days, net=[first_net, next_net], borrow_cost=[0., .002]))
    events = pd.DataFrame(dict(date=days, side=[1, -1], symbol=['A', 'B'], filled=[1., 1.], asset_r=[.1, .05]))
    result = append_leg_returns(weekly, events, 10)
    np.testing.assert_allclose(result.long_net, [first_net, -previous_long*.001], atol=1e-12)
    np.testing.assert_allclose(result.short_net, [0., -.053], atol=1e-12)
