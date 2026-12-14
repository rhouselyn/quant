from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_paired_dates as study


def test_compare_matched_means_without_increasing_week_count():
    m = {}
    for il,l in enumerate(study.LOSSES):
        for ist,s in enumerate(study.SLOTS):
            for ig,g in enumerate(study.GROUPS):
                m[l,s,g] = (np.arange(study.N)[:,None]+np.arange(10)[None,:]+il+2*ist+4*ig)*.0001
    frame = study.contrasts(m)
    assert frame.shape==(10,8)
    np.testing.assert_allclose(frame.sub_selected,1.)
    np.testing.assert_allclose(frame.pick_BCE,-2.)
    np.testing.assert_allclose(frame.ROOT_last,-4.)


def test_resampling_preserves_matched_fees_and_calendar():
    gen = np.random.default_rng(42)
    arr = gen.normal(size=(153,8))
    arr[:,0] = 0.
    days = pd.date_range('2018-01-05',periods=153,freq='W-FRI')
    frame = pd.concat([pd.DataFrame(arr,columns=list('abcdefgh')).assign(date=days,fee=fee)
                       for fee in (10,30)],ignore_index=True)
    result = study.paired_bands(frame,153,8)
    assert result.constant.sum()==2
    a,b = [v.drop(columns='fee').reset_index(drop=True) for _,v in result.groupby('fee')]
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    np.testing.assert_array_equal(a[a.key.eq('a')].all_lower,0.)
    assert (a.all_upper>=a.point).all() and (a.all_lower<=a.point).all()
