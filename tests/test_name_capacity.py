from pathlib import Path
import sys

import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import name_capacity as m


def test_two_masks_are_complements_and_use_the_same_boundary():
    dates = pd.date_range('2024-01-01',periods=25)
    symbols = [f'{j:02}' for j in range(11)]
    amount = pd.DataFrame(3.,index=dates,columns=symbols)
    close = amount.copy()
    amount.loc[:, '10'] = 100.
    d = dates[20]
    a = m.screen(d, symbols[:10], symbols[1:], amount, close)
    amount.iloc[21:] = -1.
    close.iloc[21:] = -123.
    b = m.screen(d, symbols[:10][::-1], symbols[1:], amount, close)
    assert a == b
    assert a[-1]['LIQUID'] and a[-1]['HOT']
    assert a[4]['LIQUID'] and a[5]['THIN']
    assert all(r['COOL'] != r['HOT'] and r['LIQUID'] != r['THIN'] for r in a)
    close.iloc[0,0] = np.nan
    with pytest.raises(ValueError, match='missing price'):
        m.screen(d, symbols[:10], symbols[1:], amount, close)


@pytest.mark.parametrize('buy', [0., .2, .65, 1.])
@pytest.mark.parametrize('allow', [[True, True], [False, False], [False, True]])
def test_amount_and_non_reversal(buy, allow):
    x = pd.DataFrame([dict(date=0,arm='A',side=k,symbol=s,target=w)
                     for s,k,w in [('a',1,buy), ('a',-1,(1.-buy)*.4), ('b',-1,(1.-buy)*.6)] if w])
    y = pd.DataFrame(dict(date=0,symbol=['a','b'],LIQUID=allow))
    p,q,_ = m.shorten(x,y,'LIQUID')
    fraction = .4*allow[0]+.6*allow[1]
    short = fraction*(1.-buy)
    long = buy-(1.-buy-short) if buy>=.5 else buy*fraction
    for frame in (p,q):
        assert frame[frame.side==1].target.sum() == pytest.approx(long)
        assert frame[frame.side==-1].target.sum() == pytest.approx(short)
    if buy<1.:
        assert p.loc[(p.side==-1)&(p.symbol=='a'),'target'].item()==pytest.approx(.4*(1.-buy)*allow[0])
        with pytest.raises(ValueError, match='missing locate'):
            m.shorten(x,y.iloc[:1],'LIQUID')
