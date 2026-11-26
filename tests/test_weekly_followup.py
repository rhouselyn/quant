import numpy as np
import pandas as pd
import torch

from scripts.eval_weekly_architecture import attach_short_eligibility, build_proxy_panel, evaluation_dates, replay
from scripts.ensemble_best_window import window_for3
from scripts.prepare_week2_open_labels import build_labels
from scripts.weekly_followup_queue import deps_ready
from scripts.followup_r50 import Ranker, loss_for_week
from scripts.followup_day8 import DailyPatchResidual
from scripts.r1111_common import moving_block_bootstrap
from scripts.weekly_followup_ledger import Ledger
from scripts.followup_one_step_turnover import choose, clone_ledger, fit
from scripts.prepare_dynamic_day8_cache import dynamic_blocks
from quant_mvp.hierarchy import industry_exposure_loss
from quant_mvp.hierarchy_engine import score_eta2_by_industry


def test_short_eligibility_uses_venue_and_prior_snapshot():
    dates = pd.to_datetime(['2020-03-30', '2020-04-03', '2020-04-03'])
    frame = pd.DataFrame({'date': dates, 'symbol': ['600000.SS', '600000.SS', '000001.SZ']})
    snapshot = pd.Timestamp('2020-03-30')
    lists = {'SH': {snapshot: {'600000'}}, 'SZ': {snapshot: {'000001'}}}
    result = attach_short_eligibility(frame, lists)
    assert result.short_ok.tolist() == [False, True, True]
    assert result.symbol.equals(frame.symbol)
    legacy = attach_short_eligibility(frame, lists, legacy_venue=True)
    assert legacy.short_ok.tolist() == [False, False, True]


def test_best_window_keeps_three_epochs_at_both_boundaries():
    assert [window_for3(best, 8) for best in range(1, 9)] == [
        [1, 2, 3], [1, 2, 3], [2, 3, 4], [3, 4, 5],
        [4, 5, 6], [5, 6, 7], [6, 7, 8], [6, 7, 8],
    ]


def test_second_week_uses_market_open_and_masks_missing_stock():
    weeks = pd.to_datetime(['2017-12-29', '2018-01-05', '2018-01-12', '2018-01-19'])
    weekly = pd.DataFrame({'date': weeks, 'symbol': '000001.SZ'})
    daily = pd.DataFrame({'date': pd.to_datetime(['2017-12-25', '2018-01-02', '2018-01-08', '2018-01-15', '2018-01-15']),
                          'symbol': ['000001.SZ'] * 4 + ['000002.SZ'], 'open': [95., 98., 100., 110., 100.]})
    labels = build_labels(weekly, daily)
    assert labels.valid.iloc[0]
    np.testing.assert_allclose(labels.ret.iloc[0], np.log(1.1))
    daily.loc[3, 'open'] = np.nan
    assert not build_labels(weekly, daily).valid.iloc[0]
    daily.loc[3, 'open'] = 110.
    daily['volume'] = [1., 1., 1., 0., 1.]
    assert not build_labels(weekly, daily).valid.iloc[0]


def test_second_week_skips_closed_market_week():
    weeks = pd.date_range('2018-01-05', periods=5, freq='W-FRI')
    weekly = pd.DataFrame({'date': weeks, 'symbol': '000001.SZ'})
    daily = pd.DataFrame({'date': pd.to_datetime(['2018-01-02', '2018-01-15', '2018-01-22', '2018-01-29']),
                          'symbol': '000001.SZ', 'open': [90., 95., 100., 110.]})
    labels = build_labels(weekly, daily).set_index('date')
    assert labels.loc[weeks[0], 'entry_at'] == pd.Timestamp('2018-01-22')
    assert labels.loc[weeks[0], 'exit_at'] == pd.Timestamp('2018-01-29')
    np.testing.assert_allclose(labels.loc[weeks[0], 'ret'], np.log(1.1))


def test_one_step_actions_and_counterfactual_isolation():
    book=Ledger(100000)
    book.shares={f's{i}':1 for i in range(20)}
    book.marks={f's{i}':100 for i in range(30)}
    ranking=[f's{i}' for i in range(10,30)]+[f's{i}' for i in range(10)]
    assert len(set(choose(book,ranking,'0'))-set(book.shares))==0
    assert len(set(choose(book,ranking,'2'))-set(book.shares))==2
    assert len(set(choose(book,ranking,'4'))-set(book.shares))==4
    clone=clone_ledger(book);clone.shares['s0']=99;clone.events.append('test')
    assert book.shares['s0']==1 and not book.events


def test_one_step_fit_excludes_immature_targets():
    cutoff=pd.Timestamp('2020-07-01')
    rows=[dict(date=cutoff-pd.Timedelta(days=14+i),exit=cutoff-pd.Timedelta(days=1+i),
               x=np.full(2,i,dtype=float),y=np.full(2,i,dtype=float)) for i in range(21)]
    expected=fit(rows,cutoff)
    rows.append(dict(date=cutoff-pd.Timedelta(days=1),exit=cutoff,
                     x=np.full(2,999.),y=np.full(2,999.)))
    actual=fit(rows,cutoff)
    for a,b in zip(expected[:3],actual[:3]):np.testing.assert_allclose(a,b)


def test_dynamic_blocks_preserve_observed_causal_order():
    x=np.zeros((1,5,8,5,6),dtype=np.float32)
    mask=np.zeros((1,5,8,5),dtype=bool)
    counts=[0,3,8,9,40]
    for stock,n in enumerate(counts):
        positions=np.arange(n) if n==40 else np.arange(n)*2
        x[0,stock].reshape(40,6)[positions,5]=positions+1
        mask[0,stock].reshape(40)[positions]=True
    blocks,valid=dynamic_blocks(x,mask,np.zeros(6),np.ones(6))
    repeated,repeat_mask=dynamic_blocks(x,mask,np.zeros(6),np.ones(6))
    np.testing.assert_array_equal(blocks,repeated);np.testing.assert_array_equal(valid,repeat_mask)
    for stock,n in enumerate(counts):
        observed=x[0,stock].reshape(40,6)[mask[0,stock].reshape(40),5]
        np.testing.assert_array_equal(blocks[0,stock,:,:,5][valid[0,stock]],observed)
        assert int(valid[0,stock].sum())==n
        assert (valid[0,stock].sum(axis=1)<=8).all()
        assert int(valid[0,stock].any(axis=1).sum())==min(8,n)


def test_queue_waits_for_successful_dependencies(tmp_path):
    state = tmp_path / 'queue' / 'state'
    state.mkdir(parents=True)
    job = {'needs_states': ['first']}
    assert not deps_ready(tmp_path, job)
    (state / 'first.json').write_text('{"state": "running"}')
    assert not deps_ready(tmp_path, job)
    (state / 'first.json').write_text('{"state": "done"}')
    assert deps_ready(tmp_path, job)


def test_candidate_head_starts_at_original_scores_and_learns():
    features = torch.randn(100, 129)
    target = torch.linspace(-.05, .05, 100)
    model = Ranker(mlp=True)
    scores = model(features)
    torch.testing.assert_close(scores, features[:, -1], rtol=0, atol=0)
    loss = loss_for_week(scores, target, torch.ones(100, dtype=torch.bool))
    loss.backward()
    assert model.delta[-1].weight.grad.abs().sum() > 0
    assert loss_for_week(scores, target, torch.zeros(100, dtype=torch.bool)) is None


def test_closed_market_week_preserves_the_next_open(tmp_path):
    dates = pd.to_datetime(['2020-01-03', '2020-01-10', '2020-01-17',
                            '2020-01-24', '2020-01-31'])
    frame = pd.DataFrame({'date': dates, 'symbol': '000001.SZ',
                          'open': [100., 110., np.nan, 121., 133.1],
                          'close': [105., 110., np.nan, 121., 133.1],
                          'amount': 1., 'observed': [True, True, False, True, True]})
    frame.to_parquet(tmp_path / 'weekly.parquet', index=False)
    panel = build_proxy_panel(frame).set_index('date')
    assert panel.loc[dates[0], 'entry_week'] == dates[1]
    assert panel.loc[dates[0], 'exit_week'] == dates[3]
    np.testing.assert_allclose(panel.loc[dates[0], 'long_r'], .1)
    sessions = pd.DataFrame({'week': dates, 'symbol': '000001.SZ',
                             'market_date': dates-pd.Timedelta(days=4),
                             'on_first_session': [True, False, False, True, True]})
    session_panel = build_proxy_panel(frame, session_data=sessions).set_index('date')
    assert not session_panel.loc[dates[0], 'long_entry']
    calendar = evaluation_dates(tmp_path)
    day = calendar[calendar.anchor.eq('2020-01-03')].iloc[0]
    assert day.exit_week == '2020-01-24'


def test_day8_masks_padding_and_opens_gradient_path():
    torch.manual_seed(42)
    model = DailyPatchResidual()
    x = torch.randn(1, 3, 8, 5, 6)
    valid = torch.rand(1, 3, 8, 5) > .5
    valid[:, 0] = False
    zero = model(x, valid)
    assert torch.count_nonzero(zero) == 0
    zero.sum().backward()
    assert model.proj.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.proj.weight.normal_(0, .1)
        clean = model(x, valid)
        masked = model(x.masked_fill(~valid[..., None], float('nan')), valid)
        torch.testing.assert_close(clean, masked, rtol=0, atol=0)
        assert torch.count_nonzero(clean[:, 0]) == 0


def test_dynamic_day8_last_valid_chunk_changes_output():
    torch.manual_seed(17)
    model=DailyPatchResidual().eval()
    with torch.no_grad():
        model.proj.weight.normal_(0,.1)
        x=torch.randn(1,1,8,8,6);valid=torch.zeros(1,1,8,8,dtype=torch.bool)
        valid[:,:,0,:3]=True;valid[:,:,1,:2]=True
        original=model(x,valid)
        changed=x.clone();changed[:,:,1,1,:]+=2.
        assert not torch.allclose(original,model(changed,valid),rtol=1e-6,atol=1e-6)
        changed=x.clone();changed[~valid]=1e5
        torch.testing.assert_close(original,model(changed,valid),rtol=0,atol=0)


def test_block_bootstrap_does_not_cross_time_gaps():
    dates = pd.to_datetime(['2020-01-03','2020-01-10','2020-02-07','2020-02-14',
                            '2020-03-06','2020-03-13','2020-04-03','2020-04-10'])
    result = moving_block_bootstrap(np.arange(8), blocks=(4,), reps=10, dates=dates)
    assert result['L4']['note'] == 'no contiguous blocks'


def test_ledger_carries_blocked_exit_and_accounts_fees():
    ledger = Ledger(1000, fee_bps=10, annual_borrow=0)
    ledger.marks = {'A': 10., 'B': 10.}
    ledger.set_targets({'A': .5})
    ledger.step('d1', {'A': {'open':10., 'mark':10., 'can_buy':True}}, calendar_days=0)
    assert ledger.shares['A'] == 50
    np.testing.assert_allclose(ledger.nav(), 999.5)
    ledger.set_targets({'B': .5})
    result = ledger.step('d2', {'A': {'open':10., 'mark':10., 'can_sell':False},
                                'B': {'open':10., 'mark':10., 'can_buy':True}}, calendar_days=0)
    assert ledger.shares['A'] == 50 and result['pending']['A'] == -50
    assert ledger.events[-2]['reason'] == 'unavailable'
    ledger.step('d3', {'A': {'open':10., 'mark':10., 'can_sell':True},
                       'B': {'open':10., 'mark':10., 'can_buy':True}}, calendar_days=0)
    assert ledger.shares.get('A', 0) == 0
    assert ledger.cash >= 0


def test_ledger_short_proceeds_are_restricted():
    ledger = Ledger(1000, fee_bps=0, annual_borrow=0)
    ledger.marks = {'A':10., 'B':10.}
    ledger.set_targets({'A':-.5, 'B':.5})
    ledger.step('d1', {'A':{'open':10.,'mark':10.,'can_sell':True,'borrow_available':50},
                       'B':{'open':10.,'mark':10.,'can_buy':True}}, calendar_days=0)
    assert ledger.shares == {'A':-50, 'B':50}
    assert ledger.cash == 1000 and ledger.restricted_cash() == 500
    assert ledger.nav() == 1000


def test_proxy_borrow_uses_elapsed_days():
    day = pd.Timestamp('2020-01-03')
    frame = pd.DataFrame([dict(date=day, symbol='000001.SZ', score_long=0.,
        score_short=0., amount=1., short_ok=True, short_entry=True, short_r=0.,
        short_close=False, exit_week=pd.Timestamp('2020-01-24'), borrow_days=14.)])
    weekly, _ = replay(frame, pd.DatetimeIndex([day]), (0,1,0.,1.),
                       cost_bps=0., borrow_ann=.365)
    np.testing.assert_allclose(weekly.borrow_cost.iloc[0], .014)


def test_proxy_variable_allocation_prices_the_same_baskets():
    days = pd.DatetimeIndex(['2020-01-03', '2020-01-10'])
    frame = pd.DataFrame([dict(date=day, symbol=symbol, score_long=score, score_short=score,
        amount=amount, short_ok=True, long_entry=True, short_entry=True, long_r=0., short_r=0.,
        long_close=False, short_close=False, exit_week=day+pd.Timedelta(days=14), borrow_days=7.)
        for day in days for symbol, score, amount in [('A', 1., 1.), ('B', -1., 2.)]])
    weekly, events = replay(frame, days, (1, 1, .5, .5), cost_bps=10., borrow_ann=0.,
                            long_share_by_date=pd.Series([.4, .7], index=days))
    assert events.symbol.tolist() == ['A', 'B', 'A', 'B']
    np.testing.assert_allclose(weekly.long_w, [.4, .7])
    np.testing.assert_allclose(weekly.short_w, [.6, .3])
    np.testing.assert_allclose(weekly.turnover, [1., .6 + .2 * .001 / .999])
    np.testing.assert_allclose(weekly.net, -weekly.turnover * .001)


def test_industry_exposure_loss_accepts_date_stock_grid():
    score = torch.tensor([[1., 2., 3., 4.], [2., 1., 4., 3.]], requires_grad=True)
    groups = torch.tensor([0,0,1,1])[None].expand(2,-1)
    loss = industry_exposure_loss(score, groups, torch.ones_like(score,dtype=torch.bool), industries=2)
    loss.backward()
    assert torch.isfinite(loss) and score.grad is not None


def test_score_eta_skips_empty_market_week_without_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert score_eta2_by_industry(np.zeros((1,3)), np.zeros((1,3),dtype=bool),
                                      np.array([0,0,1])) == (None,None)
