import pandas as pd
import pytest

from quant_mvp.dataset_ledger import replay


def _quotes(days, prices=10., **settings):
    if isinstance(prices, (int, float)):
        prices = [prices] * len(days)
    return pd.DataFrame([dict(date=d, symbol="A", open=p, close=p, can_buy=True,
                              can_sell=True, lot=1, borrow_available=1000, **settings)
                         for d, p in zip(days, prices)])


def _targets(days, weights):
    return pd.DataFrame(dict(date=days, symbol="A", weight=weights))


def test_weekend_borrow_is_charged_to_the_old_short():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-09", "2026-01-12", "2026-01-19"])
    result = replay(days, _quotes(days), _targets(days[[0, 2]], [-.5, 0.]),
                    capital=1000, annual_borrow=.365, fee_bps=0, short_margin=0)
    week = result["weekly"]
    assert week.borrow_fee.tolist() == pytest.approx([3.5, 0])
    assert week.short_pnl.tolist() == pytest.approx([-3.5, 0])
    assert week.net.tolist() == pytest.approx([-.0035, 0])
    assert result["daily_nav"].borrow_fee.iloc[0] == 0
    assert result["trade_events"].filled.tolist() == [-50, 50]


def test_blocked_exit_is_carried_and_marked_at_next_available_open():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-09", "2026-01-12", "2026-01-13", "2026-01-19"])
    quotes = _quotes(days, [10, 10, 10, 9, 8, 8])
    quotes.loc[quotes.date.eq(days[3]), "can_sell"] = False
    result = replay(days, quotes, _targets(days[[0, 2]], [.5, 0.]),
                    capital=1000, fee_bps=0)
    pending = result["positions"].set_index("trade_date").loc[days[3]]
    assert pending.shares == 50 and pending.pending == -50
    trades = result["trade_events"]
    assert trades.filled.tolist() == [50, 0, -50]
    assert trades.price.tolist() == [10, 9, 8]
    assert result["weekly"].long_pnl.tolist() == pytest.approx([-50, -50])


@pytest.mark.parametrize("weight", [.5, -.5])
def test_dividend_receivable_and_split_conserve_wealth(weight):
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-12"])
    events = pd.DataFrame([
        dict(date=days[2], symbol="A", kind="split", ratio=2, event_id="1"),
        dict(date=days[3], symbol="A", kind="cash", cash_per_share=1, pay_at=days[4], event_id="2"),
    ])
    result = replay(days, _quotes(days, [10, 10, 5, 4, 4, 4]), _targets(days[:1], [weight]),
                    actions=events, capital=1000, fee_bps=0, annual_borrow=0, short_margin=0)
    book = result["daily_nav"]
    assert book.nav.tolist() == pytest.approx([1000] * len(book))
    assert book.receivables.tolist() == [0, 0, weight * 200, 0, 0]
    assert result["positions"].shares.tolist() == [weight * 100] + [weight * 200] * 4


def test_unknown_delisting_remains_unresolved_instead_of_creating_zero_return():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-12"])
    action = pd.DataFrame([dict(date=days[2], symbol="A", kind="delist", terminal_price=float("nan"), event_id="1")])
    kwargs = dict(actions=action, capital=1000, fee_bps=0)
    result = replay(days, _quotes(days[:2]), _targets(days[:1], [.5]), **kwargs)
    assert result["quality"]["unresolved_symbols"] == ["A"]
    assert result["weekly"].valuation_ok.tolist() == [False]
    assert pd.isna(result["weekly"].label_available_at.iloc[0])
    assert result["positions"].shares.iloc[-1] == 50
    action["terminal_price"] = 0.
    result = replay(days, _quotes(days[:2]), _targets(days[:1], [.5]), **kwargs)
    assert result["weekly"].net.tolist() == [-.5]
    assert result["weekly"].valuation_ok.tolist() == [True]


def test_next_session_price_does_not_change_requested_shares():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-12"])
    targets = _targets(days[:1], [.5])
    for next_open in (10., 12.):
        book = replay(days, _quotes(days, [10, next_open, 10]), targets, capital=1000)
        assert book["trade_events"].requested.iloc[0] == 50


def test_market_data_availability_delays_weekly_label_maturity():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-12"])
    quotes = _quotes(days)
    quotes["open_available_at"] = quotes.date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=18)
    book = replay(days, quotes, _targets(days[:1], [.5]), capital=1000)
    assert book["weekly"].label_available_at.iloc[0] == days[-1] + pd.Timedelta(hours=18)


def test_zero_borrow_cannot_create_a_short():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-12"])
    q = _quotes(days)
    q["borrow_available"] = 0
    book = replay(days, q, _targets(days[:1], [-.5]), capital=1000)
    assert book["trade_events"].filled.eq(0).all()
    assert book["daily_nav"].short_liability.eq(0).all()


def test_late_actions_do_not_change_past_fills_and_repeated_events_fail():
    days = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-12"])
    targets = _targets(days[:1], [.5])
    q = _quotes(days)
    event = pd.DataFrame([dict(date=days[2], symbol="A", kind="split", ratio=2, event_id="1")])
    a = replay(days, q, targets, capital=1000)
    b = replay(days, q, targets, capital=1000, actions=event)
    assert a["trade_events"].filled.iloc[0] == b["trade_events"].filled.iloc[0] == 50
    with pytest.raises(ValueError, match="action IDs"):
        replay(days, q, targets, capital=1000, actions=pd.concat([event, event]))
