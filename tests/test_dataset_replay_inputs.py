import pandas as pd

from scripts import build_dataset_replay_inputs as inputs


def test_execution_uses_only_trade_sessions_and_prior_raw_marks():
    days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    quotes = pd.DataFrame(dict(date=days, symbol="600000.SS", open=[10., 90., 11., 100.],
                               close=[10., 90., 11., 100.], volume=[100, 0, 100, 100]))
    cutoff = days[-1]
    tape = inputs.execution_tape(quotes, quotes, days, cutoff)
    assert tape.date.tolist() == [days[0], days[2]]
    assert tape.previous_close.iloc[1] == 10
    assert not tape.can_buy.iloc[1] and tape.can_sell.iloc[1]
    assert tape.open_available_at.iloc[1] == days[2] + pd.Timedelta(hours=18)


def test_prior_venue_eligibility_is_not_broker_inventory():
    days = pd.to_datetime(["2020-03-29", "2020-03-30", "2020-03-31"])
    keys = pd.DataFrame(dict(date=days, symbol="600000.SS"))
    out = inputs.eligibility(keys, {"SH": {days[1]: {"600000"}}})
    assert out.short_ok.tolist() == [False, False, True]
    assert out.eligibility_known.tolist() == [False, False, True]
    assert not out.actual_locate_verified.any()
