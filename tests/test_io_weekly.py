from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from io_weekly_data import convex_prices, implied, normalized_call
from run_io_weekly import calendar, cash_flow


def test_black76_inverts_known_prices():
    strikes = np.array([.95, 1., 1.05])
    years = 30 / 365
    calls = normalized_call(strikes, .25 * np.sqrt(years))
    np.testing.assert_allclose(implied(calls, strikes, years), .25, atol=1e-7)
    assert np.isnan(implied(np.array([.01]), np.array([.95]), years)[0])


def test_smile_repair_is_convex():
    strikes = np.array([.95, 1., 1.05, 1.10])
    quotes = np.array([.09, .065, .031, .02])
    fixed = convex_prices(strikes, quotes)
    assert (np.diff(fixed) < 0).all()
    assert (np.diff(np.diff(fixed) / np.diff(strikes)) >= -1e-12).all()
    assert (fixed <= quotes + 1e-12).all()


def test_round_trip_charges_all_four_leg_executions():
    signs = np.array([1, -1])
    entry = cash_flow(np.array([100., 35.]), signs, True, 15., 1)
    exit_ = cash_flow(np.array([107., 25.]), signs, False, 15., 1)
    assert np.isclose(entry + exit_, 1700 - 4 * 35)


def test_holiday_schedule_and_label_maturity():
    days = pd.to_datetime(["2022-12-16", "2022-12-23", "2022-12-30", "2023-01-03",
                           "2023-01-06", "2023-01-09", "2023-01-16"])
    weeks = calendar(days)
    assert weeks.loc[0, "exit"] == pd.Timestamp("2022-12-30") and weeks.loc[0, "mature"]
    assert weeks.loc[1, "exit"] == pd.Timestamp("2023-01-03") and not weeks.loc[1, "mature"]
