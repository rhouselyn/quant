"""Freeze the evening review's raw 580-stock data for the shared market worker."""

from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

from market import CHINA
from review_quotes import review_path


if __name__ == "__main__":
    source = Path(sys.argv[1])
    target = review_path(datetime.now(CHINA))
    if not target.exists():
        columns = ["date", "symbol", "open", "high", "low", "close", "volume"]
        raw = pd.read_parquet(source, columns=columns)
        tail = raw.sort_values(["symbol", "date"]).groupby("symbol").tail(450)
        staged = target.with_suffix(".tmp")
        tail.to_parquet(staged, index=False)
        staged.chmod(0o644)
        staged.replace(target)
        print(f"HBX review input: {tail['symbol'].nunique()} stocks, latest {tail['date'].max()}")
