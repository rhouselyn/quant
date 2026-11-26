"""Query the repaired status overlay for intervals overlapping [start, end)."""
import argparse
from pathlib import Path
import pandas as pd
from ashare_dataset import load_dataset

p = argparse.ArgumentParser()
p.add_argument('--codes', nargs='+', required=True)
p.add_argument('--start', required=True)
p.add_argument('--end', required=True)
a = p.parse_args()
start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
if start >= end:
    p.error('start must precede end')
frame, meta = load_dataset(Path('data/ashare_v2'), 'security_lifecycle',
                           release='gap_status_overlay_7d43f26bebd820c1', codes=a.codes)
begins = pd.to_datetime(frame.effective_date)
ends = pd.to_datetime(frame.effective_until)
frame = frame.loc[(begins < end) & (ends.isna() | (ends > start))]
print(f"release={meta['release']} intervals={len(frame)}; partial latest-history overlay, absence does not establish tradability")
print(frame.to_string(index=False))

