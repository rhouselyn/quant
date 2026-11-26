"""Incremental IC probe: do akshare fundamentals / fund-flow features carry
information beyond the 8 weekly-bar base features?

Methodology mirrors scripts/daily_feature_incremental_probe.py:
- Friday-close cross-sections, target = clipped 5-day forward log return (hfq).
- New features are rank-z'ed per cross-section, then both target and feature
  are residualised on the 8 base weekly features (Frisch-Waugh); the corr of
  the residuals is the incremental IC.
- Non-overlapping Fridays -> Newey-West t (lag 5).  Split-half at 2020-01-01.

Point-in-time: a fundamentals row becomes available at its announcement date
(ann_date from eastmoney); fallback report_date + 90 days when missing.
EP/BP value factors = (eps, bps) / unadjusted Friday close.

Fund-flow features exist only for the last ~120 trading days (eastmoney free
history), so their IC table covers a much shorter window.

Run:  python scripts/fundflow_incremental_probe.py
"""
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HFQ = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
RAW = ROOT / "data/akshare_580_daily/daily_raw/daily.parquet"
YJBB = ROOT / "data/akshare_580_daily/fin_indicators/yjbb_raw.parquet"
ZCFZ = ROOT / "data/akshare_580_daily/fin_indicators/zcfz_raw.parquet"
FLOW = ROOT / "data/akshare_580_daily/fund_flow/flow.parquet"
IND_MAP = ROOT / "data/sw_file_candidates.csv"  # 股票代码,计入日期,行业代码 (SW level-1 = first 2 digits)
NW_LAG = 5
MIN_CS = 200
SPLIT = pd.Timestamp("2020-01-01")

BASE = ["w_ret1", "w_ret4", "w_ret12", "wvol20", "whl20", "hl_w", "oc_w", "cp_w"]
# (column, name) fundamentals features built per Friday from the PIT row
FIN_FEATURES = {
    "roe": "fin_roe",
    "gpm": "fin_gpm",
    "rev_yoy": "fin_revgr",
    "np_yoy": "fin_npgr",
    "ocfps": "fin_ocfps",
    "debt_ratio": "fin_debt",
    "eps": "fin_ep",   # eps / unadjusted close
    "bps": "fin_bp",   # bps / unadjusted close
}
EPS_COLS = ["fin_ep", "fin_bp"]
FLOW_FEATURES = {  # weekly mean of daily net-inflow pct columns
    "主力净流入-净占比": "fl_main",
    "超大单净流入-净占比": "fl_xl",
    "大单净流入-净占比": "fl_l",
    "中单净流入-净占比": "fl_m",
}


def rank_z(a):
    r = pd.DataFrame(a).rank().to_numpy(float)
    return (r - r.mean(0)) / (r.std(0) + 1e-12)


def nw_t(x):
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    if n < 10:
        return np.nan, np.nan, n
    mu = x.mean()
    e = x - mu
    s = (e @ e) / n
    lag = min(NW_LAG, n - 1)
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return mu, mu / np.sqrt(s / n), n


def build_base_panel() -> pd.DataFrame:
    """Per-Friday base features + target; keeps unadjusted close for EP/BP."""
    hfq = pd.read_parquet(HFQ)
    raw = pd.read_parquet(RAW, columns=["date", "symbol", "close", "volume", "amount", "turnover"])
    raw = raw.rename(columns={"close": "close_raw"})
    df = hfq.merge(raw, on=["date", "symbol"], how="left")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    frames = []
    for sym, g in df.groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        if len(g) < 200:
            continue
        dates = pd.DatetimeIndex(g["date"])
        c = g["close"].to_numpy(float)
        o = g["open"].to_numpy(float)
        h = g["high"].to_numpy(float)
        l = g["low"].to_numpy(float)
        craw = g["close_raw"].to_numpy(float)
        logc = np.log(np.clip(c, 1e-6, None))
        logo = np.log(np.clip(o, 1e-6, None))
        logh = np.log(np.clip(h, 1e-6, None))
        logl = np.log(np.clip(l, 1e-6, None))
        r = np.diff(logc, prepend=np.nan)
        is_fri = np.asarray(dates.weekday == 4)
        rows, idx = [], []
        for i in range(130, len(g) - 5):
            if not is_fri[i]:
                continue
            wk = r[i - 4:i + 1]
            if not np.isfinite(wk).all():
                continue
            fwd = logc[i + 5] - logc[i]
            if not np.isfinite(fwd):
                continue
            hi_w, lo_w = h[i - 4:i + 1].max(), l[i - 4:i + 1].min()
            rows.append({
                "w_ret1": logc[i] - logc[i - 5],
                "w_ret4": logc[i] - logc[i - 20],
                "w_ret12": logc[i] - logc[i - 60],
                "hl_w": logh[i - 4:i + 1].max() - logl[i - 4:i + 1].min(),
                "oc_w": logc[i] - logo[i - 4],
                "cp_w": (c[i] - lo_w) / max(hi_w - lo_w, 1e-9),
                "close_raw": craw[i],
                "target": float(np.clip(fwd, -0.25, 0.25)),
            })
            idx.append(dates[i])
        if not rows:
            continue
        out = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
        out["wvol20"] = out["w_ret1"].rolling(20, min_periods=16).std()
        out["whl20"] = out["hl_w"].rolling(20, min_periods=16).mean()
        out["symbol"] = sym
        frames.append(out)
    panel = pd.concat(frames)
    panel = panel.reset_index().rename(columns={"index": "date"}).set_index(["date", "symbol"])
    return panel


def build_fin_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """PIT fundamentals per (Friday, symbol) + EP/BP value factors."""
    yj = pd.read_parquet(YJBB)
    zc = pd.read_parquet(ZCFZ)
    fin = yj.merge(
        zc[["symbol", "report_date", "debt_ratio"]],
        on=["symbol", "report_date"], how="left",
    )
    # EM ann_date is unreliable (reflects data refresh, often ~1y late).
    # Use statutory disclosure deadlines instead: a report is assumed available
    # at the disclosure window close for its quarter.  Conservative (no lookahead).
    LAG = {3: 30, 6: 62, 9: 31, 12: 120}  # Q1, H1, Q3, annual (days after period end)
    fin["avail_date"] = fin["report_date"] + pd.to_timedelta(
        fin["report_date"].dt.month.map(LAG), unit="D")
    fin = fin.sort_values(["symbol", "report_date", "avail_date"])
    fin = fin.drop_duplicates(subset=["symbol", "report_date"], keep="last")
    fin_cols = list(FIN_FEATURES.keys())

    flat = panel.reset_index()[["date", "symbol", "close_raw"]]
    flat["code"] = flat["symbol"].str.split(".").str[0]  # bare code for merge
    flat = flat.rename(columns={"symbol": "symbol_full"}).sort_values(["date", "symbol_full"])
    merged = pd.merge_asof(
        flat, fin.sort_values(["avail_date", "symbol"]),
        left_on="date", right_on="avail_date", left_by="code", right_by="symbol",
        direction="backward",
    )
    merged = merged.set_index(["date", "symbol_full"]).rename_axis(index={"symbol_full": "symbol"})
    out = merged[fin_cols + ["close_raw"]].rename(columns=FIN_FEATURES)
    # EP / BP from unadjusted Friday close
    out["fin_ep"] = out["fin_ep"] / out["close_raw"]
    out["fin_bp"] = out["fin_bp"] / out["close_raw"]
    return out.drop(columns=["close_raw"])


def build_flow_panel() -> pd.DataFrame:
    """Weekly mean of daily net-inflow pct columns, stamped at the week's Friday."""
    f = pd.read_parquet(FLOW)
    f["week"] = f["date"] + pd.to_timedelta((4 - f["date"].dt.weekday) % 7, unit="D")
    agg = f.groupby(["symbol", "week"])[list(FLOW_FEATURES.keys())].mean()
    agg = agg.rename(columns=FLOW_FEATURES).reset_index().rename(columns={"week": "date"})
    return agg.set_index(["date", "symbol"])


def load_industry_map() -> dict:
    """bare code -> SW level-1 industry code (latest 计入日期)."""
    ind = pd.read_csv(IND_MAP, dtype=str)
    ind["ind1"] = ind["行业代码"].str[:2]
    ind = ind.sort_values("计入日期").drop_duplicates("股票代码", keep="last")
    return dict(zip(ind["股票代码"], ind["ind1"]))


def main() -> None:
    print("building base panel from daily bars ...", flush=True)
    panel = build_base_panel()
    print(f"panel: {panel.index.get_level_values('symbol').nunique()} stocks, "
          f"{panel.index.get_level_values('date').nunique()} Fridays, "
          f"{panel.index.get_level_values('date').min().date()} .. "
          f"{panel.index.get_level_values('date').max().date()}", flush=True)

    new_feats, src = [], []
    if YJBB.exists():
        finp = build_fin_panel(panel)
        panel = panel.join(finp)
        new_feats += list(FIN_FEATURES.values())
        src += ["fin"] * len(FIN_FEATURES)
        cov = panel[list(FIN_FEATURES.values())].notna().mean().round(3)
        print("fin coverage:", cov.to_dict(), flush=True)
    else:
        print("!! fundamentals parquet missing, skipping", flush=True)
    if FLOW.exists():
        flp = build_flow_panel()
        panel = panel.join(flp)
        new_feats += list(FLOW_FEATURES.values())
        src += ["flow"] * len(FLOW_FEATURES)
        wk_cov = panel.groupby(level=0)["fl_main"].apply(lambda s: s.notna().any())
        print(f"flow: {int(wk_cov.sum())} Fridays have data", flush=True)
    else:
        print("!! flow parquet missing, skipping", flush=True)

    raw_ic = {f: [] for f in new_feats}
    inc_ic = {f: [] for f in new_feats}
    inc_ic_ind = {f: [] for f in new_feats}
    ind_map = load_industry_map() if IND_MAP.exists() else {}
    used_dates = []
    for t, cs in panel.groupby(level=0):
        cs = cs.dropna(subset=BASE + ["target"])
        if len(cs) < MIN_CS:
            continue
        y = rank_z(cs["target"].to_numpy(float).reshape(-1, 1))
        Zb = np.hstack([np.ones((len(cs), 1)), rank_z(cs[BASE].to_numpy())])
        # industry dummies appended to the base -> "incremental beyond base + industry"
        if ind_map:
            codes = cs.index.get_level_values("symbol").str.split(".").str[0]
            inds = codes.map(ind_map)
            dummies = pd.get_dummies(inds, drop_first=True).to_numpy(float)
            Zb_ind = np.hstack([Zb, dummies])
        else:
            Zb_ind = Zb
        beta_y, *_ = np.linalg.lstsq(Zb, y, rcond=None)
        beta_yi, *_ = np.linalg.lstsq(Zb_ind, y, rcond=None)
        ryv = (y - Zb @ beta_y)[:, 0]
        ryv_ind = (y - Zb_ind @ beta_yi)[:, 0]
        active = [f for f in new_feats if cs[f].notna().sum() >= MIN_CS]
        if not active:
            continue
        used_dates.append(t)
        for f in new_feats:
            if f not in active:
                raw_ic[f].append(np.nan)
                inc_ic[f].append(np.nan)
                inc_ic_ind[f].append(np.nan)
                continue
            Zf = rank_z(cs[[f]].fillna(cs[f].median()).to_numpy())
            beta_f, *_ = np.linalg.lstsq(Zb, Zf, rcond=None)
            rf = Zf - Zb @ beta_f
            beta_fi, *_ = np.linalg.lstsq(Zb_ind, Zf, rcond=None)
            rf_ind = Zf - Zb_ind @ beta_fi
            raw_ic[f].append(float(np.corrcoef(Zf[:, 0], y[:, 0])[0, 1]))
            inc_ic[f].append(float(np.corrcoef(rf[:, 0], ryv)[0, 1]))
            inc_ic_ind[f].append(float(np.corrcoef(rf_ind[:, 0], ryv_ind)[0, 1]))

    if not used_dates:
        print("no usable Fridays")
        return
    print(f"\nused {len(used_dates)} Fridays "
          f"({used_dates[0].date()} .. {used_dates[-1].date()})")

    print(f"\n{'feature':<10}{'src':<6}{'rawIC':>8}{'t':>7}{'incIC':>8}{'incT':>7}")
    for f, s in zip(new_feats, src):
        m1, t1, _ = nw_t(raw_ic[f])
        m2, t2, _ = nw_t(inc_ic[f])
        print(f"{f:<10}{s:<6}{m1:>8.4f}{t1:>7.2f}{m2:>8.4f}{t2:>7.2f}")

    print(f"\n--- split-half of incremental IC (H1 < 2020-01-01 <= H2) ---")
    dd = np.array(used_dates)
    print("(neu = residualised on base features + industry dummies)\n")
    print(f"{'feature':<10}{'H1 t':>7}{'H2 t':>7}   |   industry-neutral H1 t / H2 t")
    for f, s in zip(new_feats, src):
        v = pd.Series(inc_ic[f], index=dd).dropna()
        vn = pd.Series(inc_ic_ind[f], index=dd).dropna()
        if len(v) < 20:
            print(f"{f:<10} insufficient weeks ({len(v)})")
            continue
        _, t1, _ = nw_t(v[v.index < SPLIT])
        _, t2, _ = nw_t(v[v.index >= SPLIT])
        if len(vn) >= 20:
            _, tn1, _ = nw_t(vn[vn.index < SPLIT])
            _, tn2, _ = nw_t(vn[vn.index >= SPLIT])
            flag = " *stable*" if (abs(tn1) >= 2 and abs(tn2) >= 2 and np.sign(tn1) == np.sign(tn2)) else ""
            print(f"{f:<10}{t1:>+7.2f}{t2:>+7.2f}   |   {tn1:+.2f} / {tn2:+.2f}{flag}")
        else:
            print(f"{f:<10}{t1:>+7.2f}{t2:>+7.2f}   |   insufficient ({len(vn)})")


if __name__ == "__main__":
    main()
