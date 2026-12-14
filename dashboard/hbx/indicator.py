"""HBX V5.16, evaluated in chronological order on daily OHLC bars."""

from math import isfinite
from statistics import mean


def calculate(bars):
    if len(bars) < 115:
        raise ValueError("至少需要 115 根已收盘日线才能比较今日与上一交易日的黄线。")
    series = []
    for i, (day, o, h, l, c) in enumerate(bars):
        if not all(isfinite(v) and v > 0 for v in (o, h, l, c)) or not l <= min(o, c) <= max(o, c) <= h:
            raise ValueError("日线价格异常，无法判定。")
        previous = series[-1] if series else None
        if previous and day <= previous["date"]:
            raise ValueError("日线日期乱序或重复。")
        window = bars[max(0, i - 8):i + 1]
        hh, ll = max(b[2] for b in window), min(b[3] for b in window)
        rng = hh - ll
        rsv = 100 * (c - ll) / (rng + 0.00001)
        k = (rsv + 2 * previous["k"]) / 3 if previous else rsv
        d = (k + 2 * previous["d"]) / 3 if previous else k
        j = 3 * k - 2 * d
        ema = (2 * c + 9 * previous["ema"]) / 11 if previous else c
        bx = (2 * ema + 9 * previous["bx"]) / 11 if previous else ema
        averages = [mean(b[4] for b in bars[i - n + 1:i + 1]) for n in (14, 28, 57, 114)] if i >= 113 else None
        hx = mean(averages) if averages else None
        prev_close = previous["c"] if previous else c
        r1, r2, r3 = h - l, abs(h - prev_close), abs(l - prev_close)
        r12 = max(r1, r2)
        mtr = max(r12, r3)
        atr = (sum(b["mtr"] for b in series[-13:]) + mtr) / 14 if i >= 13 else None
        item = dict(date=day, o=o, h=h, l=l, c=c, hh=hh, ll=ll, rng=rng, rsv=rsv,
                    k=k, d=d, j=j, ema=ema, bx=bx, averages=averages, hx=hx,
                    r1=r1, r2=r2, r3=r3, r12=r12, mtr=mtr, atr=atr)
        if i >= 114:
            item.update(decision(item, previous))
        series.append(item)
    return series


def decision(b, p):
    c, h, l, bx, hx, atr = (b[key] for key in ("c", "h", "l", "bx", "hx", "atr"))
    checks = [
        ("QS", "多头结构", [("C > HX", c, hx, c > hx), ("BX > HX", bx, hx, bx > hx),
                            ("HX ≥ 昨日 HX", hx, p["hx"], hx >= p["hx"])]),
        ("HT", "回踩白线", [("L ≤ BX × 1.03", l, bx * 1.03, l <= bx * 1.03),
                           ("C ≥ HX", c, hx, c >= hx)]),
        ("JGT", "J 值拐头", [("昨日 J < 15", p["j"], 15, p["j"] < 15),
                            ("J > 昨日 J", b["j"], p["j"], b["j"] > p["j"])]),
        ("PRICE_OK", "收盘回升", [("C > 昨日 C", c, p["c"], c > p["c"])]),
        ("REDUCE_COND", "跌破白线", [("C < BX", c, bx, c < bx),
                                    ("昨日 C ≥ 昨日 BX", p["c"], p["bx"], p["c"] >= p["bx"]),
                                    ("C ≥ HX", c, hx, c >= hx), ("BX > HX", bx, hx, bx > hx)]),
        ("EXIT_PRICE", "收盘跌破黄线", [("C < HX", c, hx, c < hx),
                                       ("昨日 C ≥ 昨日 HX", p["c"], p["hx"], p["c"] >= p["hx"])]),
        ("EXIT_BX", "白线跌破黄线", [("BX < HX", bx, hx, bx < hx),
                                     ("昨日 BX ≥ 昨日 HX", p["bx"], p["hx"], p["bx"] >= p["hx"])]),
    ]
    trace = [dict(id=code, name=name, passed=all(row[3] for row in rows), comparisons=rows)
             for code, name, rows in checks]
    low = all(step["passed"] for step in trace[:4])
    reduce = trace[4]["passed"]
    exit_ = trace[5]["passed"] or trace[6]["passed"]
    ud, dd = (h - hx) / (atr + 0.00001), (l - bx) / (atr + 0.00001)
    upper, lower = atr_levels(ud, dd)
    return dict(trace=trace, signals=dict(low=low, reduce=reduce, exit=exit_),
                verdict="离场提示" if exit_ else "减仓提示" if reduce else
                "触发低吸提示" if low else "未触发低吸",
                ud=ud, dd=dd, upper=upper, lower=lower)


def atr_levels(ud, dd):
    return (7 if ud >= 7 else 6 if ud >= 6 else 5 if ud >= 5 else None,
            3 if dd <= -1.6 else 2 if dd <= -1.3 else 1 if dd <= -1 else None)
