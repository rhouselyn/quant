"""Daily raw-price replay. Tradability and stock locates are input facts."""
import math

import pandas as pd


EVENT_COLUMNS = ["date", "symbol", "side", "requested", "filled", "price", "fee", "reason", "event_id"]
POSITION_COLUMNS = ["trade_date", "symbol", "shares", "mark", "pending", "valuation_ok"]


def _local_time(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("Asia/Shanghai").tz_localize(None) if stamp.tzinfo else stamp


def _date(values):
    series = pd.to_datetime(values, errors="raise")
    if series.dt.tz is not None:
        series = series.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return series.dt.normalize()


def _positive(value):
    return pd.notna(value) and math.isfinite(value) and value > 0


def _flag(row, key):
    value = row.get(key)
    return pd.notna(value) and bool(value)


class Ledger:
    def __init__(self, capital, fee_bps, annual_borrow, short_margin, cash_rate):
        if not all(math.isfinite(x) for x in (capital, fee_bps, annual_borrow, short_margin, cash_rate)):
            raise ValueError("nonfinite portfolio parameters")
        if capital <= 0 or min(fee_bps, annual_borrow, short_margin) < 0:
            raise ValueError("invalid portfolio parameters")
        self.capital = self.cash = float(capital)
        self.fee_rate = fee_bps / 10000
        self.annual_borrow = annual_borrow
        self.short_margin = short_margin
        self.cash_rate = cash_rate
        self.shares, self.marks, self.targets, self.borrow_rate = {}, {}, {}, {}
        self.receivables, self.unresolved = {}, set()
        self.totals = {k: 0.0 for k in (
            "long_pnl", "short_pnl", "long_fee", "short_fee", "borrow_fee",
            "cash_interest", "turnover_notional",
        )}
        self.events = []

    def value(self, side):
        return sum(abs(q) * self.marks[s] for s, q in self.shares.items() if q * side > 0)

    def restricted(self):
        return self.value(-1) * (1 + self.short_margin)

    def nav(self):
        return self.cash + sum(self.receivables.values()) + self.value(1) - self.value(-1)

    def accrue(self, elapsed):
        borrow = sum(-q * self.marks[s] * self.borrow_rate[s] for s, q in self.shares.items() if q < 0)
        borrow *= elapsed / 365
        interest = max(0., self.cash - self.restricted()) * self.cash_rate * elapsed / 365
        self.cash += interest - borrow
        self.totals["short_pnl"] -= borrow
        self.totals["borrow_fee"] += borrow
        self.totals["cash_interest"] += interest

    def mark(self, symbol, price):
        if not _positive(price):
            return
        qty = self.shares.get(symbol, 0)
        if qty:
            self.totals["long_pnl" if qty > 0 else "short_pnl"] += qty * (price - self.marks[symbol])
        self.marks[symbol] = price

    def set_targets(self, weights, day):
        nav = self.nav()
        if nav <= 0:
            raise ValueError("cannot size targets with non-positive NAV")
        self.targets = {symbol: 0 for symbol in self.shares}
        for symbol, weight in weights.items():
            mark = self.marks.get(symbol)
            if weight and _positive(mark):
                # Closing and opening quantities are rounded against execution rules at the session.
                self.targets[symbol] = math.trunc(nav * weight / mark)
            elif weight:
                self.events.append(dict(date=day, symbol=symbol, side="long" if weight > 0 else "short",
                                        requested=0, filled=0, price=None, fee=0., reason="missing_decision_mark"))

    def action(self, day, event):
        symbol, kind = event.symbol, event.kind
        qty = self.shares.get(symbol, 0)
        if kind == "split":
            ratio = event.ratio
            if not _positive(ratio):
                raise ValueError(f"invalid split {event.event_id}")
            if qty and not float(qty * ratio).is_integer():
                self.unresolved.add(symbol)
                self.targets[symbol] = 0
                return
            if qty:
                self.shares[symbol] = int(qty * ratio)
            if symbol in self.targets:
                self.targets[symbol] = math.trunc(self.targets[symbol] * ratio)
            if symbol in self.marks:
                self.marks[symbol] /= ratio
        elif kind == "cash":
            if not math.isfinite(event.cash_per_share) or event.cash_per_share < 0 or pd.isna(event.pay_at) or event.pay_at < day:
                raise ValueError(f"invalid cash action {event.event_id}")
            amount = qty * event.cash_per_share
            if qty:
                self.receivables[event.event_id, event.pay_at] = amount
                self.totals["long_pnl" if qty > 0 else "short_pnl"] += amount
        elif kind == "recall":
            self.targets[symbol] = max(0, self.targets.get(symbol, 0))
        elif kind == "delist":
            self.targets[symbol] = 0
            price = event.terminal_price
            if qty and pd.notna(price) and math.isfinite(price) and price >= 0:
                self.totals["long_pnl" if qty > 0 else "short_pnl"] += qty * (price - self.marks[symbol])
                self.cash += qty * price
                del self.shares[symbol]
                self.unresolved.discard(symbol)
            elif qty:
                self.unresolved.add(symbol)
        elif kind == "migration":
            new = event.new_symbol
            if not isinstance(new, str) or not new or new in self.shares or new in self.targets:
                raise ValueError(f"ambiguous migration {event.event_id}")
            for state in (self.shares, self.targets, self.borrow_rate):
                if symbol in state:
                    state[new] = state.pop(symbol)
            if symbol in self.marks:
                self.marks[new] = self.marks.pop(symbol)
            if symbol in self.unresolved:
                self.unresolved.remove(symbol)
                self.unresolved.add(new)
        elif qty:
            self.unresolved.add(symbol)
        self.events.append(dict(date=day, symbol=symbol, side=None, requested=0, filled=0,
                                price=None, fee=0., reason=f"action_{kind}", event_id=event.event_id))

    def pay(self, day):
        for key in list(self.receivables):
            if key[1] <= day:
                self.cash += self.receivables.pop(key)

    def trade(self, day, quotes):
        # There is one open auction per session, so a purchase can first be sold at the next session.
        for opening in (False, True):
            for symbol, target in sorted(self.targets.items()):
                qty = self.shares.get(symbol, 0)
                closer = min(max(target, 0), qty) if qty > 0 else max(min(target, 0), qty)
                if opening and qty != closer:
                    continue
                requested = (target if opening else closer) - qty
                if not requested:
                    continue
                side = "long" if (requested > 0 if opening else qty > 0) else "short"
                row = quotes.get(symbol, {})
                price = row.get("open")
                permitted = _flag(row, "can_buy" if requested > 0 else "can_sell")
                fill, fee, reason = 0, 0., "unavailable"
                if symbol in self.unresolved and not _flag(row, "allow_unresolved_proxy"):
                    reason = "unresolved_action"
                elif _positive(price) and permitted:
                    lot = row.get("lot", 100)
                    minimum = row.get("min_qty", lot)
                    if not _positive(lot) or not _positive(minimum) or int(lot) != lot or int(minimum) != minimum:
                        raise ValueError(f"invalid lot for {symbol} on {day.date()}")
                    size = abs(requested)
                    reason = ""
                    free = max(0., self.cash - self.restricted())
                    if opening:
                        size = min(size, max(0., self.nav() - self.value(1) - self.value(-1)) / price)
                        if side == "long":
                            size = min(size, free / (price * (1 + self.fee_rate)))
                        else:
                            located = row.get("borrow_available", 0.)
                            located = located if _positive(located) else 0.
                            size = min(size, located)
                            if self.short_margin + self.fee_rate > 0:
                                size = min(size, free / (price * (self.short_margin + self.fee_rate)))
                    elif side == "short":
                        size = min(size, max(0., self.cash) / (price * (1 + self.fee_rate)))
                    close_all = not opening and closer == 0 and size == abs(qty)
                    if not close_all:
                        size = math.floor(size / lot) * int(lot)
                        if size < minimum:
                            size = 0
                    fill = size if requested > 0 else -size
                    if abs(fill) < abs(requested):
                        reason = "cash_borrow_or_lot"
                    fee = abs(fill) * price * self.fee_rate
                    if fill:
                        self.cash -= fill * price + fee
                        self.totals[f"{side}_fee"] += fee
                        self.totals[f"{side}_pnl"] -= fee
                        self.totals["turnover_notional"] += abs(fill) * price
                        self.shares[symbol] = qty + fill
                        if not self.shares[symbol]:
                            del self.shares[symbol]
                        elif self.shares[symbol] < 0 and opening:
                            rate = row.get("borrow_fee", self.annual_borrow)
                            if pd.isna(rate) or not math.isfinite(rate) or rate < 0:
                                raise ValueError(f"invalid borrow fee for {symbol}")
                            prior = self.borrow_rate.get(symbol, rate)
                            self.borrow_rate[symbol] = (abs(qty) * prior + abs(fill) * rate) / abs(qty + fill)
                self.events.append(dict(date=day, symbol=symbol, side=side, requested=requested,
                                        filled=fill, price=price, fee=fee, reason=reason))

    def snapshot(self):
        nav = self.nav()
        components = self.capital + self.totals["long_pnl"] + self.totals["short_pnl"] + self.totals["cash_interest"]
        if not math.isclose(nav, components, rel_tol=1e-10, abs_tol=1e-6):
            raise ArithmeticError(f"NAV attribution does not balance: {nav} vs {components}")
        return dict(nav=nav, cash=self.cash, receivables=sum(self.receivables.values()),
                    long_value=self.value(1), short_liability=self.value(-1),
                    restricted_cash=self.restricted(), **self.totals)


def replay(sessions, quotes, decisions, *, actions=None, capital=1e6, fee_bps=10.,
           annual_borrow=.0835, short_margin=1., cash_rate=0.):
    """Replay fixed date/symbol/weight targets using the supplied exchange session calendar."""
    calendar = pd.DatetimeIndex(_date(pd.Series(sessions))).sort_values()
    if calendar.empty or calendar.hasnans or calendar.has_duplicates:
        raise ValueError("session calendar must be nonempty and unique")
    quotes, decisions = quotes.copy(), decisions.copy()
    for frame in (quotes, decisions):
        frame["date"] = _date(frame.date)
        if frame[["date", "symbol"]].isna().any().any() or frame.duplicated(["date", "symbol"]).any():
            raise ValueError("date/symbol keys must be complete and unique")
    if not quotes.date.isin(calendar).all():
        raise ValueError("a quote falls outside the session calendar")
    if decisions.empty or not decisions.weight.map(math.isfinite).all():
        raise ValueError("decisions must have finite weights")
    schedules = []
    for day, frame in decisions.groupby("date", sort=True):
        decision_dates = _date(frame["decision_at"]) if "decision_at" in frame else frame.date
        if decision_dates.nunique() != 1 or decision_dates.isna().any():
            raise ValueError("inconsistent decision time")
        idx = calendar.searchsorted(decision_dates.iloc[0], side="right")
        if idx == len(calendar):
            raise ValueError("decision has no following session")
        entry = calendar[idx]
        if "entry_at" in frame and not _date(frame["entry_at"]).eq(entry).all():
            raise ValueError("entry must be the first session after the decision")
        next_week = entry.to_period("W-FRI").end_time.normalize()
        exit_idx = calendar.searchsorted(next_week, side="right")
        if "exit_at" in frame:
            ends = _date(frame["exit_at"])
            if ends.nunique() != 1 or ends.isna().any():
                raise ValueError("inconsistent exit time")
            exit_idx = calendar.searchsorted(ends.iloc[0])
            if exit_idx == len(calendar) or calendar[exit_idx] != ends.iloc[0]:
                raise ValueError("exit is not a session")
        if exit_idx == len(calendar) or exit_idx <= idx:
            raise ValueError("decision has no valid exit session")
        weights = frame.set_index("symbol").weight.to_dict()
        if sum(map(abs, weights.values())) > 1 + 1e-12:
            raise ValueError("target gross exceeds capital")
        schedules.append((day, entry, calendar[exit_idx], weights))
    if any(a[2] > b[1] for a, b in zip(schedules, schedules[1:])):
        raise ValueError("weekly accounting windows overlap")
    by_entry = {entry: weights for _, entry, _, weights in schedules}
    final = schedules[-1][2]
    cut = schedules[0][1]
    boundaries = {d for _, entry, exit_, _ in schedules for d in (entry, exit_)}
    relevant = set(decisions.symbol)
    if actions is not None:
        relevant.update(actions.symbol)
        if "new_symbol" in actions:
            relevant.update(actions.new_symbol.dropna())
    groups = {day: g.set_index("symbol").to_dict("index") for day, g in
              quotes[quotes.symbol.isin(relevant)].groupby("date")}
    events = {}
    if actions is not None:
        actions = actions.copy()
        actions["date"] = _date(actions.date)
        if (actions[["event_id", "symbol", "kind"]].isna().any().any()
                or actions.event_id.duplicated().any() or not actions.date.isin(calendar).all()):
            raise ValueError("action IDs must be unique and effective on a calendar session")
        if "pay_at" in actions:
            actions["pay_at"] = _date(actions.pay_at)
        events = {day: list(g.itertuples(index=False)) for day, g in actions.groupby("date", sort=False)}
    ledger = Ledger(capital, fee_bps, annual_borrow, short_margin, cash_rate)
    # Restrict prehistory to the most recent available close for sizing the first order.
    preceding = quotes.loc[quotes.date.lt(cut) & quotes.close.map(_positive)]
    ledger.marks.update(preceding.sort_values("date").groupby("symbol").close.last().to_dict())
    previous = cut
    daily, positions, opening = [], [], {}
    opening_available = {}
    for day in calendar[(calendar >= cut) & (calendar <= final)]:
        rows = groups.get(day, {})
        if day in by_entry:
            ledger.set_targets(by_entry[day], day)
        ledger.accrue((day - previous).days)
        previous = day
        for event in events.get(day, []):
            ledger.action(day, event)
        active = ledger.shares.keys() | ledger.targets.keys()
        for symbol in active:
            row = rows.get(symbol, {})
            if ledger.shares.get(symbol) and _flag(row, "action_unresolved"):
                ledger.unresolved.add(symbol)
            ledger.mark(symbol, row.get("open"))
        if day in boundaries:
            opening[day] = (ledger.snapshot(), not any(
                s in ledger.unresolved or not _positive(rows.get(s, {}).get("open")) for s in ledger.shares
            ))
            stamp = day + pd.Timedelta(hours=9, minutes=30)
            release = [_local_time(rows[s]["open_available_at"]) for s in ledger.shares
                       if s in rows and pd.notna(rows[s].get("open_available_at"))]
            opening_available[day] = max([stamp, *release])
        if day != final:
            ledger.trade(day, rows)
            # Date-only payments are usable after the open auction; intraday cash arrival is unknown.
            ledger.pay(day)
        for symbol, row in rows.items():
            ledger.mark(symbol, row.get("close") if day != final else row.get("open"))
        pending = {s: target - ledger.shares.get(s, 0) for s, target in ledger.targets.items()
                   if target != ledger.shares.get(s, 0)}
        bad = {s for s in ledger.shares if s in ledger.unresolved
               or not _positive(rows.get(s, {}).get("close" if day != final else "open"))}
        daily.append(dict(trade_date=day, valuation_ok=not bad, pending_count=len(pending),
                          **ledger.snapshot()))
        positions.extend(dict(trade_date=day, symbol=s, shares=ledger.shares.get(s, 0),
                              mark=ledger.marks.get(s), pending=pending.get(s, 0),
                              valuation_ok=s not in bad) for s in sorted(ledger.shares.keys() | pending.keys()))
    daily_nav = pd.DataFrame(daily)
    weekly = []
    for day, entry, exit_, _ in schedules:
        start, start_ok = opening[entry]
        end, end_ok = opening[exit_]
        delta = {key: end[key] - start[key] for key in ledger.totals}
        valid = start_ok and end_ok and daily_nav.loc[
            daily_nav.trade_date.ge(entry) & daily_nav.trade_date.lt(exit_), "valuation_ok"].all()
        if start["nav"] <= 0:
            raise ValueError("non-positive opening NAV")
        net = end["nav"] / start["nav"] - 1
        trading = (delta["long_fee"] + delta["short_fee"]) / start["nav"]
        borrow = delta["borrow_fee"] / start["nav"]
        weekly.append(dict(date=day, entry_at=entry, exit_at=exit_,
                           label_available_at=opening_available[exit_] if valid else pd.NaT,
                           valuation_ok=bool(valid), start_nav=start["nav"], end_nav=end["nav"],
                           net=net, gross_ret=net + trading + borrow,
                           trading_cost=trading, borrow_cost=borrow,
                           turnover=delta["turnover_notional"] / start["nav"], **delta))
    return dict(daily_nav=daily_nav, weekly=pd.DataFrame(weekly),
                trade_events=pd.DataFrame(ledger.events, columns=EVENT_COLUMNS),
                positions=pd.DataFrame(positions, columns=POSITION_COLUMNS),
                quality=dict(sessions=len(daily_nav), weeks=len(weekly),
                             unverified_sessions=int((~daily_nav.valuation_ok).sum()),
                             unresolved_symbols=sorted(ledger.unresolved)))
