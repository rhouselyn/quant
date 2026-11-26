"""Small stateful share ledger for event-driven portfolio experiments."""
import math


class Ledger:
    def __init__(self, cash, fee_bps=10., annual_borrow=.08, short_margin=0.):
        if cash <= 0 or min(fee_bps, annual_borrow, short_margin) < 0:
            raise ValueError('invalid starting balance or costs')
        self.cash = float(cash)
        self.fee_rate = float(fee_bps) / 10000
        self.annual_borrow = float(annual_borrow)
        self.short_margin = float(short_margin)
        self.shares = {}
        self.marks = {}
        self.targets = {}
        self.events = []
        self.lot = 1

    def nav(self):
        return self.cash + sum(q*self.marks[s] for s,q in self.shares.items())

    def restricted_cash(self):
        return sum(max(-q,0)*self.marks[s]*(1+self.short_margin) for s,q in self.shares.items())

    def set_targets(self, weights, lot=1):
        if lot <= 0 or sum(abs(w) for w in weights.values()) > 1 + 1e-12:
            raise ValueError('invalid lot or target gross exposure')
        if any(not math.isfinite(w) for w in weights.values()):
            raise ValueError('non-finite target')
        nav = self.nav()
        if nav <= 0:
            raise ValueError('non-positive NAV')
        targets = {}
        for symbol in self.shares.keys() | weights.keys():
            if weights.get(symbol, 0):
                price = self.marks.get(symbol)
                if price is None or not math.isfinite(price) or price <= 0:
                    raise ValueError(f'missing decision-time mark: {symbol}')
                desired = weights[symbol]*nav/price
                targets[symbol] = math.trunc(desired/lot)*lot
            else:
                targets[symbol] = 0.
        self.targets = targets
        self.lot = lot

    def step(self, day, quotes, calendar_days=1):
        if calendar_days < 0:
            raise ValueError('negative calendar days')
        for symbol in self.shares:
            if symbol not in self.marks:
                raise ValueError(f'missing mark for held position: {symbol}')

        # Close exposure before increasing another position.
        for opening in (False, True):
            for symbol in sorted(self.targets):
                current = self.shares.get(symbol, 0.)
                target = self.targets[symbol]
                close_target = min(max(target,0.),current) if current > 0 else max(min(target,0.),current)
                if opening and abs(close_target-current) > 1e-9:
                    continue
                delta = (target-current) if opening else (close_target-current)
                if not delta:
                    continue
                quote = quotes.get(symbol, {})
                price = quote.get('open')
                allowed = quote.get('can_buy',False) if delta > 0 else quote.get('can_sell',False)
                reason = ''
                filled = 0.
                if not allowed or price is None or not math.isfinite(price) or price <= 0:
                    reason = 'unavailable'
                else:
                    price = float(price)
                    free = max(0.,self.cash-self.restricted_cash())
                    if delta > 0:
                        funds = self.cash if current < 0 else free
                        filled = min(delta,max(0.,funds)/(price*(1+self.fee_rate)))
                    elif opening:
                        located = max(0.,float(quote.get('borrow_available',0.)))
                        cost = price*(self.short_margin+self.fee_rate)
                        affordable = free/cost if cost > 0 else float('inf')
                        filled = -min(-delta,located,affordable)
                    else:
                        filled = delta
                    filled = math.trunc(filled/self.lot)*self.lot
                    if abs(filled) < abs(delta)-1e-9:
                        reason = 'cash_or_borrow'
                    fee = abs(filled)*price*self.fee_rate
                    self.cash -= filled*price+fee
                    self.shares[symbol] = current+filled
                    if abs(self.shares[symbol]) < 1e-9:
                        del self.shares[symbol]
                self.events.append(dict(day=day,symbol=symbol,requested=delta,filled=filled,
                                        price=price,reason=reason))
        for symbol, quote in quotes.items():
            mark = quote.get('mark')
            if mark is not None and math.isfinite(mark) and mark > 0:
                self.marks[symbol] = float(mark)
        borrow = sum(max(-q,0)*self.marks[s]*self.annual_borrow*calendar_days/365
                     for s,q in self.shares.items())
        self.cash -= borrow
        return dict(day=day,nav=self.nav(),cash=self.cash,restricted_cash=self.restricted_cash(),
                    borrow=borrow,pending={s:self.targets[s]-self.shares.get(s,0.)
                                           for s in self.targets
                                           if abs(self.targets[s]-self.shares.get(s,0.))>1e-9})
