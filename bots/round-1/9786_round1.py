"""Round-1 dealer: settlement-aware RFQ pricing, B-2A spread capture, learned win curves, band hedging.

Model (the exact Round-1 generator, recovered from demo_data.csv = seed 7 and the holdout = seed 8):
- A is a driftless random walk; B settles at exactly 2 * A's settlement price, so fair(B) = 2 * A
  at every moment and s = B - 2A is pure mispricing: an AR(1) with phi ~ 0.94 per 0.5 s update
  (half-life ~ 10 updates) and sd ~ 0.10, which settles at exactly 0.
- With fair values, final PnL = sum of (trade price - fair) edges - fees - penalties + sum E dA,
  where E = posA + 2 posB is the net A-exposure. Only E carries price risk; B held against 2A does not.

Decisions:
- spread position (posB, with A against it): a dynamic program over (posB, s) with exchange fees, solved
  at start-up; its value table also prices how a customer trade moves posB.
- customer quotes: maximise P(win | distance) x value(trade), with P(win) learned online from every
  RFQ's public outcome and, for B, conditioned on the mispricing the customer is offered. value adds a
  flow bonus per order and per notional (2 of the 3 rankings count customer flow), spent in full while
  the lead in that ranking is contested (RFQ winners are public in the kit; if a live run hides rivals, their
  wins count as one pooled rival) and scaled down once we lead clearly.
- E is kept inside +-band with A (or B when A is at its limit); limits are restored before the next
  boundary; in the final window the last trade happens at the settlement prices, so it is riskless.
- fills arrive one price move before the next hedge, so the last update before matching already hedges
  the pwin-weighted fills of our live quotes, pwin scaled by its live calibration (sim/bench: per-session
  PnL sd down ~45% against weak fields, ~10% against tight ones, for ~0.5-1.4 PnL; prehedge=False skips it).
- informed customers: if customer side x next price move is reliably positive (pooled over products, corrected
  for clustered sides), quotes carry that adverse move as a cost and the pre-hedge leans with every live RFQ's
  side through the match, in proportion to the evidence (E56, E65): an exposure shift made with the root, and
  with the formula product only where the root is stuck at its limit carrying the spread hedge (E87).
"""
import math

import numpy as np

from rfq.sdk import round_lot, round_quote

# Settlement formulas of this round (settlement_rules: A,LAST_PRICE / B,2*A): product -> (root, weight).
FORMULAS = {"B": ("A", 2.0)}
SPREAD_PHI, SPREAD_SD = 0.5 ** 0.1, 0.1   # exact Round-1 generator: half-life 10 updates, sd 0.1
ROOT_VOL = 0.01 / math.sqrt(10)            # A's log-return sd per price update (1% per interval)
GRID = np.round(np.arange(-0.40, 0.4001, 0.01), 2)   # spread grid (DP) and quote-distance grid (win curves)
EPS = 1e-9
_TABLES = {}                               # (cap, cost, beta) -> DP tables, shared by every Dealer in the process


def ou_transition(grid, phi, sd):
    """P[i, j] = P(s' in cell j | s = grid[i]) for s' = phi s + noise with stationary sd `sd`."""
    e = sd * math.sqrt(1 - phi * phi)
    edges = np.concatenate(([-np.inf], (grid[:-1] + grid[1:]) / 2, [np.inf]))
    z = (edges[None, :] - phi * grid[:, None]) / e
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return np.diff(cdf, axis=1)


def spread_dp(cap, cost, beta, steps=None):
    """Value iteration for holding posB in [-cap, cap] against s on GRID. Changing posB by dq at s gains
    -dq * s - cost * |dq| (fair-value accounting: B held to settlement is worth exactly fair).
    steps=None: discounted stationary problem; steps=k: k decisions left, the last at settlement prices.
    Returns (policy[q, i] -> target posB, W[q, i] = value of holding q after deciding at s_i)."""
    q = np.arange(-cap, cap + 1)
    P = ou_transition(GRID, SPREAD_PHI, SPREAD_SD)
    dq = q[None, :] - q[:, None]                                            # [from, to]
    reward = -dq[:, :, None] * GRID[None, None, :] - cost * np.abs(dq)[:, :, None]
    W = np.zeros((len(q), len(GRID)))
    if steps is None:
        V = np.zeros_like(W)
        for k in range(600):
            W = beta * V @ P.T
            V_new = (reward + W[None]).max(axis=1)
            converged = k > 50 and np.ptp(V_new - V) < 1e-9
            V = V_new
            if converged:
                break
        W = beta * V @ P.T
    else:
        for _ in range(steps - 1):                                           # W = 0 after the last decision
            W = (reward + W[None]).max(axis=1) @ P.T
    return q[(reward + W[None]).argmax(axis=1)], W


def pava_decreasing(y, w):
    """Weighted isotonic regression onto non-increasing sequences (pool adjacent violators)."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        vals.append(yi), wts.append(wi), sizes.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            ww = wts[-2] + wts[-1]
            vals[-2:] = [(vals[-2] * wts[-2] + vals[-1] * wts[-1]) / ww]
            wts[-2:], sizes[-2:] = [ww], [sizes[-2] + sizes[-1]]
    return np.repeat(vals, sizes)


def demo_prior(lo=0.03, hi=0.30, rivals=2, rival_lo=0.03, rival_hi=0.20):
    """Demo world: customer limit ~ U(lo, hi), rivals quote U(rival_lo, rival_hi) off the exchange price."""
    limit = np.clip((hi - GRID) / (hi - lo), 0, 1)
    rival = np.clip((rival_hi - GRID) / (rival_hi - rival_lo), 0, 1) ** rivals
    return limit * rival


class WinCurve:
    """P(win | quote distance d from the exchange price at matching), from public RFQ outcomes.

    An outcome tells, for a range of hypothetical distances, whether that quote would have won: another
    dealer won at w -> d < w wins, d > w loses (d = w ties); we won at d0 -> d <= d0 wins; the RFQ expired
    with our quote at d0 -> d >= d0 loses. Counts are decayed, kernel-weighted on the gift g (how far the
    exchange price sits from fair in the customer's favour), shrunk to a prior and made non-increasing."""
    OTHER, WON, EXPIRED = 0, 1, 2

    def __init__(self, prior, n0=4.0, decay=0.99, bandwidth=0.0):
        self.prior, self.n0, self.decay, self.h = prior, n0, decay, bandwidth
        self.kind, self.d, self.g, self.w = (np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0))
        self.cache = {}                          # gift (to 0.01) -> curve, until the next outcome arrives

    def add(self, kind, d, g):
        keep = self.w * self.decay > 0.02
        self.kind = np.append(self.kind[keep], kind)
        self.d, self.g = np.append(self.d[keep], d), np.append(self.g[keep], g)
        self.w = np.append(self.w[keep] * self.decay, 1.0)
        self.cache = {}

    def curve(self, g):
        g = round(g, 2) if self.h else 0.0
        if g not in self.cache:
            self.cache[g] = self.fit(g)
        return self.cache[g]

    def fit(self, g):
        w = self.w * (np.exp(-0.5 * ((self.g - g) / self.h) ** 2) if self.h else 1.0)
        d, grid = self.d[:, None], GRID[None, :]
        other, won, expired = [(self.kind == k)[:, None] for k in (self.OTHER, self.WON, self.EXPIRED)]
        below, above, tie = grid < d - EPS, grid > d + EPS, np.abs(grid - d) <= EPS
        win = other * (below + 0.5 * tie) + won * (below | tie)
        known = other + won * (below | tie) + expired * (above | tie)
        wins = self.n0 * self.prior + (w[:, None] * win).sum(axis=0)
        n = self.n0 + (w[:, None] * known).sum(axis=0)
        return pava_decreasing(wins / n, n)


class Dealer:
    def __init__(self, band=2.0, beta=0.99, arb_cap=25, gamma=0.0, kappa_order=0.25, kappa_notional=0.0005,
                 min_value=0.0, close_band=0.0, learn=True, arb=True, settle_aware=True, max_distance=0.40,
                 prior_rivals=2, prior_rival=(0.03, 0.20), n0=4.0, decay=0.99, prehedge=True, lead_margin=0.25,
                 lead_floor=0.2, toxicity=True, tox_z=1.75, lean=4.0, lean_ref=0.4, cluster_rho=0.6, cost_z=2.25):
        self.band, self.beta, self.arb_cap, self.gamma = band, beta, arb_cap, gamma
        self.kappa_order, self.kappa_notional, self.min_value = kappa_order, kappa_notional, min_value
        self.close_band, self.learn, self.arb, self.settle_aware = close_band, learn, arb, settle_aware
        self.max_distance, self.n0, self.decay, self.prehedge = max_distance, n0, decay, prehedge
        self.lead_margin, self.lead_floor = lead_margin, lead_floor
        self.toxicity, self.tox_z, self.lean, self.lean_ref = toxicity, tox_z, lean, lean_ref
        self.cluster_rho = cluster_rho           # above this side correlation, customers are clustered (E96)
        self.cost_z = tox_z if cost_z is None else cost_z   # quoting penalty's threshold: 2.25 with band 2.0 for
                                                            # Round 1's uninformed flow (IMC Q&A, E117); None = tox_z
        self.sides = (0.0, 0.0, None)            # decayed [n, sum of side x previous side], previous side
        self.tox, self.prices = (0.0, 0.0, 0.0), {}   # decayed [n, sum, sum sq] of customer side x next move / its sd
        self.prior = demo_prior(rivals=prior_rivals, rival_lo=prior_rival[0], rival_hi=prior_rival[1])
        self.key = None                          # spec fingerprint the DP tables were built for
        self.pairs, self.tables = {}, {}         # formula product -> (root, weight); -> DP tables
        self.dp_tables(25, 0.04)                 # the demo specs are solved now, inside Dealer()'s 10 s budget
        self.curves = {}                         # product -> WinCurve
        self.calib = {}                          # product -> [sum pwin, wins] of our quotes (decayed)
        self.refs = {}                           # order_id -> (interval, x at our last quote, gift, side, pid, quote)
        self.close_start = None
        self.iid, self.v0, self.period = None, 0, 10   # interval clock: price versions per interval (learned)
        self.expected = (None, {})               # (price_version, product -> pwin-weighted fill of our quotes)
        self.me, self.tally, self.mult = None, ({}, {}), {}   # our name; public wins: (orders, notional) by dealer

    # ---------------------------------------------------------------- set-up --------------------------
    def setup(self, market):
        iid, v = market.get("interval_id"), market.get("price_version", 0)
        if iid != self.iid:
            if self.iid is not None and iid == self.iid + 1 and 2 <= v - self.v0 <= 100:
                self.period = v - self.v0
            self.iid, self.v0 = iid, v
        spec = market["products"]
        self.mult = {k: v["multiplier"] for k, v in spec.items()}
        self.prices = market.get("prices", self.prices)
        key = tuple(sorted((k, v["max_long"], v["max_short"], v["fee_per_unit"], v["lot_size"]) for k, v in spec.items()))
        if key == self.key:
            return
        self.key, self.pairs, self.tables = key, {}, {}
        for p, (root, w) in FORMULAS.items():
            if not (self.settle_aware and p in spec and root in spec):
                continue
            self.pairs[p] = (root, w)
            a, b = spec[root], spec[p]
            if not (self.arb and a["tradable_against_exchange"] and b["tradable_against_exchange"]):
                continue
            lim_root = min(v for v in (a["max_long"], a["max_short"], 1e9) if v is not None)
            lim = min(v for v in (b["max_long"], b["max_short"], 1e9) if v is not None)
            cap = int(min(self.arb_cap, lim, lim_root / w))
            cost = b["fee_per_unit"] + w * a["fee_per_unit"]     # one B unit plus its A hedge
            self.tables[p] = (cap,) + self.dp_tables(cap, cost)

    def dp_tables(self, cap, cost):
        key = (cap, round(cost, 9), self.beta)
        if key not in _TABLES:
            _TABLES[key] = (spread_dp(cap, cost, self.beta), [spread_dp(cap, cost, 1.0, steps=k) for k in range(1, 5)])
        return _TABLES[key]

    def fair(self, pid, prices):
        if pid in self.pairs:
            root, w = self.pairs[pid]
            return w * prices[root]
        return prices[pid]

    def exposures(self, positions):
        """Net exposure per root product (a formula product counts weight times in its root)."""
        e = {}
        for pid, q in positions.items():
            root, w = self.pairs.get(pid, (pid, 1.0))
            e[root] = e.get(root, 0.0) + w * q
        return e

    def spread_state(self, pid, q, s, market):
        """(target posB after this decision, W column at s, cap) from the DP in force now."""
        cap, (policy, W), closing = self.tables[pid]
        if market.get("closing"):
            if self.close_start is None:
                self.close_start = market["price_version"]
            left = 4 - (market["price_version"] - self.close_start)   # boundary + 3 ticks, last at settlement
            policy, W = closing[min(max(int(left), 1), 4) - 1]
        i = min(max(round((s - GRID[0]) / 0.01), 0), len(GRID) - 1)
        qi = min(max(round(q), -cap), cap) + cap
        return float(policy[qi, i]), W[:, i], cap

    # ---------------------------------------------------------------- hedging -------------------------
    def hedge(self, market, portfolio):
        try:
            self.setup(market)
            return self.plan(market, portfolio)
        except Exception:
            try:
                return self.cure_only(market, portfolio)
            except Exception:
                return []

    def plan(self, market, portfolio):
        prices, spec = market["prices"], market["products"]
        pos = {k: float(portfolio["positions"].get(k, 0.0)) for k in spec}   # tolerate a sparse dict
        trades = []

        def trade(pid, qty):                                   # signed; rounded to lots; never worsens a limit
            p = spec[pid]
            if not p["tradable_against_exchange"]:
                return 0.0
            q = pos[pid]
            hi = max(p["max_long"] if p["max_long"] is not None else 1e18, q)
            lo = min(-p["max_short"] if p["max_short"] is not None else -1e18, q)
            qty = min(max(q + qty, lo), hi) - q
            qty = math.copysign(round_lot(abs(qty), p["lot_size"]), qty)
            if qty:
                trades.append((pid, "BUY" if qty > 0 else "SELL", abs(qty)))
                pos[pid] = q + qty
            return qty

        for pid, p in spec.items():                            # 1. back inside every limit
            q = pos[pid]
            if p["max_long"] is not None and q > p["max_long"]:
                trade(pid, p["max_long"] - q)
            elif p["max_short"] is not None and q < -p["max_short"]:
                trade(pid, -p["max_short"] - q)
        for pid in self.tables:                                # 2. spread position to the DP target
            root, w = self.pairs[pid]
            target = self.spread_state(pid, pos[pid], prices[pid] - w * prices[root], market)[0]
            if target != pos[pid]:
                trade(pid, target - pos[pid])
        band = self.close_band if market.get("closing") else self.band
        for root, e in self.exposures(pos).items():            # 3. net exposure into the band
            if abs(e) <= band + EPS:
                continue
            need = -(e - math.copysign(band, e))
            rest = need - (trade(root, need) if root in spec else 0.0)
            for pid, (r, w) in self.pairs.items():             # root stuck at a limit: use the formula product
                if r == root and abs(rest) >= w * spec[pid]["lot_size"]:
                    rest -= w * trade(pid, rest / w)
        # 4. Last update before matching: make now the hedge that our quotes' expected (pwin-weighted) fills will
        # need, so they don't ride the boundary price move unhedged (the first hedge after a fill is one move
        # later): a formula product filled beyond its spread cap goes back to it, then exposure into the band
        # with the root only (B there would undo the spread position); the lean alone may fall back to B.
        if (self.prehedge and not market.get("closing") and self.expected[0] == market["price_version"]
                and market["price_version"] == self.v0 + self.period - 1):
            fills = self.expected[1]
            for pid in self.tables:
                q, cap = pos[pid] + fills.get(pid, 0.0), self.tables[pid][0]
                if abs(q) > cap:
                    trade(pid, math.copysign(cap, q) - q)
            after = {k: pos.get(k, 0.0) + fills.get(k, 0.0) for k in set(pos) | set(fills)}
            lam = self.lean * min(self.lean_evidence() / self.lean_ref, 1.0) if self.lean_ref else 0.0
            if lam > 0:                     # informed customers: their side predicts the next move (public RFQs),
                for o in market.get("active_orders", []):        # so lean the way they trade through the match:
                    pid = o.get("product_id")                    # an exposure shift, kept out of the cap check
                    if pid in spec:
                        after[pid] = after.get(pid, 0.0) - lam * float(o["quantity"]) * (1.0 if o["side"] == "BUY" else -1.0)
            for root, e in self.exposures(after).items():
                if abs(e) > band + EPS and root in spec:
                    need = -(e - math.copysign(band, e))
                    rest = need - trade(root, need)
                    if lam > 0:                                 # the lean, where the root is stuck at its limit
                        for pid, (r, w) in self.pairs.items():  # (it carries the spread hedge): via the formula product
                            if r == root and abs(rest) >= w * spec[pid]["lot_size"]:
                                rest -= w * trade(pid, rest / w)
        return trades

    def cure_only(self, market, portfolio):
        out = []
        for pid, p in market["products"].items():
            q = portfolio["positions"].get(pid, 0.0)
            over = max(q - p["max_long"], 0.0) if p["max_long"] is not None else 0.0
            under = max(-p["max_short"] - q, 0.0) if p["max_short"] is not None else 0.0
            qty = round_lot(over or under, p["lot_size"])
            if qty and p["tradable_against_exchange"]:
                out.append((pid, "SELL" if over else "BUY", qty))
        return out

    # ---------------------------------------------------------------- quoting -------------------------
    def quote(self, orders, market, portfolio):
        try:
            self.setup(market)
            return self.price_all(orders, market, portfolio)
        except Exception:
            return {o["order_id"]: None for o in orders if "order_id" in o}

    def flow_scale(self, table):
        """Share of the flow bonus to spend: all of it while the lead in this ranking (public RFQ winners) is
        contested, down to lead_floor once our lead over the best rival reaches lead_margin of the total."""
        total = sum(table.values())
        if self.me is None or total <= 0 or self.lead_margin <= 0 or sum(self.tally[0].values()) < 12:
            return 1.0                                         # too few filled RFQs to call a lead
        best = max((v for k, v in table.items() if k != self.me), default=0.0)
        lead = (table.get(self.me, 0.0) - best) / total
        return min(max(1.0 - lead / self.lead_margin, self.lead_floor), 1.0)

    def price_all(self, orders, market, portfolio):
        prices = market["prices"]
        self.flow = (self.kappa_order * self.flow_scale(self.tally[0]),
                     self.kappa_notional * self.flow_scale(self.tally[1]))
        pos = {k: float(portfolio["positions"].get(k, 0.0)) for k in market["products"]}
        # Value trades against the position held at matching: this tick's hedge runs before the match.
        for pid in self.tables:
            root, w = self.pairs[pid]
            pos[pid] = self.spread_state(pid, pos[pid], prices[pid] - w * prices[root], market)[0]
        exposure = {r: min(max(e, -self.band), self.band) for r, e in self.exposures(pos).items()}
        out, expected = {}, {}
        for o in orders:
            oid, pid, side, qty = o["order_id"], o["product_id"], o["side"], float(o["quantity"])
            x = prices[pid]
            gift = (x - self.fair(pid, prices)) * (1 if side == "BUY" else -1)
            price, pwin = self.best_quote(o, x, gift, pos, exposure, market)
            self.refs[oid] = (market["interval_id"], x, gift, side, pid, price, pwin)
            out[oid] = price
            if price is not None:                              # later RFQs see this one's expected inventory
                pred, won = self.calib.get(pid, (0.0, 0.0))     # pwin is optimistic against fields tighter
                dq = (-qty if side == "BUY" else qty) * pwin * min(1.0, (won + 1) / (pred + 1))   # than the prior
                root, w = self.pairs.get(pid, (pid, 1.0))
                exposure[root] = exposure.get(root, 0.0) + w * dq
                expected[pid] = expected.get(pid, 0.0) + dq
                if pid in self.tables:
                    pos[pid] += dq
        self.expected = (market["price_version"], expected)
        return out

    def repair_value(self, pid, q_b, e, s, prices, spec):
        """Value of holding (posB = q_b, exposure e) given that the next hedge moves posB to the DP target and
        e into the band: minus the fees and fair-value price of those trades, plus the DP value afterwards."""
        root, w = self.pairs[pid]
        cap = self.tables[pid][0]
        target, W, _ = self.spread_state(pid, q_b, s, {})
        target = min(max(target, -cap), cap)
        move = target - q_b                                    # B bought (+) or sold (-) on the exchange
        e += w * move
        hedge = abs(e) - min(abs(e), self.band)
        return (W[int(round(target)) + cap] - move * s - spec[pid]["fee_per_unit"] * abs(move)
                - spec[root]["fee_per_unit"] * hedge)

    def best_quote(self, o, x, gift, pos, exposure, market):
        prices, spec = market["prices"], market["products"]
        pid, side, qty = o["product_id"], o["side"], float(o["quantity"])
        p = spec[pid]
        tick, mult = p["tick_size"], p["multiplier"]
        sign = 1.0 if side == "BUY" else -1.0                 # customer BUY: we sell at an ask above x
        dq = -qty if side == "BUY" else qty
        k = np.arange(len(GRID))
        if side == "BUY":
            cands = (math.ceil((x - self.max_distance) / tick) + k) * tick
        else:
            cands = (math.floor((x + self.max_distance) / tick) - k) * tick
        d = sign * (cands - x)
        ok = (cands > 0) & (d <= self.max_distance + EPS)
        root, w = self.pairs.get(pid, (pid, 1.0))
        e0 = exposure.get(root, 0.0)
        e1 = e0 + w * dq
        if pid in self.tables:                                 # spread position + exposure, repaired next tick
            s = SPREAD_PHI * (x - self.fair(pid, prices))      # expected s when the repair trades
            inv = self.repair_value(pid, pos[pid] + dq, e1, s, prices, spec) - self.repair_value(pid, pos[pid], e0, s, prices, spec)
        else:                                                  # exposure only: hedge what leaves the band
            fee = spec[root]["fee_per_unit"] if root in spec else p["fee_per_unit"]
            inv = -fee * (max(abs(e1) - self.band, 0.0) - max(abs(e0) - self.band, 0.0))
        step_sd = ROOT_VOL * prices.get(root, x)               # one price move between match and hedge
        inv -= 0.5 * self.gamma * step_sd ** 2 * (e1 * e1 - e0 * e0)
        value = qty * mult * (d + gift - self.toxic_cost(pid)) + inv + self.flow_value(qty, x, mult, inv)
        curve = self.curves.get(pid) if self.learn else None
        pwin = np.interp(d, GRID, curve.curve(gift) if curve else self.prior)
        score = np.where(ok & (value > self.min_value), pwin * value, -np.inf)
        best = int(np.argmax(score))
        if not np.isfinite(score[best]) or score[best] <= 0:
            return None, 0.0
        return round_quote(float(cands[best]), tick, side), float(pwin[best])

    def flow_value(self, qty, x, mult, inv):
        """Worth of winning this RFQ for the flow rankings (t21lean re-aims it)."""
        return self.flow[0] + self.flow[1] * qty * x * mult

    # ---------------------------------------------------------------- learning ------------------------
    def toxic_cost(self, pid):
        """Expected adverse move per unit when we fill a customer on pid: the mean of (customer side x the price move
        from our last quote to the next market) / that product's per-update sd, pooled over every RFQ we priced on
        every product (informed customers act alike; pooling detects them about twice as fast, E56), counted only
        beyond tox_z standard errors above 0, then scaled back to pid's price units. Clustered customers (consecutive
        sides correlated beyond cluster_rho, e.g. liquidity-driven runs) repeat evidence: they get lean_evidence's
        correction instead (informed customers sit well below it, E96)."""
        sn, ss, _ = self.sides
        if sn >= 10 and ss / sn > self.cluster_rho:
            return self.lean_evidence(self.cost_z) * self.step_sd(pid)
        n, s1, s2 = self.tox
        if not self.toxicity or n < 10:
            return 0.0
        mean = s1 / n
        return max(mean - self.cost_z * math.sqrt(max(s2 / n - mean * mean, 0.0) / n), 0.0) * self.step_sd(pid)

    def lean_evidence(self, z=None):
        """Lower bound (tox_z standard errors) on mean(customer side x next move / its sd), pooled over products,
        with the variance inflated by (1 + rho) / (1 - rho), rho = correlation of consecutive customer sides:
        clustered or one-sided customers repeat the same evidence and must not trigger the lean (E65)."""
        n, s1, s2 = self.tox
        sn, ss, _ = self.sides
        if not self.toxicity or n < 10 or sn < 10:
            return 0.0
        rho = min(max(ss / sn, 0.0), 0.8)
        mean = s1 / n
        var = max(s2 / n - mean * mean, 0.0) / n * (1 + rho) / (1 - rho)
        return max(mean - (self.tox_z if z is None else z) * math.sqrt(var), 0.0)

    def step_sd(self, pid):
        """One price update's sd of a product (a formula product moves weight x its root)."""
        root, w = self.pairs.get(pid, (pid, 1.0))
        return ROOT_VOL * w * self.prices.get(root, self.prices.get(pid, 100.0))

    def on_market(self, market, portfolio=None, exchange=None):
        self.prices = market.get("prices", self.prices)

    def on_customer_result(self, result):
        try:
            winner, price, product = result.get("winner"), result.get("price"), result.get("product_id")
            if result.get("status") == "filled":               # the kit names every winner; IMC's Q&A says live runs
                winner = winner or ("me" if result.get("traded") else "other")   # hide rivals: pool them (cautious)
                if result.get("traded"):
                    self.me = winner
                px = price if price is not None else self.prices.get(product)
                orders, notional = self.tally
                orders[winner] = orders.get(winner, 0) + 1
                if px is not None:
                    notional[winner] = notional.get(winner, 0.0) + float(result.get("quantity", 0)) * px * self.mult.get(product, 1.0)
            ref = self.refs.pop(result["order_id"], None)
            if ref is None:
                return
            _, x, gift, side, pid, ours, pwin = ref
            if pid in self.prices:                             # did this customer trade ahead of the move?
                z = (self.prices[pid] - x) * (1.0 if side == "BUY" else -1.0) / max(self.step_sd(pid), EPS)
                n, s1, s2 = self.tox
                self.tox = (0.99 * n + 1.0, 0.99 * s1 + z, 0.99 * s2 + z * z)
                now = 1.0 if side == "BUY" else -1.0
                sn, ss, prev = self.sides
                self.sides = (sn, ss, now) if prev is None else (0.99 * sn + 1.0, 0.99 * ss + now * prev, now)
            if ours is not None:
                pred, won = self.calib.get(pid, (0.0, 0.0))
                self.calib[pid] = (0.97 * pred + pwin, 0.97 * won + bool(result.get("traded")))
            if not self.learn:
                return
            sign = 1.0 if side == "BUY" else -1.0
            if pid not in self.curves:
                self.curves[pid] = WinCurve(self.prior, self.n0, self.decay, 0.04 if pid in self.pairs else 0.0)
            curve = self.curves[pid]
            if result["status"] == "filled" and result.get("traded"):
                curve.add(WinCurve.WON, sign * (ours - x), gift)
            elif result["status"] == "filled" and result.get("price") is not None:
                curve.add(WinCurve.OTHER, sign * (result["price"] - x), gift)
            elif ours is not None:
                curve.add(WinCurve.EXPIRED, sign * (ours - x), gift)
            if len(self.refs) > 2000:                          # RFQs whose outcome never arrived
                newest = max(r[0] for r in self.refs.values())
                self.refs = {k: v for k, v in self.refs.items() if v[0] >= newest - 2}
        except Exception:
            pass


# ---- share targeting (us_target) --------------------------------------------------------------------
# round1.py's spread core and pricing unchanged. The flow bonus (kappa_order, kappa_notional) is scaled by an
# appetite m (kappa = m x round1's kappa) that a feedback controller steers so we win about `target` of ALL
# RFQs in the session, using only what a live dealer sees: the RFQs it is asked to quote and whether it won
# each one. Every few resolved RFQs it compares our recent share with the share still needed to end the
# session on target (a slow start is caught up, a fast one eased off) and moves m by up to `step`. m moves
# additively and may go below 0, a per-order charge that widens our quotes where cheap flow would overshoot
# the target. PnL floor: after guard_interval, a session whose PnL is below pnl_floor x (interval /
# session_intervals) stops raising m and lowers it until PnL recovers, so a flow war with other share buyers
# can't push us toward the eligibility cliff (pnl_floor 40 is about half the core's session PnL). Results carrying only "traded" (no status) are completed so
# round1's win curve still learns from lost RFQs.
_Round1 = Dealer


class Dealer(_Round1):
    def __init__(self, target=0.10, session_intervals=120, rfqs_per_interval=3, m0=1.5, m_min=-4.0, m_max=8.0,
                 window=60, every=6, warmup=15, step=0.4, guard_interval=20, pnl_floor=40.0, **kwargs):
        super().__init__(**kwargs)
        self.base = (self.kappa_order, self.kappa_notional)
        self.target, self.n_expected = target, session_intervals * rfqs_per_interval
        self.session_intervals, self.pnl_floor = session_intervals, pnl_floor
        self.m, self.m_min, self.m_max = m0, m_min, m_max
        self.window, self.every, self.warmup = int(window), int(every), int(warmup)
        self.step, self.guard_interval = step, guard_interval
        self.pending = {}                    # order_id -> interval it was first quoted in (unresolved)
        self.wins = set()                    # order_ids we won (results or customer fills)
        self.recent, self.n_total, self.n_won, self.since = [], 0, 0, 0
        self.losing, self.now = False, 0

    def flow_scale(self, table):
        return 1.0                           # the controller owns the flow appetite

    def resolve(self, oid):
        if self.pending.pop(oid, None) is None:
            return
        hit = 1 if oid in self.wins else 0
        self.wins.discard(oid)
        self.recent.append(hit)
        if len(self.recent) > self.window:
            self.recent.pop(0)
        self.n_total, self.n_won, self.since = self.n_total + 1, self.n_won + hit, self.since + 1
        if self.n_total >= self.warmup and self.since >= self.every:
            self.since = 0
            self.steer()

    def steer(self):
        left = max(self.n_expected - self.n_total, self.every)
        goal = (self.target * self.n_expected - self.n_won) / left       # share still needed to end on target
        goal = min(max(goal, 0.25 * self.target), 2.0 * self.target)
        share = sum(self.recent) / len(self.recent)
        move = self.step * min(max((goal - share) / goal, -1.0), 1.0)
        if self.losing:
            move = min(move, -0.5 * self.step)
        self.m = min(max(self.m + move, self.m_min), self.m_max)

    def price_all(self, orders, market, portfolio):
        self.now = market.get("interval_id") or 0
        for o in orders:
            self.pending.setdefault(o["order_id"], self.now)
        for oid, iid in list(self.pending.items()):                     # no result two intervals on: lost
            if iid <= self.now - 2:
                self.resolve(oid)
        if self.now >= self.guard_interval:
            floor = self.pnl_floor * min(self.now / self.session_intervals, 1.0)
            self.losing = float(portfolio.get("pnl", 0.0)) < floor
        self.kappa_order, self.kappa_notional = self.base[0] * self.m, self.base[1] * self.m
        return super().price_all(orders, market, portfolio)

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if fill.get("source") == "customer" and fill.get("order_id"):
                self.wins.add(fill["order_id"])
        except Exception:
            pass

    def on_customer_result(self, result):
        try:
            if result.get("traded"):
                self.wins.add(result.get("order_id"))
            if result.get("status") is None:       # live may send only "traded": round1 reads result["status"]
                result = {**result, "status": "filled" if result.get("traded") else "expired"}   # (a loss is
                # learnt as EXPIRED either way: no rival price is known)
        except Exception:
            pass
        super().on_customer_result(result)
        try:
            self.resolve(result.get("order_id"))
        except Exception:
            pass


# ---- evolvable rational dealer (evo_bot, 19 Oct) ---------------------------------------------------------
# One family that spans every style we have tested, so co-evolution can move between them:
#   flow leader (t21f30, t21lean)   controller=True, target ~0.21, pnl_floor ~30
#   profit-first + some flow        controller=False, m0 ~1.5, ticks 1 (us_k150_tick)
#   pure profit                     controller=False, m0 ~1 (us_real)
# and it is rational by construction:
#   - hard floor: after guard_interval, PnL below 0 (always) or below pnl_floor's pace (hard_floor=True) stops
#     all flow spending at once (appetite 0: round1's pure core), not step by step, until PnL recovers;
#   - war brake: when the share controller sits at war_m or above for war_patience steers while still short of
#     its goal, the flow is contested: the bot drops to profit mode (target war_target, appetite at most
#     war_m_max) for the rest of the session. It fights a flow war only while that pays.
# Other settings: lean (t21lean's cheaper flow: full orders bonus only on small lots, full volume bonus only on
# fills that reduce our risk), ticks (quote this many ticks more aggressively than the computed price) and
# k_mult (scales round1's base flow bonus).
_Target = Dealer


class Dealer(_Target):
    def __init__(self, target=0.21, pnl_floor=30.0, controller=True, m0=1.5, m_max=8.0, step=0.4,
                 hard_floor=False, war_m=99.0, war_patience=6, war_target=0.05, war_m_max=1.5,
                 lean=False, small_lot=2.0, adverse_share=0.25, ticks=0, k_mult=1.0, **kwargs):
        super().__init__(target=target, pnl_floor=pnl_floor, m0=m0, m_max=m_max, step=step, **kwargs)
        self.base = (self.base[0] * k_mult, self.base[1] * k_mult)
        self.controller, self.hard_floor = bool(controller), bool(hard_floor)
        self.war_m, self.war_patience = float(war_m), int(war_patience)
        self.war_target, self.war_m_max = float(war_target), float(war_m_max)
        self.lean, self.small_lot, self.adverse_share = bool(lean), float(small_lot), float(adverse_share)
        self.ticks = int(ticks)
        self.m_fixed = float(m0)
        self.war, self.war_count, self.below_zero = False, 0, False

    def steer(self):
        if not self.controller:
            return                                       # fixed appetite m0
        left = max(self.n_expected - self.n_total, self.every)
        goal = (self.target * self.n_expected - self.n_won) / left
        goal = min(max(goal, 0.25 * self.target), 2.0 * self.target) if self.target > 0 else 0.0
        share = sum(self.recent) / len(self.recent)
        if not self.war and self.m >= self.war_m and share < goal:
            self.war_count += 1
            if self.war_count >= self.war_patience:      # contested flow: stop fighting for it
                self.war = True
                self.target = self.war_target
                self.m_max = min(self.m_max, self.war_m_max)
                self.m = min(self.m, self.war_m_max)
        else:
            self.war_count = 0
        super().steer()

    def price_all(self, orders, market, portfolio):
        now = market.get("interval_id") or 0
        pnl = float(portfolio.get("pnl", 0.0) or 0.0)
        floor = self.pnl_floor * min(now / self.session_intervals, 1.0)
        self.below_zero = now >= self.guard_interval and pnl < 0.0
        hard = self.below_zero or (self.hard_floor and now >= self.guard_interval and pnl < floor)
        if not self.controller:                          # fixed appetite, off while the floor is hit
            self.m = 0.0 if hard else self.m_fixed
        elif hard:                                       # rational: never pay for flow while losing
            self.m = min(self.m, 0.0)
        return super().price_all(orders, market, portfolio)

    def flow_value(self, qty, x, mult, inv):
        if not self.lean:
            return super().flow_value(qty, x, mult, inv)
        orders = self.flow[0] * min(1.0, self.small_lot / max(qty, 1e-9))
        notional = self.flow[1] * qty * x * mult * (1.0 if inv > 0 else self.adverse_share)
        return orders + notional

    def best_quote(self, o, x, gift, pos, exposure, market):
        price, pwin = super().best_quote(o, x, gift, pos, exposure, market)
        if price is None or self.ticks <= 0:
            return price, pwin
        tick = market["products"][o["product_id"]]["tick_size"]
        shaded = price - self.ticks * tick if o["side"] == "BUY" else price + self.ticks * tick
        if shaded <= 0:
            return price, pwin
        return round_quote(shaded, tick, o["side"]), pwin


# ---- round 2 (directed, 19 Oct): read the field, and let the war brake release ---------------------------------
# Round 1 showed no setting wins every field: the war brake and cheap-flow aiming win flow wars and the population
# against itself, but lose where flow is cheap, because the brake stays on for the rest of the session. So:
#   - field reading: every RFQ a rival wins shows its price. Its edge over fair value (sign x (price - exchange) +
#     gift, the same measure round1's win curves use) tells how hard the field fights: rivals paying through fair
#     = a flow war, rivals keeping a markup = cheap flow. adaptive=True sets the share target from the recent mean
#     edge: target_lo at or below edge_lo, target_hi at or above edge_lo + edge_width, linear in between.
#   - brake release: brake_reset=True ends war mode (back to the original target and appetite cap) once the mean
#     rival edge is back above edge_lo + edge_width, i.e. the war is over.
_Evo1 = Dealer


class Dealer(_Evo1):
    def __init__(self, adaptive=False, target_lo=0.05, target_hi=0.21, edge_lo=0.0, edge_width=0.04, edge_n=30,
                 brake_reset=False, sigma=1.0, **kwargs):   # sigma: the search's own step size, unused here
        super().__init__(**kwargs)
        self.adaptive, self.brake_reset = bool(adaptive), bool(brake_reset)
        self.target_lo, self.target_hi = float(target_lo), float(target_hi)
        self.edge_lo, self.edge_hi = float(edge_lo), float(edge_lo) + float(edge_width)
        self.edge_n, self.edges = int(edge_n), []
        self.target0, self.m_max0 = self.target, self.m_max

    def field_edge(self):
        return sum(self.edges) / len(self.edges) if len(self.edges) >= 8 else None

    def steer(self):
        e = self.field_edge()
        if e is not None and self.controller:
            if self.war and self.brake_reset and e >= self.edge_hi:      # the war is over: fight for flow again
                self.war, self.war_count = False, 0
                self.target, self.m_max = self.target0, self.m_max0
            if self.adaptive and not self.war:
                w = min(max((e - self.edge_lo) / max(self.edge_hi - self.edge_lo, 1e-6), 0.0), 1.0)
                self.target = self.target_lo + w * (self.target_hi - self.target_lo)
        super().steer()

    def on_customer_result(self, result):
        try:
            ref = self.refs.get(result.get("order_id"))
            if (ref is not None and result.get("status") == "filled" and not result.get("traded")
                    and result.get("price") is not None):
                _, x, gift, side, pid, ours, pwin = ref
                sign = 1.0 if side == "BUY" else -1.0
                self.edges.append(sign * (float(result["price"]) - x) + gift)
                if len(self.edges) > self.edge_n:
                    self.edges.pop(0)
        except Exception:
            pass
        super().on_customer_result(result)


# ---- evolved settings (co-evolution round 2 at 12-interval sessions, member #166, 20 Oct) -----------------------
# r2i_2: fixed flow appetite 6x (m0 3 x k_mult 2), lean on (full bonus only for small lots and for trades that cut
# inventory risk), 2 ticks of shading, flow buying off while the session's PnL is below zero (from interval 2).
# Settings in 12-interval units. Dealer() with no arguments plays them; any argument passed still overrides them.
_EVOLVED = {'controller': False, 'lean': True, 'hard_floor': False, 'target': 0.3, 'pnl_floor': 0.5872499999999999, 'm0': 3.0, 'm_max': 4.7369, 'war_m': 7.9889, 'war_patience': 11, 'war_target': 0.0, 'war_m_max': 2.2913, 'ticks': 2, 'k_mult': 2.0, 'adaptive': False, 'brake_reset': False, 'target_lo': 0.139, 'target_hi': 0.1804, 'edge_lo': -0.05, 'edge_width': 0.05, 'edge_n': 8, 'session_intervals': 12, 'guard_interval': 2, 'warmup': 3, 'every': 1, 'window': 9}
_EvoBase = Dealer


class Dealer(_EvoBase):
    def __init__(self, **kwargs):
        super().__init__(**{**_EVOLVED, **kwargs})

