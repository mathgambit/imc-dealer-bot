"""Round 2 dealer: a DP spread-book bot, with the joint allocation charged the exact fees of the product trades it
implies, plus a Thompson-sampling correction of its win curves (at the end of the file).

Three DP spread books, marginal-value RFQ pricing, learned rival curves, budgeted flow.
Change from the snapshot: allocate() charged each book its own cost (C 0.04, D 0.04, E 0.07), but book moves
net at the product level (moving xE and xC together leaves the C position unchanged), so per-book costs
overstate joint trades. allocate() now prices a candidate (xC, xD, xE) by the fees of the A-E trades it needs.

Products (r2_settlement_rules.csv): A, B settle at last price; C = 2A, D = 2B, E = C + D. On the exchange
C, D and E trade near those values with gaps that revert to zero:
    gC = C - 2A,  gD = D - 2B,  gE = E - C - D    independent AR(1), half-life ~10 updates, sd ~0.10
(parameters estimated from the provided data)
A, B are driftless random walks; customers are uninformed (R1: customer side x future move ~ 0).

Books (spread units x): holdings E = xE, C = xC - xE, D = xD - xE, A = -2 xC, B = -2 xD, so the root
deltas A + 2C + 2E and B + 2D + 2E are zero by construction (S6: delta-neutral every update, no pre-hedge).

S1  Each book has a finite-horizon DP over (x, g): per update reward x'(g' - g) minus fees per spread unit,
    terminal settlement at g = 0 with end-limit penalties. Q tables are solved at start-up; the max over
    trades uses an L1 distance transform (O(n) per stage). Every update the three books' targets are chosen
    jointly under the shared C/D holding limits by enumerating xE (exact for this coupling).
S2  An RFQ fill is worth  q * (fair-anchored markup)  plus the change in the books' DP values, minus the fees
    of hedging its root delta (Avellaneda-Stoikov reservation price with the DP value as inventory value).
S3  P(win | improvement u) comes from rivals' winning improvements, observed on every RFQ result, modelled as
    U* = beta * m + r  (m = how far the reference is off fair in the customer's favour; beta ~ 0 for
    reference-pricing rivals, ~ 1 for fair-pricing ones; r from an empirical CDF per lot size).
S4/5 Flow bonus per order and per unit notional, scaled down while the projected end PnL (mark + DP value)
    nears a floor, and down once our lead in that flow ranking is clear. Pending wins of this interval are
    netted into inventory (expected fills) so 50 RFQs cannot all pile onto one side.
S8  In the closing window the joint allocation uses the end-of-session limits; the last update trades at
    the settlement prices, so closing spread positions there is riskless.

Allowed imports only (stdlib, numpy, rfq.sdk). Every callback is wrapped so it never raises.
"""
ROUND = "round2"          # the round this bot is for
import math
from collections import defaultdict, deque

import numpy as np

from rfq.sdk import round_quote

BOOKS = ("C", "D", "E")
# Per unit of each product: the change in book units (xC, xD, xE) and in root deltas (dA, dB).
BOOK_DELTA = {"A": (0, 0, 0), "B": (0, 0, 0), "C": (1, 0, 0), "D": (0, 1, 0), "E": (1, 1, 1)}
ROOT_DELTA = {"A": (1, 0), "B": (0, 1), "C": (2, 0), "D": (0, 2), "E": (2, 2)}
R1_IMPROVE = {2: 0.14, 4: 0.10, 10: 0.055}         # R1 winning improvement per unit, late session
# r2_exchange.py specs, used to solve the DP in the constructor (10 s start-up budget, not the 1 s call limit).
R2_END = {"A": 50, "B": 50, "C": 25, "D": 25, "E": 20}
R2_SPECS = {p: {"max_long": n, "max_short": n, "interval_max_long": 2 * n, "interval_max_short": 2 * n,
                "breach_penalty_per_unit": pen, "fee_per_unit": fee}
            for (p, n), pen, fee in zip(R2_END.items(), (1.0, 0.5, 2.0, 1.0, 3.0), (0.01, 0.01, 0.02, 0.02, 0.03))}
SPEC_KEYS = ("max_long", "interval_max_long", "breach_penalty_per_unit", "fee_per_unit")


def fair_values(pr):
    a, b = pr["A"], pr["B"]
    return {"A": a, "B": b, "C": 2 * a, "D": 2 * b, "E": 2 * a + 2 * b}


def gaps(pr):
    return {"C": pr["C"] - 2 * pr["A"], "D": pr["D"] - 2 * pr["B"], "E": pr["E"] - pr["C"] - pr["D"]}


def l1_envelope(Q, c):
    """M[x] = max_x' Q[x'] - c |x - x'| along axis 0 (two passes)."""
    M = Q.copy()
    for i in range(1, len(M)):
        np.maximum(M[i], M[i - 1] - c, out=M[i])
    for i in range(len(M) - 2, -1, -1):
        np.maximum(M[i], M[i + 1] - c, out=M[i])
    return M


class Book:
    """Finite-horizon DP for one OU gap. Q[k][x', g] = value of holding x' after deciding at stage k."""

    def __init__(self, L, cost, end_limit, penalty, stages, phi, sd, ngrid=61):
        self.L, self.c = int(L), cost
        self.X = np.arange(-self.L, self.L + 1, dtype=float)
        self.G = np.linspace(-4 * sd, 4 * sd, ngrid)
        e = sd * math.sqrt(1 - phi * phi)
        edges = np.concatenate(([-np.inf], (self.G[:-1] + self.G[1:]) / 2, [np.inf]))
        z = (edges[None, :] - phi * self.G[:, None]) / e
        cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
        P = np.diff(cdf, axis=1)                                  # P[i, j] = P(g' = G[j] | g = G[i])
        drift = P @ self.G - self.G                               # E[g' - g | g]
        V = -self.X[:, None] * self.G[None, :] - penalty * np.maximum(np.abs(self.X) - end_limit, 0)[:, None]
        Q = [None] * stages
        Q[-1] = V.astype(np.float32)                              # last update trades at settlement prices
        for k in range(stages - 2, -1, -1):
            Vn = l1_envelope(np.asarray(Q[k + 1], dtype=float), cost)
            Qk = self.X[:, None] * drift[None, :] + Vn @ P.T
            Q[k] = Qk.astype(np.float32)
        self.Q, self.dg = Q, self.G[1] - self.G[0]

    def gi(self, g):
        return int(min(max(round((g - self.G[0]) / self.dg), 0), len(self.G) - 1))

    def row(self, k, g):
        """Q at stage k over x' for the current gap (linear interpolation in g)."""
        Qk, G = self.Q[k], self.G
        j = (g - G[0]) / self.dg
        if j <= 0:
            return Qk[:, 0].astype(float)
        if j >= len(G) - 1:
            return Qk[:, -1].astype(float)
        j0 = int(j); w = j - j0
        return (1 - w) * Qk[:, j0] + w * Qk[:, j0 + 1]

    def value(self, q_row, x):
        """V(x) = max_x' Q(x') - c|x - x'| for one x (x may be off-grid: clamp and charge the way back)."""
        xi = int(round(x))
        extra = 0.0
        if abs(xi) > self.L:
            extra = -self.c * (abs(xi) - self.L)
            xi = self.L if xi > 0 else -self.L
        return float(np.max(q_row - self.c * np.abs(self.X - xi))) + extra


class Dealer:
    def __init__(self, intervals=20, updates_per_interval=10, closing_updates=4, phi=0.5 ** 0.1, gap_sd=0.10,
                 bonus_order=0.30, bonus_notional=0.00005, pnl_floor=15.0, floor_soft=15.0,
                 lead_margin=0.25, lead_floor=0.2, max_improve=0.40, window=60, risk_per_unit=0.0,
                 flow=True, prehedge=False, accept=(0.03, 0.30), cost_mult=1.0):
        self.intervals, self.upi, self.close_n = intervals, updates_per_interval, closing_updates
        self.K = intervals * updates_per_interval + closing_updates
        self.phi, self.sd = phi, gap_sd
        self.bonus_order, self.bonus_notional = bonus_order, bonus_notional
        self.pnl_floor, self.floor_soft = pnl_floor, floor_soft
        self.lead_margin, self.lead_floor = lead_margin, lead_floor
        self.max_improve, self.window, self.risk = max_improve, window, risk_per_unit
        self.flow, self.prehedge = flow, prehedge
 
        self.cost_mult = cost_mult            # DP trade cost x this: shades for churn the per-book DP doesn't see
        self.accept = accept                  # customer limit offset ~ U(lo, hi) from the reference (kit demo)
        self.books = None
        self.v0 = None
        self.closing_seen = 0
        self.last_version = None
        self.orders = {}                      # order_id -> (side, product, qty, interval)
        self.match_px = {}                    # interval -> latest prices seen while its RFQs were open
        self.resid = defaultdict(lambda: deque(maxlen=window))   # size -> residual improvements
        self.reg = [0.0, 0.0, 0.0]            # OLS sums for beta: sum m*u, sum m*m, count
        self.wins = defaultdict(lambda: [0, 0.0])                 # dealer -> [orders, notional]
        self.setup({"products": R2_SPECS})
        self.me = None
        self.my_quotes = {}                   # order_id -> (improvement we quoted, its pwin)
        self.exp_root = (0.0, 0.0)            # expected root delta of our live quotes' fills
        self.cal = [20.0, 20.0]               # realised wins, predicted wins (pre-hedge calibration)

    # ---------------------------------------------------------------------------------------------- setup
    def ensure(self, market):
        """Re-solve only if the live specs differ from the ones the DP was built with."""
        spec = market.get("products", {})
        sig = tuple((p, tuple(spec[p].get(k) for k in SPEC_KEYS)) for p in sorted(spec))
        if self.books is None or (sig != self.spec_sig and all(p in spec for p in R2_END)):
            self.setup(market)

    def setup(self, market):
        spec = market["products"]
        self.spec_sig = tuple((p, tuple(spec[p].get(k) for k in SPEC_KEYS)) for p in sorted(spec))
        lim = lambda p, k: float(spec[p].get(k, spec[p].get("max_long", 50)) or 50)
        fee = lambda p: float(spec[p].get("fee_per_unit", 0.0))
        pen = lambda p: float(spec[p].get("breach_penalty_per_unit", 0.0))
        self.lim_int = {p: lim(p, "interval_max_long") for p in spec}
        self.lim_end = {p: lim(p, "max_long") for p in spec}
        self.fee = {p: fee(p) for p in spec}
        cost = {"C": fee("C") + 2 * fee("A"), "D": fee("D") + 2 * fee("B"), "E": fee("E") + fee("C") + fee("D")}
        cost = {b: c * self.cost_mult for b, c in cost.items()}
        Lb = {"C": min(self.lim_int["C"], self.lim_int["A"] / 2), "D": min(self.lim_int["D"], self.lim_int["B"] / 2),
              "E": self.lim_int["E"]}
        Le = {"C": self.lim_end["C"], "D": self.lim_end["D"], "E": self.lim_end["E"]}
        self.books = {b: Book(Lb[b], cost[b], Le[b], pen(b), self.K, self.phi, self.sd) for b in BOOKS}
        self.cost = cost

    def stage(self, market):
        v = int(market.get("price_version", 0))
        if self.v0 is None:
            self.v0 = v
        if market.get("closing"):
            if v != self.last_version:
                self.closing_seen += 1
            self.last_version = v
            return self.K - self.close_n + min(self.closing_seen - 1, self.close_n - 1)
        self.last_version = v
        return int(min(max(v - self.v0, 0), self.K - self.close_n - 1))

    # ---------------------------------------------------------------------------------------- books state
    @staticmethod
    def book_units(pos):
        e = pos.get("E", 0.0)
        return {"C": pos.get("C", 0.0) + e, "D": pos.get("D", 0.0) + e, "E": e}

    def allocate(self, k, g, pos, closing):
        """Joint targets (xC, xD, xE) maximising sum of Q minus the exact fees of the product trades they need
        (E = xE, C = xC - xE, D = xD - xE, A = -2 xC, B = -2 xD), s.t. |xC - xE| <= HC, |xD - xE| <= HD."""
        bk, f = self.books, self.fee
        HC = self.lim_end["C"] if closing else self.lim_int["C"]
        HD = self.lim_end["D"] if closing else self.lim_int["D"]
        XE = bk["E"].X[:, None]
        q = {p: pos.get(p, 0.0) for p in ("A", "B", "C", "D", "E")}
        tot = bk["E"].row(k, g["E"]) - f.get("E", 0.0) * np.abs(bk["E"].X - q["E"])
        best = {}
        for b, root, H in (("C", "A", HC), ("D", "B", HD)):
            X = bk[b].X[None, :]
            v = (bk[b].row(k, g[b])[None, :] - f.get(b, 0.0) * np.abs(X - XE - q[b])
                 - f.get(root, 0.0) * np.abs(-2 * X - q[root]))
            v = np.where(np.abs(X - XE) <= H + 1e-9, v, -np.inf)
            j = np.argmax(v, axis=1)
            best[b] = (j, v[np.arange(len(j)), j])
            tot = tot + best[b][1]
        ie = int(np.argmax(tot))
        return {"C": int(bk["C"].X[best["C"][0][ie]]), "D": int(bk["D"].X[best["D"][0][ie]]), "E": int(bk["E"].X[ie])}

    # -------------------------------------------------------------------------------------------- hedging
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        pr = market["prices"]
        if not all(p in pr for p in ("A", "B", "C", "D", "E")):
            return []
        self.ensure(market)
        k = self.stage(market)
        pos = {p: float(q) for p, q in portfolio["positions"].items()}
        closing = bool(market.get("closing"))
        x = self.allocate(k, gaps(pr), pos, closing)
        tgt = {"E": x["E"], "C": x["C"] - x["E"], "D": x["D"] - x["E"], "A": -2 * x["C"], "B": -2 * x["D"]}
        if self.prehedge and not closing and k % self.upi == self.upi - 1:
            # Matching tick: matching uses this tick's prices, and fills are only hedged one move later,
            # so offset the expected root delta of our live quotes now (both roots, never one leg alone).
            for p, d in zip(("A", "B"), self.exp_root):
                lim = self.lim_int.get(p, 100.0)
                tgt[p] = max(-lim, min(lim, tgt[p] - int(round(d))))
        out = []
        for p in ("E", "C", "D", "A", "B"):                # formula legs first, roots absorb the delta
            q = int(round(tgt[p] - pos.get(p, 0.0)))
            if q and market["products"][p].get("tradable_against_exchange", True):
                out.append((p, "BUY" if q > 0 else "SELL", abs(q)))
        return out

    # -------------------------------------------------------------------------------------------- quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def win_curve(self, size, m, u_grid):
        """P(rivals' best improvement < u) for each u in u_grid, given misprice m in the customer's favour."""
        beta = self.beta()
        r = self.resid[size]
        if len(r) < 15:                                   # prior: R1 field, ramped over the session
            ramp = 0.35 + 0.65 * min(1.0, (self.interval - 1) / max(self.intervals / 2, 1))
            mu, s = R1_IMPROVE.get(size, 0.08) * ramp * 1.05, 0.03
            z = (u_grid - beta * m - mu) / s
            return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))) * self.p_accept(u_grid)
        arr = np.sort(np.fromiter(r, float))
        lo = np.searchsorted(arr, u_grid - beta * m - 1e-9, side="left")
        hi = np.searchsorted(arr, u_grid - beta * m + 1e-9, side="right")
        return (lo + 0.5 * (hi - lo)) / len(arr) * self.p_accept(u_grid)

    def p_accept(self, u_grid):
        """P(customer's hidden limit allows improvement u): the quote may be at most `offset` worse than the
        reference, offset ~ U(lo, hi); paying the customer (u >= 0) is always accepted."""
        lo, hi = self.accept
        return np.clip((hi + u_grid) / max(hi - lo, 1e-9), 0.0, 1.0)

    def beta(self):
        smu, smm, n = self.reg
        if n < 30 or smm < 1e-6:
            return 0.0
        return float(min(max(smu / smm, 0.0), 1.0))

    def flow_scale(self, k, g, pos, pnl):
        """Budget throttle in [0, 1]: projected end PnL = mark + DP value of the books from here."""
        x = self.book_units(pos)
        proj = pnl + sum(self.books[b].value(self.books[b].row(min(k, self.K - 1), g[b]), x[b]) for b in BOOKS)
        return min(max((proj - self.pnl_floor) / self.floor_soft, 0.0), 1.0)

    def contest(self, which):
        mine = self.wins[self.me][which] if self.me else 0.0
        rivals = [v[which] for d, v in self.wins.items() if d != self.me]
        best = max(rivals) if rivals else 0.0
        total = sum(v[which] for v in self.wins.values()) or 1.0
        lead = (mine - best) / total
        return min(max(1.0 - lead / self.lead_margin, self.lead_floor), 1.0)

    def _quote(self, orders, market, portfolio):
        pr = market["prices"]
        if not orders or not all(p in pr for p in ("A", "B", "C", "D", "E")):
            return {}
        self.ensure(market)
        k = self.stage(market)
        self.interval = int(market.get("interval_id", 1))
        self.match_px[self.interval] = dict(pr)
        fv, g = fair_values(pr), gaps(pr)
        pos = {p: float(q) for p, q in portfolio["positions"].items()}
        x = self.book_units(pos)
        rows = {b: self.books[b].row(min(k + 1, self.K - 1), g[b]) for b in BOOKS}
        scale = self.flow_scale(k, g, pos, float(portfolio.get("pnl", 0.0))) if self.flow else 0.0
        b_order = self.bonus_order * scale * self.contest(0)
        b_notional = self.bonus_notional * scale * self.contest(1)
        u_grid = np.round(np.arange(-0.30, self.max_improve + 1e-9, 0.01), 2)
        out = {}
        exp_x = dict(x)                                     # inventory incl. expected fills of earlier RFQs
        exp_d = [0.0, 0.0]
        cal = min(max(self.cal[0] / max(self.cal[1], 1e-9), 0.5), 2.0)
        for o in orders:
            oid, p, side, q = o["order_id"], o["product_id"], o["side"], float(o["quantity"])
            self.orders[oid] = (side, p, q, self.interval)
            if p not in fv:
                continue
            d = -q if side == "BUY" else q                  # our signed fill
            dv = 0.0
            for b, w in zip(BOOKS, BOOK_DELTA[p]):
                if w:
                    dv += self.books[b].value(rows[b], exp_x[b] + d * w) - self.books[b].value(rows[b], exp_x[b])
            ra, rb = ROOT_DELTA[p]
            hedge_fee = abs(d) * (ra * self.fee.get("A", 0) + rb * self.fee.get("B", 0))
            # surplus vs the exchange mark for improvement u: -q u + change in book DP value - hedge fees.
            # The DP value already carries each book's convergence to fair (-x g), so a fill on the rich
            # side of a gap is worth up to that gap without a separate misprice term.
            base = dv - hedge_fee - self.risk * q
            m_cust = (pr[p] - fv[p]) * (1 if side == "BUY" else -1)   # misprice in the customer's favour
            pwin = self.win_curve(int(q), m_cust, u_grid)
            bonus = b_order + b_notional * q * pr[p]
            ev = pwin * (base - q * u_grid + bonus)
            j = int(np.argmax(ev))
            if ev[j] <= 0:
                out[oid] = None
                self.my_quotes.pop(oid, None)
                continue
            u = float(u_grid[j])
            tick = market["products"][p].get("tick_size", 0.01)
            price = pr[p] - u if side == "BUY" else pr[p] + u
            out[oid] = round_quote(price, tick, side)
            self.my_quotes[oid] = (u, float(pwin[j]))
            for b, w in zip(BOOKS, BOOK_DELTA[p]):
                exp_x[b] += pwin[j] * d * w
            exp_d[0] += min(pwin[j] * cal, 1.0) * d * ra
            exp_d[1] += min(pwin[j] * cal, 1.0) * d * rb
        self.exp_root = (exp_d[0], exp_d[1])
        return out

    # ----------------------------------------------------------------------------------------- learning
    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            info = self.orders.pop(oid, None)
            mine = self.my_quotes.pop(oid, None)
            if mine:
                self.cal[0] = 0.98 * self.cal[0] + (1.0 if result.get("traded") else 0.0)
                self.cal[1] = 0.98 * self.cal[1] + mine[1]
            if result.get("traded"):
                self.me = result.get("winner") or self.me
            if not info:
                return
            side, p, q, interval = info
            if result.get("status") != "filled" or result.get("price") is None:
                # Expired while we did not quote: no rival quoted inside the customer's limit. Record a rival
                # best far below anything we quote, so P(win) rises when competitors go quiet (budget-stopped).
                # If we quoted, the customer's limit rejected us: that says nothing about rivals.
                if not mine:
                    self.resid[int(q)].append(-1.0)
                return
            pr = self.match_px.get(interval)
            if not pr:
                return
            ref = pr[p]
            u = (ref - result["price"]) if side == "BUY" else (result["price"] - ref)
            m = (ref - fair_values(pr)[p]) * (1 if side == "BUY" else -1)
            winner = result.get("winner") or "?"
            self.wins[winner][0] += 1
            self.wins[winner][1] += q * result["price"]
            if result.get("traded"):
                # Our win only says rivals' best was below our improvement: record it just below (a
                # conservative stand-in for a censored observation), so pwin stays calibrated when we win a lot.
                if mine:
                    self.resid[int(q)].append(mine[0] - 0.01 - self.beta() * m)
                return
            self.reg[0] += m * u; self.reg[1] += m * m; self.reg[2] += 1
            self.resid[int(q)].append(u - self.beta() * m)
        except Exception:
            pass


# =====================================================================================================================
# Thompson-sampling variant v2 (25 Oct): the DP bot above, plus a learned shift a of its win curve, fitted to our own
# quotes' outcomes: P_true(win | u) = curve(u + a) (a > 0: we win more often than the curve says, so we can pay less).
# Versus v1:
#   - six shifts, one per (roots A/B or formulas C/D/E) x lot size (2, 4, 10), not one per size;
#   - each quote's outcome is scored against the curve as it was when we quoted (stored then), not as it is later;
#   - each outcome counts ts_weight of an observation (quotes in one interval face the same rivals, so they are not
#     independent), and before each interval the belief widens by ts_drift (the shift may move), so it never locks;
#   - quotes draw a shift at random only up to interval ts_sample_until, then use the belief's mean;
#   - fail-safe: any error in this code switches it off for the rest of the session (the bot above, unchanged).
# ts_on=False is the bot above, unchanged.
# =====================================================================================================================
_Base = Dealer
TS_GRID = np.round(np.arange(-0.10, 0.1001, 0.01), 3)
TS_KIND = {"A": "root", "B": "root", "C": "formula", "D": "formula", "E": "formula"}


class _Rec(dict):
    """The orders dict of the bot above, also remembering the order being priced (set just before its win curve)."""

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        self.cur = (key, value)


class Dealer(_Base):
    def __init__(self, bonus_order=0.20, bonus_notional=0.0002, ts_on=True, ts_prior_sd=0.05, ts_weight=0.3, ts_drift=0.01,
                 ts_sample_until=3, ts_rand=20261025, **kw):
        super().__init__(bonus_order=bonus_order, bonus_notional=bonus_notional, **kw)
        self.ts_on, self.ts_weight, self.ts_sample_until = ts_on, ts_weight, ts_sample_until
        lp = -0.5 * (TS_GRID / ts_prior_sd) ** 2
        self.ts_logpost = {(k, s): lp - lp.max() for k in ("root", "formula") for s in (2, 4, 10)}
        r = int(math.ceil(4 * ts_drift / 0.01))
        z = np.arange(-r, r + 1) * 0.01 / max(ts_drift, 1e-9)
        self.ts_kern = np.exp(-0.5 * z * z) / np.exp(-0.5 * z * z).sum() if ts_drift > 0 else np.array([1.0])
        self.ts_iid = None
        self.ts_cls = {}                                  # order_id -> (class, size, m) of the quote being priced
        self.ts_pending = {}                              # order_id -> (class, curve at u + each shift, when quoted)
        self.ts_rng = np.random.default_rng(ts_rand)      # fixed: the same inputs give the same quotes
        self.ts_quoting = False
        self.orders = _Rec(self.orders)

    def ts_fail(self):
        self.ts_on, self.ts_quoting = False, False

    def ts_prob(self, cls):
        lp = self.ts_logpost[cls]
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def win_curve(self, size, m, u_grid):
        if not (self.ts_on and self.ts_quoting):
            return _Base.win_curve(self, size, m, u_grid)
        try:
            oid, (side, p, q, _) = self.orders.cur
            cls = (TS_KIND[p], int(size))
            if cls not in self.ts_logpost:
                return _Base.win_curve(self, size, m, u_grid)
            post = self.ts_prob(cls)
            if (self.ts_iid or 1) <= self.ts_sample_until:
                a = float(self.ts_rng.choice(TS_GRID, p=post))
            else:
                a = float((post * TS_GRID).sum())
            self.ts_cls[oid] = (cls, int(size), m)
            return _Base.win_curve(self, size, m, np.asarray(u_grid) + a)
        except Exception:
            self.ts_fail()
            return _Base.win_curve(self, size, m, u_grid)

    def _quote(self, orders, market, portfolio):
        try:
            iid = int(market.get("interval_id", 1) or 1)
            if iid != self.ts_iid:
                if self.ts_iid is not None and len(self.ts_kern) > 1:     # the shift may have moved: widen
                    r = len(self.ts_kern) // 2
                    for cls in self.ts_logpost:
                        p = np.pad(self.ts_prob(cls), r, mode="edge")
                        p = np.convolve(p, self.ts_kern, mode="valid")
                        self.ts_logpost[cls] = np.log(p / p.sum() + 1e-300)
                self.ts_iid = iid
        except Exception:
            self.ts_fail()
        self.ts_quoting = self.ts_on
        self.ts_cls = {}
        try:
            out = _Base._quote(self, orders, market, portfolio)
        finally:
            self.ts_quoting = False
        if self.ts_on:
            try:
                for oid, (cls, size, m) in self.ts_cls.items():
                    mine = self.my_quotes.get(oid)
                    if out.get(oid) is None or mine is None:
                        self.ts_pending.pop(oid, None)
                        continue
                    pv = np.asarray(_Base.win_curve(self, size, m, mine[0] + TS_GRID), dtype=float)
                    self.ts_pending[oid] = (cls, np.clip(pv, 1e-4, 1 - 1e-4))
            except Exception:
                self.ts_fail()
        return out

    def on_customer_result(self, result):
        try:
            rec = self.ts_pending.pop(result.get("order_id"), None)
            if rec is not None and self.ts_on:
                cls, p = rec
                y = 1.0 if result.get("traded") else 0.0
                self.ts_logpost[cls] = self.ts_logpost[cls] + self.ts_weight * (y * np.log(p) + (1 - y) * np.log1p(-p))
        except Exception:
            self.ts_fail()
        return _Base.on_customer_result(self, result)
