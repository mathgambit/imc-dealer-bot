"""Round 3 dealer: informed-flow position plan + notional-led customer flow with clearly positive PnL.

Design:
  * exact bookkeeping of every informed RFQ's pending push (C pushes split half to A, half to B);
  * per-product dynamic programme over positions to the end of the session, with the real
    penalty timing (interval checks only, exchange trades cannot widen a breach, customer fills can),
    the end limits at settlement and C settling at A + B (gap expected to vanish at the end);
  * every customer fill is valued as the change in the plan's value plus the cash received;
  * rival best quotes learnt from the public results (censored when we win);
  * quotes maximise P(win) x (fill value + points value of the order and its notional).
"""
import math
import time

import numpy as np

INFORMED = frozenset(("B7TR", "FK5S", "H3VN", "VG2P"))
KAPPA = 0.0015
PUSH_LEN = 200
PHI = 0.5 ** 0.1
PRODUCTS = ("A", "B", "C")
FEE = {"A": 0.01, "B": 0.01, "C": 0.02}
PEN = {"A": 1.0, "B": 0.5, "C": 1.5}
END_LIM = {"A": 50, "B": 50, "C": 25}
NEG = -1e18

# Offline sample of (our break-even edge, best rival edge - break-even, censored, size), fitted on simulated fields.
PRIOR = (
    (-0.025,-0.142,0,2), (0.017,-0.081,0,4), (-0.017,-0.049,0,10), (0.014,-0.155,0,2), (0.017,-0.061,0,10), (0.005,-0.149,0,2),
    (0.023,-0.068,0,10), (0.021,-0.064,0,10), (-0.167,0.006,0,10), (-0.167,0.006,0,10), (-0.06,-0.04,0,4), (0.018,-0.149,0,2),
    (-0.056,-0.043,0,4), (-0.028,-0.037,0,10), (0.023,-0.081,0,4), (-0.027,-0.035,0,10), (-0.014,-0.148,0,2), (0.036,-0.109,0,4),
    (0.014,-0.062,0,10), (0.265,-0.36,0,2), (0.036,-0.066,0,10), (0.035,-0.061,0,10), (-0.177,-0.067,0,10), (0.013,-0.065,0,10),
    (-0.008,-0.078,0,4), (-0.008,-0.078,0,4), (0.051,-0.128,0,2), (-0.232,-0.002,1,4), (0.01,-0.061,0,10), (-0.01,-0.139,0,2),
    (0.03,-0.094,0,4), (0.04,-0.087,0,4), (-0.03,-0.156,0,2), (0.021,-0.084,0,4), (0.039,-0.094,0,10), (-0.06,-0.127,0,2),
    (-0.06,-0.127,0,2), (0.021,-0.064,0,10), (-0.152,0.007,0,4), (0.034,-0.073,0,10), (0.034,-0.083,0,4), (0.164,-0.261,0,2),
    (0.068,-0.116,0,10), (-0.326,-0.007,0,10), (-0.199,-0.006,0,10), (0.256,-0.354,0,2), (-0.256,-0.016,0,4), (0.157,-0.212,0,4),
    (0.055,-0.092,0,10), (0.004,-0.151,0,2), (0.036,-0.084,0,4), (0.004,-0.151,0,2), (0.004,-0.061,0,10), (0.004,-0.061,0,10),
    (0.023,-0.098,0,4), (0.066,-0.075,0,10), (-0.151,-0.11,0,2), (0.255,-0.272,0,10), (0.116,-0.141,0,2), (0.116,-0.601,0,4),
    (-0.077,-0.579,0,4), (0.122,-0.161,0,4), (-0.872,0.003,0,2), (-0.457,0.001,1,2), (-0.457,0.001,0,10), (-0.802,0.001,1,10),
    (-0.519,-0.004,0,4), (0.047,-0.069,0,10), (-0.466,-0.005,0,10), (0.076,-0.067,0,10), (-0.647,-0.001,0,2), (0.242,-0.194,0,10),
    (0.05,-0.068,0,10), (-0.248,-0.097,0,2), (0.017,-0.064,0,10), (0.015,-0.062,0,10), (0.021,-0.173,0,2), (-0.021,-0.027,0,10),
    (-0.015,-0.078,0,4), (0.017,-0.074,0,4), (-0.04,-0.157,0,2), (-0.04,-0.027,0,10), (0.019,-0.137,0,2), (0.026,-0.082,0,10),
    (0.018,-0.068,0,10), (-0.097,-0.017,0,4), (-0.054,-0.046,0,4), (0.038,-0.067,0,10), (0.038,-0.127,0,2), (0.038,-0.067,0,10),
    (0.017,-0.068,0,10), (0.036,-0.105,0,4), (-0.113,-0.01,0,10), (-0.143,-0.019,0,10), (-0.143,-0.019,0,10), (-0.079,-0.032,0,4),
    (0.041,-0.141,0,2), (-0.117,-0.102,0,4), (-0.316,-0.011,0,4), (-0.162,-0.057,0,10), (-0.223,-0.082,0,4), (0.042,-0.091,0,4),
    (0.037,-0.132,0,2), (-0.117,-0.006,0,4), (0.037,-0.072,0,4), (-0.037,-0.129,0,4), (-0.117,-0.006,0,4), (0.037,-0.112,0,2),
    (0.038,-0.103,0,4), (0.013,-0.167,0,2), (0.013,-0.077,0,10), (-0.065,-0.069,0,4), (0.047,-0.143,0,2), (0.015,-0.152,0,2),
    (0.027,-0.109,0,10), (0.009,-0.091,0,4), (-0.03,-0.139,0,2), (-0.032,-0.057,0,10), (0.009,-0.091,0,4), (0.027,-0.089,0,4),
    (0.021,-0.075,0,4), (0.017,-0.151,0,2), (-0.09,-0.036,0,10), (-0.121,-0.008,0,10), (0.027,-0.119,0,10), (0.027,-0.119,0,10),
    (0.013,-0.155,0,2), (0.119,-0.217,0,2), (0.028,-0.071,0,10), (0.056,-0.104,0,10), (-0.084,-0.028,0,4), (0.096,-0.174,0,4),
    (-0.06,-0.038,0,4), (-0.06,-0.008,0,10), (0.017,-0.149,0,2), (0.017,-0.069,0,10), (-0.377,-0.313,0,4), (-0.185,-0.009,0,10),
    (0.065,-0.068,0,4), (0.087,-0.117,0,2), (-0.4,-0.168,0,10), (0.065,-0.068,0,4), (0.065,-0.068,0,10), (-0.787,-0.009,1,10),
    (-0.787,-0.029,0,2), (-0.093,-0.237,0,4), (0.026,-0.156,0,2), (-0.024,-0.066,0,4), (-0.115,-0.015,0,10), (0.02,-0.068,0,10),
    (-0.041,-0.128,0,2), (-0.046,-0.026,0,10), (-0.046,-0.046,0,4), (0.027,-0.085,0,10), (-0.046,-0.046,0,4), (0.013,-0.071,0,10),
    (-0.018,-0.145,0,2), (-0.018,-0.145,0,2), (-0.014,-0.142,0,2), (0.013,-0.081,0,4), (0.022,-0.083,0,10), (-0.003,-0.151,0,2),
    (-0.103,-0.017,0,4), (-0.15,-0.039,0,10), (0.029,-0.09,0,4), (0.034,-0.158,0,2), (0.024,-0.128,0,2), (-0.007,-0.126,0,4),
    (0.027,-0.093,0,4), (-0.046,-0.056,0,4), (-0.142,-0.012,0,10), (-0.014,-0.067,0,10), (0.014,-0.133,0,4), (-0.058,-0.07,0,4),
    (-0.012,-0.145,0,2), (-0,-0.052,0,10), (-0.012,-0.044,0,10), (-0.012,-0.075,0,4), (-0.05,-0.123,0,2), (-0.065,-0.005,0,10),
    (0.023,-0.147,0,10), (0.017,-0.067,0,10), (-0.125,0.008,0,4), (0.018,-0.07,0,10), (0.018,-0.07,0,10), (0.106,-0.217,0,2),
    (0.017,-0.147,0,2), (-0.037,-0.132,0,2), (0.028,-0.139,0,4), (0.006,-0.09,0,4), (-0.024,-0.077,0,4), (-0.016,-0.075,0,4),
    (0.018,-0.086,0,4), (-0.057,-0.045,0,4), (0.018,-0.066,0,10), (0.025,-0.133,0,2), (0.018,-0.062,0,10), (0.018,-0.142,0,2),
    (0.042,-0.107,0,4), (0.014,-0.065,0,10), (-0.031,-0.128,0,2), (-0.031,-0.028,0,10), (0.025,-0.067,0,10), (-0.403,-0.022,0,2),
    (-0.143,-0.005,0,10), (-0.403,-0.022,0,4), (-0.065,-0.146,0,2), (0.029,-0.118,0,2), (0.041,-0.11,0,4), (0.035,-0.074,0,10),
    (-0.088,-0.032,0,4), (0.016,-0.064,0,10), (0.041,-0.149,0,2), (-0.043,-0.048,0,4), (0.032,-0.123,0,2), (-0.043,-0.118,0,2),
    (0.015,-0.064,0,10), (0.032,-0.063,0,10), (0.02,-0.123,0,4), (0.014,-0.153,0,2), (-0.02,-0.057,0,4), (0.014,-0.073,0,10),
    (-0.031,-0.131,0,2), (0.014,-0.153,0,2), (0.02,-0.073,0,10), (0.01,-0.161,0,2), (-0.118,-0.072,0,2), (-0.006,-0.084,0,4),
    (-0.03,-0.155,0,2), (-0.03,-0.155,0,2), (0.03,-0.115,0,4), (0.01,-0.061,0,10), (-0.005,-0.087,0,4), (-0.005,-0.087,0,4),
    (-0.081,-0.098,0,2), (-0.005,-0.087,0,4), (-0.141,-0.052,0,4), (-0.176,-0.027,0,2), (0.167,-0.272,0,2), (0.023,-0.066,0,10),
)


def _transform(W, f, lo, hi, xs):
    """V(x) = max over allowed y of W(y) - f|y - x|; allowed: inside [lo, hi], or toward it from outside."""
    a = np.where(xs >= lo, W + f * xs, NEG)
    left = np.maximum.accumulate(a) - f * xs
    b = np.where(xs <= hi, W - f * xs, NEG)
    right = np.maximum.accumulate(b[::-1])[::-1] + f * xs
    return np.maximum(np.maximum(left, right), W)


class Dealer:
    def __init__(self, n_intervals=10, ticks=10, closing_ticks=3, ext=220,
                 lam_notional=0.0004, mu_order=0.05, small_order_bonus=0.05,
                 budget_frac=0.12, budget_floor=40.0, lead_ratio=1.2,
                 scale0=1.0, scale_min=0.05, scale_max=3.0, scale_up=1.15, scale_down=0.6,
                 prior_weight=0.3, kernel_h=0.03, kernel_slope=0.25, size_mix=0.35,
                 n_cand=90, cand_below=45, fill_iters=2,
                 min_edge=-1.5, max_edge=0.25, plan_time_budget=0.012, use_gap=True, debug=False):
        self.use_gap = use_gap
        self.plan_time_budget = plan_time_budget
        self.n_intervals, self.ticks, self.closing_ticks = n_intervals, ticks, closing_ticks
        self.ext = ext
        self.lam = lam_notional            # PnL we pay per unit of notional won (before pacing)
        self.mu_order = mu_order           # PnL we pay per order won (before pacing)
        self.small_bonus = small_order_bonus
        self.budget_frac, self.budget_floor, self.lead_ratio = budget_frac, budget_floor, lead_ratio
        self.scale, self.scale_min, self.scale_max = scale0, scale_min, scale_max
        self.scale_up, self.scale_down = scale_up, scale_down
        self.prior_weight, self.kernel_h, self.kernel_slope, self.size_mix = prior_weight, kernel_h, kernel_slope, size_mix
        self.n_cand, self.cand_below, self.fill_iters = n_cand, cand_below, fill_iters
        self.min_edge, self.max_edge = min_edge, max_edge
        self.debug = debug
        self._paced = None
        self._held = {}
        self.rival_orders = {}
        self.me = None
        self.v = None
        self.ent_a = np.zeros(0); self.ent_b = np.zeros(0); self.ent_r = np.zeros(0, dtype=np.int64)
        self.seen_intervals = set()
        self.T = n_intervals * ticks + 1 + closing_ticks
        self.closing_start = None
        self.lims = {p: (2 * END_LIM[p], END_LIM[p]) for p in PRODUCTS}
        self.grid = {}
        for p in PRODUCTS:
            M = 2 * END_LIM[p] + ext
            self.grid[p] = (M, np.arange(-M, M + 1, dtype=float))
        self.cacheAB = {}                  # product -> (interval, {t: V_t}, mu)
        self.refs = {}                     # interval -> prices at its last seen call
        self.myquotes = {}                 # order_id -> (edge, e_be, product, qty)
        self.orders = {}
        self.obs = []                      # (break-even, best rival edge - break-even, censored, size)
        self.flow_spend = 0.0              # PnL given away vs our break-even on won orders
        self.plan_pnl = 0.0
        self.rival_notional = {}
        self.my_notional = 0.0
        self.my_orders = 0
        self.last_quotes = {}

    # ------------------------------------------------------------------ bookkeeping
    def _sync(self, market):
        v = int(market.get("price_version", 0) or 0)
        if self.v is None:
            self.v = v
        elif v > self.v:
            d = v - self.v
            mu_prev = getattr(self, "_mu_next", None)
            if mu_prev and self._held:
                self.plan_pnl += sum(self._held.get(p, 0) * mu_prev.get(p, 0.0) for p in PRODUCTS)
            self.ent_r = self.ent_r - d
            keep = self.ent_r > 0
            if not keep.all():
                self.ent_a, self.ent_b, self.ent_r = self.ent_a[keep], self.ent_b[keep], self.ent_r[keep]
            self.v = v
        if market.get("closing") and self.closing_start is None:
            self.closing_start = v
            self.T = v + self.closing_ticks
        prods = market.get("products") or {}
        for p in PRODUCTS:
            spec = prods.get(p)
            if spec:
                li = spec.get("interval_max_long") or spec.get("max_long") or 2 * END_LIM[p]
                le = spec.get("max_long") or END_LIM[p]
                self.lims[p] = (float(li), float(le))
        iid = market.get("interval_id")
        if iid and not market.get("closing") and iid > self.n_intervals:
            self.n_intervals = int(iid)        # longer session than assumed: keep planning to its end
            self.T = self.n_intervals * self.ticks + 1 + self.closing_ticks
        orders = market.get("active_orders") or []
        if orders and iid not in self.seen_intervals:
            self.seen_intervals.add(iid)
            prices = market["prices"]
            na, nb = [], []
            for o in orders:
                self.orders[o["order_id"]] = o
                if o.get("customer_id") not in INFORMED:
                    continue
                key = o["product_id"]
                sgn = 1.0 if o["side"] == "BUY" else -1.0
                tot = KAPPA * float(o["quantity"]) * float(prices[key]) * sgn / PUSH_LEN
                if key == "A":
                    na.append(tot); nb.append(0.0)
                elif key == "B":
                    na.append(0.0); nb.append(tot)
                else:
                    na.append(tot / 2); nb.append(tot / 2)
            if na:
                self.ent_a = np.concatenate([self.ent_a, na])
                self.ent_b = np.concatenate([self.ent_b, nb])
                self.ent_r = np.concatenate([self.ent_r, np.full(len(na), PUSH_LEN, dtype=np.int64)])
        if iid is not None and not market.get("closing"):
            self.refs[iid] = dict(market["prices"])

    def _mu(self, amounts, H):
        """mu[j-1] = expected push over step j ahead (j = 1..H)."""
        if H <= 0:
            return np.zeros(0)
        if len(amounts) == 0:
            return np.zeros(H)
        r = np.minimum(self.ent_r, H)
        w = np.bincount(r, weights=amounts, minlength=H + 1)
        return np.cumsum(w[::-1])[::-1][1:H + 1]

    def _check_versions(self):
        return {self.ticks * k for k in range(1, self.n_intervals + 1)}

    def _backward(self, p, v, mu, term, keep):
        """Backward DP from T to v+1. Returns {t: V_t} for t in keep (plus v+1)."""
        M, xs = self.grid[p]
        f, c = FEE[p], PEN[p]
        Li, Le = self.lims[p]
        T = self.T
        exc_i = np.maximum(np.abs(xs) - Li, 0.0) * c
        exc_e = np.maximum(np.abs(xs) - Le, 0.0) * c
        checks = self._check_versions()
        out = {}
        V = _transform(-exc_e + term * xs, f, -Li, Li, xs)
        out[T] = V
        for t in range(T - 1, v, -1):
            W = xs * mu[t - v] + V          # mu index: step t -> t+1 is j = t - v + 1, mu[j-1]
            if t in checks:
                W = W - exc_i
            V = _transform(W, f, -Li, Li, xs)
            if t in keep or t == v + 1:
                out[t] = V
        return out

    def _decide(self, p, v, x0, mu_next, Vnext, check_now):
        M, xs = self.grid[p]
        f, c = FEE[p], PEN[p]
        Li, Le = self.lims[p]
        if v >= self.T:
            W = -np.maximum(np.abs(xs) - Le, 0.0) * c + (self._term_c if p == "C" else 0.0) * xs
        else:
            W = xs * mu_next + Vnext
            if check_now:
                W = W - np.maximum(np.abs(xs) - Li, 0.0) * c
        x0 = int(round(x0))
        if x0 > Li:
            ok = (xs >= -Li) & (xs <= x0)
        elif x0 < -Li:
            ok = (xs >= x0) & (xs <= Li)
        else:
            ok = (xs >= -Li) & (xs <= Li)
        val = np.where(ok, W - f * np.abs(xs - x0) - 1e-9 * np.abs(xs - x0), NEG)
        return int(xs[int(np.argmax(val))])

    def _plan(self, market, portfolio):
        """Targets per product and the per-product fill-value function G at the current check."""
        v = self.v
        T = self.T
        H = max(T - v, 0)
        pos = portfolio.get("positions", {})
        prices = market["prices"]
        iid = market.get("interval_id") or 1
        check = self.ticks * iid if not market.get("closing") else None
        mu_a = self._mu(self.ent_a, H + 1)
        mu_b = self._mu(self.ent_b, H + 1)
        g = float(prices["C"]) - float(prices["A"]) - float(prices["B"])
        if not self.use_gap:
            g = 0.0
        js = np.arange(1, H + 2)
        mu_g = g * (PHI ** js - PHI ** (js - 1))
        mu_c = mu_a + mu_b + mu_g
        self._term_c = -g * PHI ** H
        targets, G = {}, {}
        self._mu_next = {}
        checks = self._check_versions()
        for p, mu, term in (("A", mu_a, 0.0), ("B", mu_b, 0.0), ("C", mu_c, self._term_c)):
            keep = {check + 1} if check is not None and check >= v else set()
            if p != "C":
                ck = self.cacheAB.get(p)
                if ck is not None and ck[0] == (iid, len(self.ent_a), bool(market.get("closing")), self.T) and v + 1 in ck[1]:
                    tabs = ck[1]
                else:
                    keep2 = set(range(v + 1, (check + 2) if check is not None else T + 1))
                    tabs = self._backward(p, v, mu, term, keep2) if v < T else {}
                    self.cacheAB[p] = ((iid, len(self.ent_a), bool(market.get("closing")), self.T), tabs, v, mu)
                ck = self.cacheAB[p]
                mu_use = ck[3][v - ck[2]:] if v >= ck[2] else mu
            else:
                tabs = self._backward(p, v, mu, term, keep) if v < T else {}
                mu_use = mu
            x0 = float(pos.get(p, 0.0))
            Vn = tabs.get(v + 1)
            mn = float(mu_use[0]) if len(mu_use) else 0.0
            targets[p] = self._decide(p, v, x0, mn, Vn if Vn is not None else 0.0, v in checks)
            self._mu_next[p] = mn
            if check is not None and check >= v and (check + 1) in tabs:
                mu_c1 = float(mu_use[check - v]) if len(mu_use) > check - v else 0.0
                G[p] = tabs[check + 1] + self.grid[p][1] * mu_c1
        return targets, G

    # ------------------------------------------------------------------ rival model
    def _obs_arrays(self):
        """Prior + online observations sorted by z (= best rival edge - our break-even)."""
        key = len(self.obs)
        if getattr(self, "_obs_key", None) == key:
            return self._obs_cache
        pr = np.array(PRIOR, dtype=float)
        if self.obs:
            on = np.array(self.obs, dtype=float)
            data = np.vstack([pr, on])
            w0 = np.concatenate([np.full(len(pr), self.prior_weight), np.ones(len(on))])
        else:
            data, w0 = pr, np.full(len(pr), self.prior_weight)
        order = np.argsort(data[:, 1], kind="stable")
        data, w0 = data[order], w0[order]
        self._obs_key = key
        self._obs_cache = (data[:, 0], data[:, 1], data[:, 2] > 0.5, data[:, 3], w0)
        return self._obs_cache

    def _survival(self, be, q, d):
        """P(best rival edge - be_i > d_ik) for RFQ i (break-even be_i, size q_i), candidates d_ik.

        Kernel-weighted Kaplan-Meier: past RFQs with a similar break-even and the same size count most;
        our wins are right-censored (the rival was at least as far as our quote)."""
        obe, oz, ocen, oq, w0 = self._obs_arrays()
        h = self.kernel_h + self.kernel_slope * np.maximum(0.0, -be)
        W = w0[None, :] * np.exp(-0.5 * ((be[:, None] - obe[None, :]) / h[:, None]) ** 2)
        W = W * np.where(oq[None, :] == q[:, None], 1.0, self.size_mix)
        at_risk = np.cumsum(W[:, ::-1], axis=1)[:, ::-1]
        ev = np.where(ocen[None, :], 0.0, W)
        haz = ev / np.maximum(at_risk, 1e-12)
        surv = np.cumprod(1.0 - haz, axis=1)
        idx = np.searchsorted(oz, d.ravel(), side="right").reshape(d.shape) - 1
        s = np.take_along_axis(surv, np.clip(idx, 0, surv.shape[1] - 1), axis=1)
        return np.where(idx >= 0, s, 1.0)

    # ------------------------------------------------------------------ pacing / points
    def _new_interval(self, iid):
        """Once per interval: pace the flow budget against push income and the flow standings."""
        if iid is None or iid <= 1 or iid == self._paced:
            return
        self._paced = iid
        frac = (iid - 1) / float(self.n_intervals)
        budget = self.budget_frac * max(self.plan_pnl, 0.0) + self.budget_floor * frac
        over_budget = self.flow_spend > budget
        best_rival = max(self.rival_notional.values()) if self.rival_notional else 0.0
        comfortably_ahead = self.my_notional > self.lead_ratio * best_rival and self.my_notional > 0
        if over_budget or comfortably_ahead:
            self.scale = max(self.scale_min, self.scale * self.scale_down)
        else:
            self.scale = min(self.scale_max, self.scale * self.scale_up)

    # ------------------------------------------------------------------ quoting
    def _quote_all(self, orders, market, G, targets):
        prices = market["prices"]
        rows = []
        for o in orders:
            p = o["product_id"]
            if p not in G:
                continue
            q = float(o["quantity"])
            rows.append((o, p, q, -q if o["side"] == "BUY" else q, float(prices[p])))
        if not rows:
            return {}
        n = len(rows)
        pidx = np.array(["ABC".index(r[1]) for r in rows])
        q = np.array([r[2] for r in rows]); dq = np.array([r[3] for r in rows]); ref = np.array([r[4] for r in rows])
        buy = np.array([r[0]["side"] == "BUY" for r in rows])
        lam = self.lam * self.scale
        bonus = lam * q * ref + self.scale * (self.mu_order + np.where(q <= 2, self.small_bonus, 0.0))
        K = self.n_cand
        ks = np.arange(K) - self.cand_below
        tick = 0.01
        exp_fill = np.zeros(3)
        for it in range(self.fill_iters):
            be = np.empty(n)
            for j in range(3):
                m = pidx == j
                if not m.any():
                    continue
                p = PRODUCTS[j]
                Mg, xs = self.grid[p]
                Gp = G[p]
                i0 = int(round(targets[p] + exp_fill[j] - 0.0)) + Mg
                i0 = min(max(i0, 0), len(xs) - 1)
                i1 = np.clip(i0 + dq[m].astype(int), 0, len(xs) - 1)
                be[m] = -(Gp[i1] - Gp[i0]) / q[m]
            # candidate quotes on the tick grid around the break-even
            base_px = np.where(buy, np.ceil((ref + be) / tick - 1e-9) * tick, np.floor((ref - be) / tick + 1e-9) * tick)
            px = np.where(buy[:, None], base_px[:, None] + ks[None, :] * tick, base_px[:, None] - ks[None, :] * tick)
            e = np.where(buy[:, None], px - ref[:, None], ref[:, None] - px)
            acc = np.clip((0.25 - e) / 0.2, 0.0, 1.0)
            win = self._survival(be, q, e - be[:, None] + 1e-9) * acc
            obj = win * ((e - be[:, None]) * q[:, None] + bonus[:, None])
            obj = np.where((e >= self.min_edge) & (e <= self.max_edge) & (px > 0), obj, -1e9)
            k = np.argmax(obj, axis=1)
            ar = np.arange(n)
            best_obj, best_px, best_e, best_w = obj[ar, k], px[ar, k], e[ar, k], win[ar, k]
            exp_fill = np.zeros(3)
            np.add.at(exp_fill, pidx, np.where(best_obj > 0, best_w, 0.0) * dq)
        quotes = {}
        for i, r in enumerate(rows):
            oid = r[0]["order_id"]
            if best_obj[i] <= 0:
                quotes[oid] = None
                continue
            quotes[oid] = round(float(best_px[i]), 2)
            self.myquotes[oid] = (float(best_e[i]), float(be[i]), r[1], r[2])
        return quotes

    def quote(self, orders, market, portfolio):
        try:
            t0 = time.perf_counter()
            self._sync(market)
            if not orders:
                return {}
            self._new_interval(market.get("interval_id"))
            targets, G = self._plan(market, portfolio)
            self._targets = (self.v, targets)
            iid = market.get("interval_id") or 1
            last_tick = self.v >= self.ticks * iid
            if not last_tick and time.perf_counter() - t0 > self.plan_time_budget:
                return {}                      # heavy re-plan this call; quote on the next update
            q = self._quote_all(orders, market, G, targets)
            self.last_quotes = q
            return q
        except Exception:
            if self.debug:
                raise
            return {o["order_id"]: None for o in (orders or [])}

    # ------------------------------------------------------------------ hedging
    def hedge(self, market, portfolio):
        try:
            self._sync(market)
            tv = getattr(self, "_targets", None)
            if tv is not None and tv[0] == self.v:
                targets = tv[1]
            else:
                targets, _ = self._plan(market, portfolio)
            self._targets = None
            pos = portfolio.get("positions", {})
            out = []
            for p in PRODUCTS:
                x = float(pos.get(p, 0.0))
                d = targets[p] - int(round(x))
                if d:
                    out.append((p, "BUY" if d > 0 else "SELL", float(abs(d))))
            self._held = {p: targets[p] for p in PRODUCTS}
            return out
        except Exception:
            if self.debug:
                raise
            return self._safe_hedge(market, portfolio)

    def _safe_hedge(self, market, portfolio):
        try:
            closing = bool(market.get("closing"))
            out = []
            for p, x in portfolio.get("positions", {}).items():
                Li, Le = self.lims.get(p, (2 * END_LIM.get(p, 25), END_LIM.get(p, 25)))
                lim = Le if closing else Li
                if x > lim:
                    out.append((p, "SELL", float(math.ceil(x - lim))))
                elif x < -lim:
                    out.append((p, "BUY", float(math.ceil(-lim - x))))
            return out
        except Exception:
            return []

    # ------------------------------------------------------------------ results
    def on_fill(self, fill, portfolio, exchange):
        try:
            if self.me is None and fill.get("dealer_id"):
                self.me = fill["dealer_id"]
        except Exception:
            pass

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            mine = self.myquotes.pop(oid, None)
            iid = result.get("interval_id")
            ref = (self.refs.get(iid) or {}).get(result.get("product_id"))
            o = self.orders.pop(oid, None)
            if o is None or ref is None:
                return
            q = float(o["quantity"])
            winner, price = result.get("winner"), result.get("price")
            if winner is not None and price is not None:
                if result.get("traded"):
                    self.my_notional += q * float(price); self.my_orders += 1
                else:
                    self.rival_notional[winner] = self.rival_notional.get(winner, 0.0) + q * float(price)
                    self.rival_orders[winner] = self.rival_orders.get(winner, 0) + 1
            if mine is None:
                return
            e_mine, be = mine[0], mine[1]
            if result.get("traded"):
                self.obs.append((be, e_mine - be, 1.0, q))
                self.flow_spend += (be - e_mine) * q
            elif winner is not None and price is not None:
                e_r = (float(price) - ref) if o["side"] == "BUY" else (ref - float(price))
                self.obs.append((be, e_r - be, 0.0, q))
            else:
                self.obs.append((be, max(0.05, e_mine) - be, 1.0, q))
        except Exception:
            pass
