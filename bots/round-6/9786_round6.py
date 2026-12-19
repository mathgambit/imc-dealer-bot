"""Round 6 dealer.

Every customer request is a tip about where its product's fair value goes over the next 5 intervals. The bot
turns all live tips into one expected move per independent product (root), conditioned on how far each
product has already moved, and holds that view through customer fills and exchange trades in any product.
Customer accuracies start from the published history and are re-estimated live. Fair prices strip out
everyone's exchange impact. Customer quotes maximise (price - reservation) x chance of winning, with the
chance learnt from our own fills. Every quote and trade is checked together with the others against the
product and group limits, so no fill or trade can breach.
"""
import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"      # one BLAS thread, as live runs every bot

import numpy as np  # noqa: E402

# Settlement formulas of the formula products (r6_settlement_rules.csv).
RULES = """A051,1.5*A047 + 0.25*A035
A052,1.5*A041 + 0.5*A028 + 2*A050 + 2*A049
A053,A049 + 0.25*A047 + 2*A051
A054,A051 + 2*A050 + 1.5*A019 + 2*A037 + 0.5*A023
A055,1.5*A043 + 0.25*A045 + 0.5*A054 + 0.25*A044
A056,3*A034
A057,0.5*A013 + 0.5*A055 + A038
A058,A036 + 2*A029 + 1.5*A027
A059,1.5*A049 + 0.25*A031
A060,2*A040 + 1.5*A036 + 1.5*A047 + 1.5*A012 + 2*A033
A061,A013 + 0.5*A025 + A041 + 2*A001 + 2*A036
A062,2*A059 + 1.5*A011 + 2*A044
A063,0.5*A014 + 0.5*A025 + 1.5*A021 + 1.5*A052
A064,1.5*A005
A065,3*A063
A066,0.5*A062 + 0.25*A019 + A011 + 1.5*A042 + 0.5*A053
A067,0.5*A011
A068,1.5*A048 + A039
A069,1.5*A004 + 0.5*A019 + 1.5*A067 + 0.5*A040
A070,0.25*A042 + 0.5*A012 + 0.25*A025 + 0.25*A060 + 1.5*A027
A071,2*A003 + 0.5*A041 + 1.5*A042 + 1.5*A054
A072,2*A017 + 0.25*A015
A073,A045 + 0.25*A018 + 0.25*A038 + 1.5*A015 + 0.5*A030
A074,2*A004
A075,3*A037
A076,0.5*A050 + 1.5*A039 + 0.5*A033
A077,2*A023 + 1.5*A032 + 0.5*A005 + 0.25*A036
A078,1.5*A039
A079,1.5*A078 + 2*A013
A080,2*A048 + 0.25*A029 + 2*A024 + 0.25*A026
A081,1.5*A046 + 1.5*A048 + 1.5*A007 + 2*A003
A082,1.5*A023
A083,A008 + 2*A064 + 2*A039 + A050 + 0.25*A012
A084,0.25*A070 + 0.25*A001 + 0.5*A010 + 1.5*A038
A085,2*A079 + 2*A023 + 0.5*A057
A086,2*A041 + 2*A011 + 0.25*A005 + 0.25*A069
A087,0.5*A045
A088,0.5*A038
A089,0.5*A064
A090,2*A024
A091,2*A001 + A049 + 2*A018 + 0.25*A044 + 0.5*A031
A092,1.5*A006
A093,2*A074 + 2*A089 + 1.5*A033 + 2*A057
A094,1.5*A027 + 0.25*A037
A095,0.5*A024 + 0.5*A035 + 0.5*A011 + 2*A028 + 2*A031
A096,1.5*A040
A097,0.25*A038 + A002 + A016
A098,2*A046 + A044
A099,0.5*A023
A100,0.5*A002
A101,1.5*A046
A102,1.5*A007
A103,0.5*A014 + 0.5*A019
A104,1.5*A028 + 0.25*A011 + A048 + 2*A002
A105,1.5*A001
A106,2*A006
A107,2*A062 + 0.5*A008
A108,0.5*A071
A109,0.5*A037
A110,0.5*A011 + A045 + 0.25*A035 + 2*A038 + 0.25*A034
A111,3*A024
A112,0.5*A061
A113,0.5*A038 + 0.5*A043 + 0.5*A097 + 2*A039
A114,2*A028
A115,2*A032 + 1.5*A002
A116,2*A039 + 1.5*A026 + 0.25*A096 + 1.5*A033 + 2*A028
A117,2*A021 + A025 + 1.5*A022 + 0.5*A069 + 0.25*A029
A118,0.5*A028 + 1.5*A025
A119,0.5*A039 + 0.25*A043 + 0.5*A009 + 2*A026
A120,0.25*A014 + 1.5*A013 + 2*A022 + A007 + 0.25*A018
A121,3*A027
A122,1.5*A022 + 2*A115 + A013
A123,2*A060 + 0.25*A034 + 2*A098 + 0.25*A012
A124,0.5*A008 + 0.5*A042
A125,1.5*A038
A126,A030 + 1.5*A031 + 2*A044
A127,A035 + 0.5*A029
A128,0.25*A020 + 0.5*A042
A129,0.25*A114 + A003 + 2*A026
A130,1.5*A078 + 0.5*A121
A131,0.5*A041 + 0.25*A013 + A004 + A037 + 0.25*A064
A132,2*A034
A133,0.25*A013 + 1.5*A002
A134,3*A026
A135,0.5*A036 + A027 + A049 + 2*A046
A136,1.5*A128
A137,2*A110
A138,0.25*A006 + 1.5*A018 + A094
A139,2*A036
A140,2*A047 + 0.25*A017 + 2*A005 + 1.5*A030 + 1.5*A033
A141,2*A007
A142,0.5*A129
A143,1.5*A032 + 0.25*A109 + 2*A050 + A027
A144,0.25*A095 + A029
A145,A014 + 0.5*A037 + 0.25*A134 + 0.5*A029 + 0.25*A044
A146,3*A095
A147,1.5*A011 + 0.5*A038 + 0.25*A009
A148,0.25*A022 + 1.5*A102 + 0.5*A004
A149,1.5*A025
A150,0.25*A002 + 0.5*A013 + 0.25*A068 + 2*A032
A151,0.5*A081 + 2*A122 + 1.5*A017 + 1.5*A006 + 0.25*A015
A152,A012 + 1.5*A129 + 0.25*A046 + 2*A014
A153,2*A005
A154,A113 + 1.5*A023 + 0.5*A033 + 0.5*A001
A155,0.25*A109 + A029
A156,0.25*A022 + A119 + 0.5*A143 + 1.5*A019
A157,1.5*A019 + 1.5*A032 + 0.25*A012 + 0.25*A040
A158,1.5*A016
A159,2*A043
A160,1.5*A064
A161,0.5*A028 + A009 + 2*A143 + 1.5*A039 + A044
A162,1.5*A044
A163,1.5*A023 + 1.5*A002
A164,2*A045
A165,2*A034 + 1.5*A007 + A046
A166,0.5*A049 + 2*A027 + A019 + 1.5*A034
A167,1.5*A148 + 2*A045 + 1.5*A141 + 0.5*A019
A168,0.5*A047 + 0.25*A034 + 0.25*A152 + 0.5*A003 + A041
A169,1.5*A050 + 2*A043 + 0.25*A086 + 1.5*A031
A170,3*A040
A171,0.25*A007 + A020 + 1.5*A016 + A008 + 0.25*A012
A172,0.25*A018 + 0.25*A042 + 0.25*A040 + 0.25*A067 + 2*A029
A173,0.5*A100 + 2*A032 + 2*A018 + 2*A027 + 2*A043
A174,3*A011
A175,3*A007
A176,0.25*A107 + 0.5*A008 + 1.5*A103 + A037 + A045
A177,2*A026 + 0.5*A155 + 0.25*A069 + 0.25*A006
A178,A019 + 0.5*A048
A179,A101 + 1.5*A041 + A009
A180,A009 + 0.25*A131 + A003 + 0.5*A027 + 0.5*A042
A181,0.25*A036 + 0.5*A015 + 2*A040
A182,2*A041 + 0.25*A002 + A044
A183,2*A115
A184,0.25*A052 + 0.25*A038 + 0.5*A020 + 0.25*A016 + 0.25*A029
A185,2*A034
A186,0.5*A002
A187,1.5*A053 + 1.5*A029
A188,1.5*A002 + 1.5*A017
A189,1.5*A018
A190,0.25*A002 + 0.5*A045
A191,0.25*A046 + 2*A063
A192,A004 + 0.5*A039 + 2*A017 + 0.5*A028
A193,0.5*A022 + 1.5*A028
A194,0.5*A018 + A044
A195,0.5*A039 + 2*A021 + A041 + A022 + 0.5*A014
A196,1.5*A098 + 0.5*A036 + 0.25*A023 + 0.25*A012
A197,1.5*A045 + 0.25*A002 + 1.5*A016 + 2*A039
A198,3*A024
A199,2*A038 + 2*A018 + 2*A045
A200,2*A040 + 0.25*A061 + 0.5*A007 + 1.5*A080 + 0.25*A043
A201,A038 + A045 + 0.5*A029
A202,A046 + 0.25*A045 + 1.5*A031
A203,0.25*A023 + A006
A204,1.5*A030 + A021
A205,0.5*A022 + 2*A020
A206,0.25*A016 + 2*A018 + A023
A207,A047 + 1.5*A165 + 0.25*A015 + A180 + 2*A030
A208,2*A169
A209,0.25*A163 + A012 + 0.25*A006 + 1.5*A022
A210,0.25*A036 + 0.25*A020
A211,A028 + A031 + 0.25*A046 + 0.25*A030 + 1.5*A115
A212,0.5*A037 + 2*A030 + 1.5*A064
A213,2*A040
A214,A045 + 0.5*A025 + 0.25*A033 + 0.5*A011
A215,0.25*A034 + 1.5*A041
A216,1.5*A003 + 0.25*A037 + 2*A036 + 0.5*A035 + 2*A015
A217,0.5*A074
A218,0.5*A040
A219,0.5*A027
A220,1.5*A035
A221,0.25*A129 + A033 + 0.5*A074 + 0.5*A004
A222,0.5*A189 + 0.5*A001 + 1.5*A005
A223,0.5*A177 + A029
A224,0.5*A036 + 0.5*A017 + 1.5*A025 + 2*A002
A225,2*A048 + 1.5*A017 + 0.5*A003 + 2*A002
A226,0.5*A041 + 0.5*A031 + A045 + 0.5*A004
A227,A040 + 1.5*A022 + A031
A228,0.25*A064 + 2*A009 + A047 + 0.25*A049
A229,A008 + 0.25*A016
A230,A038 + A229 + 1.5*A010 + 0.5*A013 + 2*A179
A231,0.25*A004 + 0.25*A009 + 0.25*A036 + 2*A114 + A078
A232,2*A046 + A049 + A035 + 0.5*A212 + A008
A233,3*A146
A234,1.5*A015
A235,0.5*A017 + 1.5*A008 + 0.5*A031 + 2*A034
A236,2*A009 + A218
A237,0.25*A079 + 1.5*A132 + 1.5*A037 + 0.5*A024 + 0.25*A018
A238,0.25*A020 + A032 + 2*A011 + 0.25*A041 + 0.25*A026
A239,2*A051 + 0.5*A022
A240,1.5*A039
A241,A041 + 2*A012 + 1.5*A028
A242,2*A085
A243,0.5*A237 + 0.25*A038 + 0.25*A049 + 0.25*A044
A244,1.5*A193
A245,A050 + 2*A045
A246,3*A007
A247,0.5*A041
A248,2*A031
A249,1.5*A001
A250,2*A040 + 0.25*A034 + 0.25*A041 + A016
A251,0.25*A035 + 0.5*A007
A252,A062 + 2*A048
A253,2*A178
A254,A038 + 0.5*A050 + 0.5*A065 + 1.5*A120 + 1.5*A099
A255,A009 + 2*A016 + A057
A256,1.5*A030 + 0.25*A143 + 1.5*A033 + A027
A257,2*A127 + 2*A225 + A011
A258,0.5*A040
A259,0.25*A045 + 0.25*A073
A260,0.25*A100 + A076 + 0.25*A037 + A001 + 1.5*A012
A261,1.5*A046 + 1.5*A230 + 0.25*A020
A262,1.5*A013 + 0.5*A039 + 0.5*A010 + 0.25*A038 + 0.25*A043
A263,0.5*A016 + A034
A264,2*A004 + 0.5*A144 + 1.5*A040 + 0.25*A011 + 1.5*A032
A265,1.5*A031 + 2*A022
A266,1.5*A201 + 1.5*A014
A267,1.5*A033
A268,0.25*A046 + 0.5*A043
A269,0.5*A095 + 0.25*A037 + 1.5*A020 + 1.5*A001
A270,2*A017
A271,A103 + 2*A255
A272,2*A047
A273,0.25*A048 + 0.25*A027 + 0.5*A042 + 2*A022 + 2*A034
A274,0.25*A005 + 1.5*A048 + 1.5*A004 + 2*A204 + 2*A030
A275,0.5*A019
A276,A159 + 2*A167 + A030 + 0.5*A195 + 0.5*A036
A277,1.5*A150 + A006
A278,1.5*A028 + A039 + 0.25*A016 + 1.5*A027
A279,0.25*A140 + 1.5*A036 + 1.5*A238
A280,1.5*A026 + 0.5*A194
A281,0.5*A031 + A011
A282,2*A009
A283,0.5*A042 + 0.5*A084 + 0.25*A119
A284,A014 + 0.25*A047 + 1.5*A043 + A206 + 0.25*A024
A285,3*A025
A286,3*A222
A287,0.25*A055 + 1.5*A008 + A136 + 1.5*A030 + 0.5*A001
A288,0.25*A027 + 2*A040 + A002 + 2*A030
A289,0.25*A014 + A030
A290,A034 + 1.5*A036
A291,0.5*A038
A292,0.5*A023 + 1.5*A039 + 1.5*A012 + 0.5*A036 + 2*A042
A293,0.25*A031 + 2*A036 + 0.5*A098
A294,0.25*A007 + 2*A075 + A043 + 1.5*A017
A295,A041 + 0.5*A014 + A038
A296,0.25*A019 + A032 + 2*A015
A297,A182 + A017
A298,A003 + 1.5*A049
A299,0.25*A018 + 0.5*A005 + 0.25*A010 + 0.25*A014 + 1.5*A050
A300,A008 + A015 + 0.5*A037 + 0.25*A017 + A010"""

# Per-update log volatility of A001-A050, measured on r6_data.csv.
ROOT_SIGMA = (0.002052, 0.003717, 0.003293, 0.004460, 0.001924, 0.003035, 0.003065, 0.004511,
              0.002508, 0.003486, 0.003157, 0.002751, 0.002261, 0.003537, 0.003392, 0.002966,
              0.002900, 0.002050, 0.004539, 0.004656, 0.002831, 0.004671, 0.003575, 0.001966,
              0.003184, 0.003580, 0.002907, 0.003127, 0.004310, 0.004106, 0.004133, 0.001890,
              0.003874, 0.003454, 0.003098, 0.003618, 0.003058, 0.004544, 0.002129, 0.003704,
              0.003877, 0.003895, 0.003933, 0.001960, 0.004408, 0.002074, 0.003366, 0.003612,
              0.003696, 0.003292)

# Share of each customer's RFQs on the side the fair price took over the next 5 intervals (r6_rfqs.csv).
ACCURACY = {"AC8U": 0.5095, "CE3M": 0.4335, "CJ2K": 0.537, "FR3J": 0.5589, "QH3B": 0.508, "SV6O": 0.4934, "TJ3G": 0.434, "TN8B": 0.451, "UU9Y": 0.559, "VZ2N": 0.5113, "WC8J": 0.4991, "ZB2X": 0.4955}

HORIZON = 50            # price updates in a tip's horizon (5 intervals of 10)
TICKS = 10              # price updates per interval
SQRT_HALF = math.sqrt(0.5)
PHI = 0.5 ** 0.1          # a formula product's own gap is AR(1) with a half-life of 10 clock moves
EGRID = np.arange(-40.0, 26.0)  # bp worse than fair for the customer


def _norm_pdf(z):
    return 0.3989422804014327 * np.exp(-0.5 * z * z)


def _norm_cdf(z):
    """Normal CDF from the Abramowitz-Stegun erf (error below 2e-7)."""
    x = np.abs(z) * SQRT_HALF
    t = 1.0 / (1.0 + 0.3275911 * x)
    erf = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                 + 0.254829592) * t * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(z) * erf)


def _parse_rules(text):
    rules = {}
    for line in text.strip().splitlines():
        product, formula = line.split(",", 1)
        terms = []
        for term in formula.split("+"):
            term = term.strip()
            if "*" in term:
                coef, ref = term.split("*")
                terms.append((ref.strip(), float(coef)))
            else:
                terms.append((term, 1.0))
        rules[product.strip()] = terms
    return rules


def _pava_decreasing(y, w):
    """Weighted least-squares non-increasing fit (pool adjacent violators)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi))
        wts.append(float(wi))
        cnt.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            wt = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wt
            c = cnt[-2] + cnt[-1]
            del vals[-1], wts[-1], cnt[-1]
            vals[-1], wts[-1], cnt[-1] = v, wt, c
    return np.repeat(vals, cnt)


class Dealer:
    def __init__(self, risk_bp=8.0, exit_frac=0.5, order_value=10.0, notional_bps=0.0, prior_n=800.0,
                 min_dev=0.004, margin=1.0, breach_guard=4, ramp=4, max_lots=60, call_lots=400, race_bp=3.0, fade=1.0, lag_hedges=6, fast=True,
                 trade_formula=True, still_max=16, decay_sd=0.12, clock_z=0.35, win_mid=2.0,
                 win_width=2.0, win_top=0.8, win_n0=10.0, win_keep=0.995):
        # Marginal cost of risk, in bp, of holding a full root interval limit with no view.
        self.risk_bp = risk_bp
        # Share of a round trip's fee charged on entry, for the exit to come.
        self.exit_frac = exit_frac
        # Cash we give up to win one customer order (flow points).
        self.order_value = order_value
        # Cash we give up per unit of customer notional won, in bp of it (flow points).
        self.notional_bps = notional_bps
        # Weight of the published accuracy, in RFQs, against what each customer shows live.
        self.prior_n = prior_n
        # Customers whose |2x - 1| is below this are ignored.
        self.min_dev = min_dev
        # Units kept inside every limit.
        self.margin = margin
        # From this many max-risk breaches on, only risk-reducing quotes and trades.
        self.breach_guard = breach_guard
        # Last intervals in which the limits slide from the interval ones to the session ones.
        self.ramp = ramp
        self.max_lots = max_lots
        # While behind the clock: at most call_lots lots per call (big batches fill slowly and hold the next hedge
        # back) and race_bp more cost per trade (rivals' trades land before ours).
        self.call_lots = call_lots
        self.race_bp = race_bp
        # Share of rivals' impact we trade against when keeping up. Fewer than lag_hedges hedge() calls in the last
        # interval (the runner holds hedge() back while our trades are in flight) means we are behind: then impact
        # is only a cost, trades are capped and none go out at the boundary.
        self.fade = fade
        self.lag_hedges = lag_hedges
        # Trade new tips in on_market (at the boundary, before the fills).
        self.fast = fast
        self.trade_formula = trade_formula
        # Prior chance of winning a quote e bp worse than fair for the customer: top / (1 + exp((e - mid) / width)),
        # worth n0 observations; learnt counts fade by win_keep per interval.
        self.win_mid, self.win_width, self.win_top, self.win_n0, self.win_keep = (
            win_mid, win_width, win_top, win_n0, win_keep)
        # Most unchanged prices a clock move can leave.
        self.still_max = still_max
        # Uncertainty of one clock move's impact decay, as a share of the impact (random half-lives).
        self.decay_sd = decay_sd
        # Least median |move| / sd of a clock move.
        self.clock_z = clock_z
        self.rules = _parse_rules(RULES)
        self._reset()

    # ----------------------------------------------------------------------------------------------
    # set-up
    # ----------------------------------------------------------------------------------------------
    def _reset(self):
        self.ready = False
        self.iv = 0
        self.u = 0
        self.ver = None
        self.pub = None
        self.r = None
        self.tips = {}          # interval -> (product idx, sign, customer idx, start value, start clock)
        self.seen = set()
        self.active = None
        self.pend_up = self.pend_dn = None
        self.n_intervals = 400
        self.lq = []            # standing quotes: (product idx, our position change, grid index, class)
        self.att = None         # (positions before the match, its quotes, our boundary trades)
        self.wcnt = np.zeros((3, len(EGRID)))
        self.wwin = np.zeros((3, len(EGRID)))
        self._win_curves()
        self.clock = 0
        self.lagging = False
        self.hedges_seen = 0
        self.hedge_rate = 10.0     # hedge() calls per interval, moving average
        self.inflight = None     # (trades, exchange_trades count once they are all filled)
        self.settle_delay = 1
        self.closing_now = False
        self.J = None           # log jump of every landed price event, per root
        self.ev_done = set()

    def _setup(self, market):
        products = market["products"]
        ids = sorted(products)
        self.ids = ids
        self.idx = {p: i for i, p in enumerate(ids)}
        n = len(ids)
        roots = [p for p in ids if p not in self.rules]
        self.roots = roots
        self.ridx = np.array([self.idx[p] for p in roots])
        nr = len(roots)
        rpos = {p: j for j, p in enumerate(roots)}
        # flattened formulas: value = C @ root prices
        C = np.zeros((n, nr))
        flat = {}

        def expand(p):
            if p in flat:
                return flat[p]
            if p in rpos:
                v = {p: 1.0}
            else:
                v = {}
                for ref, coef in self.rules.get(p, ()):
                    for root, w in expand(ref).items():
                        v[root] = v.get(root, 0.0) + coef * w
            flat[p] = v
            return v
        for p in ids:
            for root, w in expand(p).items():
                C[self.idx[p], rpos[root]] = w
        self.C = C
        known = {f"A{i:03d}": s for i, s in enumerate(ROOT_SIGMA, 1)}
        med = float(np.median(ROOT_SIGMA))
        self.s2 = np.array([known.get(p, med) for p in roots]) ** 2
        g = lambda key, default: np.array([float(products[p].get(key) or default) for p in ids])
        self.k = g("liquidity", 1e9)
        self.hl = np.maximum(g("impact_half_life", 10.0), 0.5)
        self.fee = g("fee_rate", 0.0002)
        self.tick = g("tick_size", 0.01)
        self.imax_l, self.imax_s = g("interval_max_long", 1e9), g("interval_max_short", 1e9)
        self.smax_l, self.smax_s = g("max_long", 1e9), g("max_short", 1e9)
        self.mrisk = g("max_risk", 1e9)
        self.pen = g("breach_penalty_per_unit", 0.0)
        self.decay = 0.5 ** (0.5 / self.hl)
        # groups: weights matrix and limits
        groups = market.get("groups") or []
        self.G = np.zeros((len(groups), n))
        self.g_int = np.zeros(len(groups))
        self.g_ses = np.zeros(len(groups))
        self.g_risk = np.zeros(len(groups))
        self.g_of = [[] for _ in range(n)]
        for gi, grp in enumerate(groups):
            for p, w in grp["weights"].items():
                if p in self.idx:
                    self.G[gi, self.idx[p]] = float(w)
                    self.g_of[self.idx[p]].append(gi)
            self.g_int[gi] = float(grp.get("interval_limit") or 1e9)
            self.g_ses[gi] = float(grp.get("limit") or 1e9)
            self.g_risk[gi] = float(grp.get("max_risk") or 1e9)
        self.gross = any(grp.get("measure") == "gross" for grp in groups)
        self.in_group = np.array([bool(x) for x in self.g_of])
        self.is_formula = np.ones(n, dtype=bool)
        self.is_formula[self.ridx] = False
        self.var_g = np.where(self.is_formula, 0.52e-8, 0.1e-8)    # gap innovation per clock move
        # customers
        self.cust = {}
        self.x0 = []
        self.right = []
        self.count = []
        self.n_intervals = int((market.get("round") or {}).get("NUM_INTERVALS") or 400)
        self.settle_delay = int((market.get("round") or {}).get("SETTLE_DELAY_INTERVALS") or 1)
        self.I = np.zeros(n)
        self.gap = np.zeros(n)           # formula products' own AR(1) gap over their formula
        self.J = np.zeros(nr)
        self.ev_done = set()
        self.r = None
        self.pub = None
        self.ready = True

    def _cust(self, cid):
        c = self.cust.get(cid)
        if c is None:
            c = self.cust[cid] = len(self.x0)
            self.x0.append(float(ACCURACY.get(cid, 0.5)))
            self.right.append(0.0)
            self.count.append(0.0)
        return c

    def _accuracy(self):
        x0, r, c = np.array(self.x0), np.array(self.right), np.array(self.count)
        return (r + self.prior_n * x0) / (c + self.prior_n)

    # ----------------------------------------------------------------------------------------------
    # prices: fair value with everyone's impact taken out
    # ----------------------------------------------------------------------------------------------
    def _observe(self, market, boundary):
        """Fair prices without anyone's impact.

        An update is either an impact update (someone traded: every change is impact) or a clock move (nearly every
        price changes by a clock-sized amount). On a clock move, 50 root moves are fitted to all 300 changes after
        the expected decay of each product's impact; changes the fit can't explain are new impact. Impact decays
        at the product's mean half-life on every clock move. fair = published / e^impact."""
        prices = market["prices"]
        pub = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.ids])
        if self.pub is None:
            self.pub = np.where(pub > 0, pub, 1.0)
            self._levels()
            return
        pub = np.where(pub > 0, pub, self.pub)
        if not boundary and np.array_equal(pub, self.pub):
            return
        d = np.log(pub / self.pub)
        # a clock move changes nearly every rounded price (at most 13 of 300 unchanged in the history), and
        # its typical move is clock-sized (median |move| / sd ~ 0.67), not a tick or two passed on from traded
        # roots; an impact update leaves every product nobody traded exactly where it was
        clock = boundary or (int((d == 0).sum()) <= self.still_max
                             and float(np.median(np.abs(d) / self.sdY)) >= self.clock_z)
        if clock:
            # every price change = fair move (E @ root moves) + this tick's impact decay + noise; the decay is
            # only known on average, so products carrying impact are less trusted in the fit
            dI = self.I * (self.decay - 1.0)
            dg = self.gap * (PHI - 1.0)                                 # the formula gap decays too
            y = d - dI - dg
            var = self.var_g + (self.tick / pub) ** 2 / 6.0 + (self.decay_sd * self.I) ** 2
            w = 1.0 / np.sqrt(var)
            keep = np.ones(len(d), dtype=bool)
            x = np.zeros(len(self.ridx))
            for _ in range(3):
                x = np.linalg.lstsq(self.E[keep] * w[keep, None], y[keep] * w[keep], rcond=None)[0]
                res = y - self.E @ x
                new_keep = np.abs(res) * w <= 4.0
                if np.array_equal(new_keep, keep) or new_keep.sum() < len(x):
                    break
                keep = new_keep
            # outliers are new impact; inliers split their residual by how much of their variance is decay
            self.root_move = x
            gain = np.where(keep, (self.decay_sd * self.I) ** 2 / var, 1.0)
            self.I += dI + gain * res
            if not boundary:
                self.u = min(self.u + 1, TICKS - 1)
            self.dbg = (int(keep.sum()), True)
        else:
            self.I += d                     # nothing else moves on an impact update
            self.dbg = (0, False)
        self.I = np.clip(self.I, -0.05, 0.05)
        self.pub = pub
        self._levels(clock_step=clock)

    def _levels(self, clock_step=False):
        self.fair = self.pub * np.exp(-self.I)
        self.r = self.fair[self.ridx]
        self.V = self.C @ self.r
        if clock_step:
            # on a formula product log(published / formula value) = impact + its own gap: split it, trusting the
            # gap less the more impact the product carries
            f = self.is_formula
            z = np.log(np.maximum(self.pub[f], 1e-9) / np.maximum(self.V[f], 1e-9))
            shrink = 4e-8 / (4e-8 + (0.20 * self.I[f]) ** 2)
            self.gap[f] = np.clip(shrink * (z - self.I[f]), -0.005, 0.005)
            self.I[f] = np.clip(z - self.gap[f], -0.05, 0.05)
            self.fair = self.pub * np.exp(-self.I)
        # values without the price events: a customer's side never sees the events that land after its interval
        self.Vef = self.V if self.J is None or not self.J.any() else self.C @ (self.r * np.exp(-self.J))

    def _events(self, market):
        """Price events: at a boundary inside an announced window, was this root's move the jump? Posterior of
        'landed now' (prior 1 / intervals left in the window; size lognormal with the announced mean) against
        one update of ordinary noise. A landed jump goes into J; a jump too small to see is left in the prices."""
        if self.root_move is None:
            return
        rpos = {p: j for j, p in enumerate(self.roots)}
        for k, e in enumerate(market.get("events") or ()):
            key = (e.get("product_id"), e.get("first_interval"), e.get("last_interval"))
            j = rpos.get(e.get("product_id"))
            if key in self.ev_done or j is None:
                continue
            first, last = int(e.get("first_interval") or 0), int(e.get("last_interval") or 0)
            if self.iv < first:
                continue
            if self.iv > last:
                self.ev_done.add(key)
                continue
            x = float(self.root_move[j])
            mean = max(float(e.get("mean_abs_pct") or 1.0) / 100.0, 1e-4)
            # never forced: a small jump that landed unseen earlier must not be swapped for ordinary noise
            # (by the window's end a small jump has often landed unseen, so the prior stays low)
            prior = min(1.0 / (last - self.iv + 1), 0.15)
            s = math.sqrt(self.s2[j])
            if abs(x) < 2.5 * s:
                continue
            ax = max(abs(x), 1e-6)
            mu = math.log(mean) - 0.125
            f1 = 0.5 * math.exp(-0.5 * ((math.log(ax) - mu) / 0.5) ** 2) / (ax * 0.5 * math.sqrt(2 * math.pi))
            f0 = math.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
            if prior * f1 <= (1.0 - prior) * f0:
                continue
            self.J[j] += x
            self.ev_done.add(key)
        self._levels()

    def _exposures(self):
        """Per product: share of value on each root (E), variance per update of its value, regression on it."""
        V = np.maximum(self.V, 1e-9)
        self.E = self.C * self.r[None, :] / V[:, None]
        var = (self.E ** 2) @ self.s2
        self.varY = np.maximum(var, 1e-12)
        self.sdY = np.sqrt(self.varY)
        self.B = self.E * self.s2[None, :] / self.varY[:, None]
        cap = np.maximum(self.imax_l[self.ridx], 1.0)
        self.lam = self.risk_bp * 1e-4 / (cap * self.r)
        self.quad = (self.E ** 2) @ self.lam            # per currency of product value

    # ----------------------------------------------------------------------------------------------
    # tips
    # ----------------------------------------------------------------------------------------------
    def _new_interval(self, market):
        iv = int(market.get("interval_id") or 0)
        if market.get("closing") and iv == self.iv:
            # the final match opens the closing window with the same interval_id and no RFQs: move the clock on by
            # that boundary and keep every tip (the generic path would reset the clock and drop this interval's tips)
            self.clock, self.u = iv * TICKS, 0
            self.root_move = None
            self._observe(market, boundary=True)
            self._exposures()
            self._activate()
            return
        if iv < self.iv:
            self._reset()
            self._setup(market)
        if self.iv > 0 and iv == self.iv + 1:
            # sticky: one good interval in a starved stretch is not enough to dump a big batch again
            self.hedge_rate = 0.6 * self.hedge_rate + 0.4 * self.hedges_seen
            self.lagging = self.hedge_rate < self.lag_hedges
        self.hedges_seen = 0
        self.iv, self.u = iv, 0
        self.clock = (iv - 1) * TICKS
        self.root_move = None
        self._observe(market, boundary=True)
        self._events(market)
        self._exposures()
        # score the tips whose horizon ends now
        old = self.tips.pop(iv - HORIZON // TICKS, None)
        if old is not None and len(old[0]):
            p, sgn, c, v0, _ = old
            mv = np.log(self.Vef[p] / v0)
            keep = mv != 0
            right = (np.sign(mv) == sgn) & keep
            for ci, ok, k in zip(c, right, keep):
                if k:
                    self.count[ci] += 1.0
                    self.right[ci] += float(ok)
        for key in [k for k in self.tips if k < iv - HORIZON // TICKS]:
            del self.tips[key]
        # this interval's RFQs
        p, sgn, c = [], [], []
        for o in market.get("active_orders") or ():
            oid = o.get("order_id")
            if oid in self.seen:
                continue
            self.seen.add(oid)
            pi = self.idx.get(o.get("product_id"))
            if pi is None:
                continue
            p.append(pi)
            sgn.append(1.0 if o.get("side") == "BUY" else -1.0)
            c.append(self._cust(o.get("customer_id")))
        if len(self.seen) > 20000:
            self.seen = set()
        p = np.array(p, dtype=int)
        self.tips[iv] = (p, np.array(sgn), np.array(c, dtype=int), self.Vef[p].copy() if len(p) else np.zeros(0),
                         self.clock)
        self._activate()

    def _activate(self):
        """Stack the live tips with their current accuracy; drop the uninformative ones."""
        x = self._accuracy()
        parts = [t for t in self.tips.values() if len(t[0])]
        if not parts:
            self.active = None
            return
        p = np.concatenate([t[0] for t in parts])
        sgn = np.concatenate([t[1] for t in parts])
        c = np.concatenate([t[2] for t in parts])
        v0 = np.concatenate([t[3] for t in parts])
        t0 = np.concatenate([np.full(len(t[0]), t[4], dtype=float) for t in parts])
        xx = x[c]
        keep = np.abs(2 * xx - 1) >= self.min_dev
        self.active = (p[keep], sgn[keep], xx[keep], v0[keep], t0[keep]) if keep.any() else None

    def _alpha(self, exclude_from=None):
        """Expected log move of every root over the tips' remaining horizons."""
        m = np.zeros(len(self.ridx))
        if self.active is None:
            return m
        p, sgn, x, v0, t0 = self.active
        if exclude_from is not None:
            k = t0 < exclude_from
            p, sgn, x, v0, t0 = p[k], sgn[k], x[k], v0[k], t0[k]
        tau = HORIZON - ((self.clock + self.u) - t0)
        k = tau > 0
        if not k.any():
            return m
        p, sgn, x, v0, tau = p[k], sgn[k], x[k], v0[k], tau[k]
        sd = np.sqrt(tau * self.varY[p])
        z = np.log(self.Vef[p] / v0) / sd
        d = 2 * x - 1
        e = sgn * d * sd * _norm_pdf(z) / ((1 - x) + d * _norm_cdf(sgn * z))
        # only the part of a tip's move before settlement (the close's 3 ticks + the settlement delay) is ours
        settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - (self.clock + self.u)
        e = e * np.clip(settle / tau, 0.0, 1.0)
        return self.B[p].T @ e

    # ----------------------------------------------------------------------------------------------
    # positions and limits
    # ----------------------------------------------------------------------------------------------
    def _positions(self, portfolio):
        pos = portfolio.get("positions") or {}
        return np.array([float(pos.get(p, 0.0) or 0.0) for p in self.ids])

    def _caps(self, closing):
        """(long cap, short cap) per product and the group cap checked next, margin included."""
        if closing:
            w = 0.0
        else:
            left = self.n_intervals - self.iv
            w = 1.0 if left >= self.ramp else max(0.0, left / max(self.ramp, 1))
        lo = self.smax_l + w * (self.imax_l - self.smax_l)
        so = self.smax_s + w * (self.imax_s - self.smax_s)
        cap_l = np.minimum(lo, self.mrisk) - self.margin
        cap_s = np.minimum(so, self.mrisk) - self.margin
        gcap = np.minimum(self.g_ses + w * (self.g_int - self.g_ses), self.g_risk) - self.margin
        return cap_l, cap_s, gcap

    def _breaches(self, portfolio):
        return int(portfolio.get("breach_count", portfolio.get("breaches", 0)) or 0)

    # ----------------------------------------------------------------------------------------------
    # exchange trades
    # ----------------------------------------------------------------------------------------------
    def _bounds(self, q):
        """Positions with and without our trades still in flight (sent, not yet in the portfolio)."""
        if self.inflight is None:
            return q, q
        p = q + self.inflight[0]
        return np.maximum(q, p), np.minimum(q, p)

    def _track(self, portfolio, trades):
        """Remember trades just sent until the portfolio's exchange fill count shows them all."""
        n = int(np.count_nonzero(trades))
        if n:
            base = int(portfolio.get("exchange_trades") or 0)
            prev = self.inflight[0] if self.inflight is not None else 0.0
            self.inflight = (prev + trades, base + n)

    def _settle_inflight(self, portfolio):
        if self.inflight is not None and int(portfolio.get("exchange_trades") or 0) >= self.inflight[1]:
            self.inflight = None

    def _alpha_trades(self, q, m, cap_l, cap_s, gcap, guard, dm=None):
        """Lots to trade per product: buy while the expected move after risk beats fee + walk + the impact
        already in the price. Formula products count too (trade_formula): each has its own book and limit.
        dm: only trade as far as this change of view justifies (the boundary trades on new tips)."""
        X = (q * self.V) @ self.E
        mu = self.E @ (m - self.lam * X)
        fee = self.fee * (1 + (0.0 if self.closing_now else self.exit_frac)) + (self.race_bp * 1e-4 if self.lagging else 0.0)
        slope = 1.0 / self.k + self.quad * self.V
        # impact in the price: a cost when trading into it; trading against it (betting it decays) only while we
        # keep up with the clock, since a lagging estimate turns the fade into a loss
        fade = 0.0 if self.lagging else self.fade
        cost_up = np.maximum(self.I, 0.0) + fade * np.minimum(self.I, 0.0)
        cost_dn = np.maximum(-self.I, 0.0) + fade * np.minimum(-self.I, 0.0)
        buy = np.floor((mu - fee - cost_up - self.gap) / slope)
        sell = np.floor((-mu - fee - cost_dn + self.gap) / slope)
        n = np.where(buy >= 1, buy, np.where(sell >= 1, -sell, 0.0))
        if dm is not None:
            lim = np.floor(np.abs(self.E @ dm) / slope)
            n = np.where(np.sign(n) == np.sign(self.E @ dm), np.sign(n) * np.minimum(np.abs(n), lim), 0.0)
        if not self.trade_formula:
            n[self.is_formula] = 0.0
        n = np.clip(n, -self.max_lots, self.max_lots)
        tot = np.abs(n).sum()
        if self.lagging and tot > self.call_lots:
            # keep the trades with the most edge per lot
            score = np.where(n > 0, mu - np.maximum(self.I, 0.0), -mu - np.maximum(-self.I, 0.0))
            keep_n, order = 0.0, np.argsort(-np.where(n != 0, score, -np.inf))
            for i in order:
                if n[i] == 0:
                    break
                room = self.call_lots - keep_n
                if room <= 0:
                    n[i] = 0.0
                    continue
                n[i] = np.sign(n[i]) * min(abs(n[i]), room)
                keep_n += abs(n[i])
        pu = self.pend_up if self.pend_up is not None else 0.0
        pd = self.pend_dn if self.pend_dn is not None else 0.0
        hi, lo = self._bounds(q)
        n = np.minimum(n, np.maximum(np.floor(cap_l - hi - pu), 0.0))
        n = np.maximum(n, -np.maximum(np.floor(cap_s + lo - pd), 0.0))
        if guard:
            n = np.where(np.abs(q + n) < np.abs(q), n, 0.0)
        # group caps: largest trades first, each within the room the group has left
        if len(self.g_int) and n[self.in_group].any():
            gu = self.G @ hi + (self.G @ pu if self.pend_up is not None else 0.0)
            gd = self.G @ lo - (self.G @ pd if self.pend_dn is not None else 0.0)
            for i in np.nonzero(n * self.in_group)[0][np.argsort(-np.abs(n[np.nonzero(n * self.in_group)[0]]))]:
                s = 1.0 if n[i] > 0 else -1.0
                x = abs(n[i])                   # lots in the trade's own direction; groups only shrink it
                for gi in self.g_of[i]:
                    w = self.G[gi, i]
                    room = gcap[gi] - gu[gi] if s > 0 else gcap[gi] + gd[gi]
                    x = min(x, max(0.0, math.floor(room / w)))
                x = s * x
                n[i] = x
                for gi in self.g_of[i]:
                    if x > 0:
                        gu[gi] += self.G[gi, i] * x
                    else:
                        gd[gi] += self.G[gi, i] * x
        return n

    def _limit_trades(self, q, cap_l, cap_s, gcap, closing):
        """Trades that bring products and groups back inside the limit checked next."""
        out = np.zeros(len(q))
        over_l = q - cap_l
        over_s = -cap_s - q
        out = np.where(over_l > 0, -np.ceil(over_l), out)
        out = np.where(over_s > 0, np.ceil(over_s), out)
        if len(self.g_int):
            qq = q + out
            gp = self.G @ qq
            for gi in np.nonzero(np.abs(gp) > gcap)[0]:
                excess = abs(gp[gi]) - gcap[gi]
                s = np.sign(gp[gi])
                members = np.nonzero(self.G[gi])[0]
                # the member carrying most of the group's sign, cheapest per unit of group exposure first
                order = sorted(members, key=lambda j: -(self.G[gi, j] * qq[j] * s))
                for j in order:
                    if excess <= 0:
                        break
                    w = self.G[gi, j]
                    have = qq[j] * s
                    if have <= 0:
                        continue
                    units = min(math.ceil(excess / w), math.floor(have))
                    if units <= 0:
                        continue
                    out[j] -= s * units
                    qq[j] -= s * units
                    excess -= units * w
        return out

    def _orders(self, trades):
        res = []
        for i in np.nonzero(trades)[0]:
            qty = float(abs(trades[i]))
            if qty >= 1:
                res.append((self.ids[i], "BUY" if trades[i] > 0 else "SELL", qty))
        return res

    # ----------------------------------------------------------------------------------------------
    # winning customer quotes
    # ----------------------------------------------------------------------------------------------
    def _win_curves(self):
        """Chance of winning against how much worse than fair (bp) the quote is for the customer, per class
        (0 right more often, 1 wrong more often, 2 neither): learnt counts, smoothed, on a prior, non-increasing."""
        prior = self.win_top / (1.0 + np.exp((EGRID - self.win_mid) / self.win_width))
        kern = np.array([0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05])
        W = np.zeros((3, len(EGRID)))
        for c in range(3):
            n = np.convolve(self.wcnt[c], kern, mode="same")
            f = np.convolve(self.wwin[c], kern, mode="same")
            w = (f + self.win_n0 * prior) / (n + self.win_n0)
            W[c] = _pava_decreasing(w, n + self.win_n0)
        self.W = W

    def _learn_fills(self, q):
        """Which of last interval's quotes were filled: position change at the match, less our own trades."""
        P0, lq, sent = self.att
        self.att = None
        if not lq:
            return
        fills = q - P0 - sent
        by = {}
        for i, dq, j, c in lq:
            by.setdefault(i, []).append((dq, j, c))
        for i, quotes in by.items():
            target = fills[i]
            n = len(quotes)
            if n > 4:
                continue
            match = None
            for mask in range(1 << n):
                s = sum(quotes[k][0] for k in range(n) if mask >> k & 1)
                if abs(s - target) < 0.5:
                    if match is not None:
                        match = -1
                        break
                    match = mask
            if match is None or match < 0:
                continue
            for k, (dq, j, c) in enumerate(quotes):
                self.wcnt[c, j] += 1.0
                self.wwin[c, j] += float(match >> k & 1)

    # ----------------------------------------------------------------------------------------------
    # callbacks
    # ----------------------------------------------------------------------------------------------
    def on_market(self, market, portfolio, exchange=None):
        try:
            if not self.ready:
                self._setup(market)
            self._new_interval(market)
            q = self._positions(portfolio)
            self._settle_inflight(portfolio)
            self.wcnt *= self.win_keep
            self.wwin *= self.win_keep
            self._win_curves()
            sent = np.zeros(len(q))
            self.att = (q.copy(), self.lq, sent)
            self.lq = []
            if not self.fast or market.get("closing") or self.lagging:
                return None
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(False)
            m_new = self._alpha()
            m_old = self._alpha(exclude_from=self.clock)
            trades = self._alpha_trades(q, m_new, cap_l, cap_s, gcap, guard, dm=m_new - m_old)
            sent += trades
            orders = self._orders(trades)
            if not orders:
                return None
            self._track(portfolio, trades)
            return [{"type": "trades", "trades": [{"product_id": p, "side": s, "quantity": x} for p, s, x in orders]}]
        except Exception:
            return None

    def quote(self, orders, market, portfolio):
        try:
            if not self.ready:
                self._setup(market)
                self._new_interval(market)
            self._observe(market, boundary=False)
            q = self._positions(portfolio)
            self._settle_inflight(portfolio)
            hi, lo = self._bounds(q)          # our trades still in flight may land before these quotes fill
            m = self._alpha()
            X = (q * self.V) @ self.E
            g = m - self.lam * X
            gp = self.E @ g
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(bool(market.get("closing")))
            ghi = self.G @ hi if len(self.g_int) else None
            glo = self.G @ lo if len(self.g_int) else None
            xhat = self._accuracy()
            oid, ii, dq, cl = [], [], [], []
            for o in orders:
                i = self.idx.get(o.get("product_id"))
                qty = float(o.get("quantity") or 0.0)
                if i is None or qty <= 0:
                    continue
                oid.append(o["order_id"])
                ii.append(i)
                dq.append(-qty if o.get("side") == "BUY" else qty)
                c = self.cust.get(o.get("customer_id"))
                x = xhat[c] if c is not None and c < len(xhat) else 0.5
                cl.append(0 if x >= 0.52 else 1 if x <= 0.48 else 2)
            out = {}
            if not oid:
                self.lq = []
                return out
            ii = np.array(ii)
            dq = np.array(dq)
            cl = np.array(cl)
            qty = np.abs(dq)
            a = -np.sign(dq)                         # +1: we sell (an ask), -1: we buy (a bid)
            val = self.V[ii]
            fair = self.fair[ii]
            res = val * (1.0 + gp[ii]) - 0.5 * dq * val * val * self.quad[ii]
            price = fair[:, None] * (1.0 + a[:, None] * EGRID[None, :] * 1e-4)
            value = (a[:, None] * (price - res[:, None]) * qty[:, None] + self.order_value
                     + self.notional_bps * 1e-4 * (fair * qty)[:, None])
            obj = value * self.W[cl]
            j = np.argmax(obj, axis=1)
            best = obj[np.arange(len(ii)), j]
            px = price[np.arange(len(ii)), j]
            up = np.zeros(len(q))
            dn = np.zeros(len(q))
            gup = np.zeros(len(self.g_int))
            gdn = np.zeros(len(self.g_int))
            lq = []
            for k in np.argsort(-best):
                o, i, d = oid[k], ii[k], dq[k]
                if best[k] <= 0 or px[k] <= 0:
                    out[o] = None
                    continue
                if d > 0:
                    ok = hi[i] + up[i] + d <= cap_l[i]
                else:
                    ok = lo[i] - dn[i] + d >= -cap_s[i]
                if ok:
                    for gi in self.g_of[i]:
                        w = self.G[gi, i]
                        if (d > 0 and ghi[gi] + gup[gi] + w * d > gcap[gi]) or (
                                d < 0 and glo[gi] - gdn[gi] + w * d < -gcap[gi]):
                            ok = False
                            break
                if ok and guard:
                    gq = self.G @ q
                    ok = abs(q[i] + d) < abs(q[i]) and all(
                        abs(gq[gi] + self.G[gi, i] * d) < abs(gq[gi]) for gi in self.g_of[i])
                if not ok:
                    out[o] = None
                    continue
                if d > 0:
                    up[i] += d
                    for gi in self.g_of[i]:
                        gup[gi] += self.G[gi, i] * d
                else:
                    dn[i] -= d
                    for gi in self.g_of[i]:
                        gdn[gi] -= self.G[gi, i] * d
                t = self.tick[i]
                p = math.floor(px[k] / t + 1e-9) * t if d > 0 else math.ceil(px[k] / t - 1e-9) * t
                if p <= 0:
                    out[o] = None
                    continue
                out[o] = round(p, 10)
                lq.append((int(i), float(d), int(j[k]), int(cl[k])))
            self.pend_up, self.pend_dn = up, dn
            self.lq = lq
            return out
        except Exception:
            return {}

    def hedge(self, market, portfolio):
        try:
            if not self.ready:
                self._setup(market)
                self._new_interval(market)
            self._observe(market, boundary=False)
            closing = bool(market.get("closing"))
            self.closing_now = closing
            self.hedges_seen += 1
            q = self._positions(portfolio)
            # the runner calls hedge() only when none of our trades are in flight: the portfolio has them all
            self.inflight = None
            if self.att is not None:
                self._learn_fills(q)
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(closing)
            fix = self._limit_trades(q, cap_l, cap_s, gcap, closing)
            if closing:
                self.pend_up = self.pend_dn = None
            m = self._alpha()
            trades = fix + self._alpha_trades(q + fix, m, cap_l, cap_s, gcap, guard)
            orders = self._orders(trades)
            if orders:
                self._track(portfolio, trades)
            return orders
        except Exception:
            return []
