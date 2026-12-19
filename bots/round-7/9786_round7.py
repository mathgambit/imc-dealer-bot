import bisect
import gc
import math
import os
import time

import numpy as np

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"


RULES = """K051,2*K033
K052,2*K014
K053,0.25*K027 + 0.5*K001 + 2*K051 + 0.25*K028
K054,K049 + 2*K030
K055,2*K012 + K024 + 0.25*K045 + 0.25*K051
K056,2*K052 + 0.25*K027 + 2*K036 + 1.5*K032
K057,0.5*K028 + 0.5*K041 + 0.25*K051
K058,2*K050 + 1.5*K048 + 2*K024 + 0.25*K002 + 1.5*K054
K059,2*K021
K060,K033 + 1.5*K049
K061,0.5*K007
K062,2*K011 + 0.25*K048 + K056 + 1.5*K034 + 1.5*K029
K063,2*K031 + 1.5*K037 + 1.5*K045
K064,K037 + K005 + 0.5*K054 + 0.25*K043
K065,2*K063
K066,1.5*K049 + 0.5*K040 + 2*K020 + 1.5*K035 + K032
K067,0.25*K057 + 2*K014 + 0.25*K027 + 2*K011 + 2*K018
K068,0.5*K017 + 2*K028 + K061
K069,0.25*K057 + 1.5*K037
K070,K031 + 0.5*K032 + 0.5*K043 + 1.5*K020 + 1.5*K069
K071,1.5*K018 + K027 + 0.25*K047 + 1.5*K049 + 0.25*K002
K072,0.25*K006 + 0.5*K025 + 2*K039 + K062 + 1.5*K005
K073,1.5*K012
K074,1.5*K028 + 1.5*K039
K075,3*K049
K076,2*K030 + 1.5*K023 + K016 + 0.25*K050 + 0.25*K008
K077,1.5*K023
K078,0.5*K028 + 0.5*K017 + 0.25*K001 + K016
K079,0.5*K035 + 0.5*K033 + 0.25*K031 + 2*K029
K080,2*K003 + 0.25*K034 + 0.25*K020 + 2*K014 + 0.25*K012
K081,2*K052 + 1.5*K044 + 0.25*K012 + 0.25*K026 + 1.5*K040
K082,K043 + 0.25*K024
K083,0.5*K081 + 0.5*K073
K084,0.25*K027 + 0.5*K011
K085,2*K040 + 0.5*K027 + 0.25*K051 + 0.5*K066 + 2*K033
K086,0.25*K047 + 0.5*K013 + K050 + K042 + 2*K038
K087,1.5*K038 + 0.5*K023 + 0.5*K076 + 0.5*K007 + K020
K088,2*K010 + 0.25*K031 + 0.25*K019
K089,0.25*K042 + 0.25*K051
K090,1.5*K026
K091,0.25*K088 + 0.5*K083
K092,0.5*K013
K093,K041 + 2*K057
K094,1.5*K078 + 2*K039 + 1.5*K062 + 0.5*K028
K095,0.5*K033 + 0.25*K006 + K007 + K005
K096,2*K047 + 0.5*K005 + 2*K024 + 2*K037 + K043
K097,0.25*K008 + 2*K036 + 0.5*K012 + 0.25*K024
K098,K021 + 0.25*K031 + K020
K099,0.25*K043 + K007 + K050 + 0.5*K026 + 0.5*K039
K100,3*K018
K101,0.5*K029 + K027 + K019
K102,1.5*K041 + 0.5*K087 + 2*K048 + 0.5*K012 + 2*K039
K103,2*K050 + K010 + 2*K001 + K078 + 2*K026
K104,2*K096 + 1.5*K012 + 0.25*K054 + 0.5*K018
K105,2*K069
K106,1.5*K044
K107,0.25*K013 + 2*K005
K108,0.25*K019 + 0.25*K061
K109,1.5*K002 + 1.5*K026 + 2*K090 + 2*K012 + 0.25*K062
K110,0.5*K032 + 0.5*K050 + 1.5*K048
K111,1.5*K004
K112,K083 + 2*K021 + 1.5*K024
K113,0.25*K015 + 2*K006 + 0.25*K037 + 0.5*K104 + K036
K114,0.5*K038 + 2*K002 + 0.5*K027
K115,0.25*K012 + 2*K017 + 0.25*K032
K116,0.25*K051 + 0.25*K025
K117,0.5*K015 + K025 + K006
K118,3*K022
K119,0.25*K103 + K037
K120,0.5*K018 + 0.25*K113 + 0.5*K010 + 1.5*K012 + K088
K121,0.25*K032 + 1.5*K039 + 2*K001
K122,1.5*K008
K123,0.25*K023 + 1.5*K019 + 2*K022
K124,1.5*K041 + 2*K053 + 0.5*K033 + K018
K125,3*K003
K126,0.5*K110 + 2*K047
K127,3*K045
K128,1.5*K011 + 2*K049 + 0.25*K045 + 1.5*K047
K129,1.5*K001 + 0.25*K006 + 0.25*K017 + 0.5*K038
K130,1.5*K023 + 2*K019
K131,K037 + 1.5*K032 + 2*K017
K132,K011 + 2*K015
K133,K047 + 1.5*K016
K134,1.5*K032 + 0.25*K020 + 2*K074 + 0.25*K042 + 0.5*K004
K135,1.5*K025 + 0.25*K005 + 0.5*K094
K136,0.5*K094
K137,0.25*K052 + K046
K138,1.5*K025 + K015 + 0.5*K102 + 0.5*K129
K139,1.5*K048 + 1.5*K019 + 1.5*K002 + 1.5*K055 + K122
K140,2*K119 + 2*K030 + 1.5*K011 + 0.25*K103 + K080
K141,1.5*K010 + 1.5*K111 + 0.5*K108 + 1.5*K033
K142,1.5*K007 + K046 + 0.25*K047 + 0.5*K013
K143,2*K034
K144,1.5*K050 + 1.5*K027 + 0.5*K002 + K010 + 1.5*K036
K145,3*K039
K146,K079 + 2*K046 + 1.5*K033 + K065
K147,3*K030
K148,1.5*K005
K149,3*K011
K150,0.5*K040 + 1.5*K005
K151,2*K007 + K002
K152,0.5*K033 + K124 + 2*K015
K153,K019 + 2*K004 + 0.25*K039 + 0.25*K021
K154,0.25*K014 + 0.25*K024
K155,0.5*K035 + 0.5*K118 + 0.25*K029 + 1.5*K039 + 0.25*K016
K156,3*K093
K157,2*K047
K158,0.5*K147
K159,1.5*K021 + 0.5*K005 + 0.5*K023 + 0.5*K111
K160,2*K009 + 2*K029 + K043 + 2*K027
K161,2*K004 + K027 + 0.5*K011 + 0.5*K035
K162,0.25*K017 + 1.5*K042 + 0.5*K013 + 0.25*K005 + 0.5*K009
K163,1.5*K061 + 1.5*K021
K164,K101 + 0.25*K027 + 0.25*K002 + K018 + 0.5*K025
K165,1.5*K013 + 0.5*K019
K166,0.5*K064 + K018
K167,0.5*K012 + 0.5*K037 + 2*K003 + K038 + 1.5*K009
K168,2*K120 + 0.5*K024 + 0.5*K109
K169,3*K050
K170,0.25*K026 + 1.5*K030 + K027 + K041
K171,K025 + K030 + 0.25*K047
K172,2*K037
K173,2*K156 + 0.5*K020 + 1.5*K041 + 0.25*K142 + 0.25*K002
K174,K035 + 0.5*K032 + 1.5*K001 + 2*K118 + 2*K027
K175,2*K017 + 2*K022 + 0.25*K163
K176,3*K049
K177,0.25*K030 + 0.25*K003 + 1.5*K046 + 0.25*K047
K178,1.5*K048
K179,0.25*K022 + 0.5*K044 + 0.25*K001
K180,3*K031
K181,0.5*K017 + K030
K182,1.5*K023 + 2*K037
K183,1.5*K001 + 0.5*K032 + 0.5*K049
K184,1.5*K129 + 0.5*K026 + 0.25*K003 + 0.25*K045
K185,2*K045
K186,1.5*K007 + K014
K187,1.5*K024
K188,K156 + 1.5*K039 + 1.5*K051 + 0.5*K023
K189,2*K021 + 1.5*K151
K190,2*K048 + 0.5*K070 + 0.25*K156 + 0.5*K012
K191,1.5*K077 + 0.5*K020 + 0.25*K102
K192,K085 + 2*K043
K193,2*K110 + 2*K040 + 0.25*K035 + 0.5*K001
K194,3*K044
K195,0.25*K016 + 1.5*K018
K196,0.25*K015 + 0.5*K066 + 2*K043 + 0.25*K042 + 1.5*K003
K197,2*K005 + 0.5*K015 + 0.25*K021 + 1.5*K017
K198,2*K076 + 0.25*K012 + 0.25*K015 + 0.25*K037 + 0.5*K048
K199,0.25*K036 + 0.25*K045
K200,0.5*K072
K201,0.5*K046
K202,1.5*K049 + 0.25*K004 + 0.25*K035 + 0.5*K136
K203,2*K050 + 2*K011 + 0.5*K035 + 0.25*K051
K204,2*K009 + 0.25*K102 + 1.5*K020 + 0.25*K043 + 1.5*K039
K205,0.25*K005 + 2*K007 + 0.5*K118 + 2*K013 + 0.25*K046
K206,2*K049 + K202 + 2*K015
K207,0.25*K028 + K045 + K174 + 0.25*K027 + 0.5*K020
K208,2*K161
K209,1.5*K019 + 1.5*K006 + 1.5*K190
K210,0.5*K003
K211,K145 + K037 + 0.25*K022
K212,K017 + K019 + K038 + 0.25*K010
K213,1.5*K047 + 0.25*K028 + 0.5*K022 + 1.5*K039
K214,0.5*K020 + 0.25*K013 + 0.5*K129 + 2*K014 + K048
K215,1.5*K032
K216,1.5*K012 + 1.5*K003
K217,1.5*K063
K218,K007 + 2*K009
K219,K044 + K101
K220,0.25*K049 + 2*K047
K221,0.5*K052
K222,K040 + 0.5*K036 + 0.25*K016 + 1.5*K007
K223,3*K046
K224,2*K221 + K022 + K025 + 0.5*K039 + K013
K225,2*K017 + 0.25*K042 + K033 + 0.25*K024
K226,0.5*K021 + 0.25*K026
K227,2*K011 + 0.5*K035
K228,2*K021 + 2*K175
K229,K033 + 0.5*K018 + 0.5*K030 + 0.25*K046 + 2*K138
K230,2*K038 + 0.5*K071
K231,K014 + 0.5*K044 + 1.5*K028 + 1.5*K055
K232,0.5*K005 + 0.5*K019 + 2*K227 + 2*K012 + 1.5*K027
K233,0.5*K012 + 0.25*K037 + 1.5*K017 + 0.5*K095 + K129
K234,K015 + 0.5*K030
K235,1.5*K007 + 0.5*K200 + 0.25*K049 + K162 + 1.5*K024
K236,2*K014 + 0.25*K008 + 0.25*K047
K237,1.5*K114 + 2*K035 + K045
K238,2*K007
K239,0.5*K026 + 2*K031 + 0.25*K008 + 2*K045 + 2*K037
K240,2*K175 + 1.5*K084 + 2*K094
K241,0.5*K001 + K008 + 0.5*K016 + 2*K044
K242,0.25*K034 + K119 + 2*K038
K243,2*K206 + 1.5*K044
K244,0.5*K038 + 1.5*K039
K245,1.5*K041
K246,0.5*K029 + 1.5*K045 + 1.5*K007 + 2*K005 + K071
K247,1.5*K040 + 2*K003
K248,K036 + 2*K009 + 0.25*K084
K249,0.5*K034 + 1.5*K030 + 2*K040 + 2*K133
K250,2*K048
K251,3*K029
K252,1.5*K036 + 1.5*K024 + 0.5*K039
K253,1.5*K136
K254,3*K038
K255,1.5*K049
K256,0.5*K033
K257,1.5*K039 + 0.25*K011 + 0.25*K012
K258,0.5*K008 + K032 + 1.5*K042
K259,2*K006 + 0.25*K005 + 0.25*K099 + K105 + 0.25*K023
K260,0.25*K109 + 1.5*K039
K261,0.25*K023 + 0.25*K005 + 0.5*K013 + 0.25*K046 + 2*K079
K262,1.5*K050 + 1.5*K016 + K030 + K004 + 0.5*K005
K263,0.5*K047
K264,3*K017
K265,0.5*K001
K266,0.5*K072 + 0.5*K151 + K219
K267,0.25*K030 + 0.5*K013 + 0.5*K229 + 1.5*K035 + 1.5*K191
K268,K046 + K266 + 0.5*K228
K269,0.5*K175
K270,1.5*K020 + 1.5*K032
K271,K076 + K013 + 1.5*K040 + K021 + K042
K272,0.25*K025 + 0.25*K005 + 0.25*K019 + K004
K273,1.5*K006
K274,1.5*K036 + 0.5*K032
K275,0.5*K049 + 0.5*K023 + 0.5*K027 + K042
K276,2*K006
K277,2*K024 + 0.25*K041 + 1.5*K003 + 2*K005
K278,2*K010
K279,0.25*K033 + 0.25*K032 + 0.25*K010 + 0.25*K023
K280,2*K028 + 2*K014
K281,2*K022
K282,K006 + 1.5*K108 + 2*K014
K283,2*K022 + 2*K146 + 2*K040
K284,K034 + 1.5*K173 + 0.5*K030 + 1.5*K027
K285,K039 + 0.5*K281 + 1.5*K007 + 2*K085
K286,2*K015 + 2*K034
K287,0.5*K049 + 2*K048 + 0.25*K038
K288,0.25*K001 + 0.25*K002 + 2*K022 + 0.25*K047
K289,0.5*K035 + 0.5*K036 + 1.5*K014
K290,2*K017 + 0.5*K207 + 1.5*K009
K291,0.5*K033 + 0.5*K022 + K006
K292,2*K034
K293,0.5*K012 + 2*K015 + 2*K044 + 0.25*K009
K294,3*K027
K295,K007 + 0.25*K032 + 0.5*K020
K296,1.5*K289 + 0.5*K037 + 2*K019 + 0.25*K030
K297,2*K151
K298,0.25*K015 + 0.5*K268 + 1.5*K033 + 1.5*K002 + 0.5*K001
K299,K012 + 2*K017 + 0.5*K039
K300,2*K043"""


ROOT_SIGMA = (
    0.003740,
    0.004023,
    0.001857,
    0.003410,
    0.004479,
    0.003212,
    0.002712,
    0.004370,
    0.002722,
    0.002734,
    0.003129,
    0.003041,
    0.003295,
    0.003620,
    0.003205,
    0.003626,
    0.001931,
    0.002816,
    0.001914,
    0.003260,
    0.002015,
    0.002379,
    0.003422,
    0.003426,
    0.004565,
    0.003163,
    0.002149,
    0.004157,
    0.004435,
    0.004602,
    0.003746,
    0.004112,
    0.002706,
    0.002968,
    0.002854,
    0.003259,
    0.001941,
    0.004381,
    0.002086,
    0.004729,
    0.002129,
    0.004634,
    0.002351,
    0.003779,
    0.004391,
    0.003733,
    0.003920,
    0.002674,
    0.004592,
    0.003155,
)


ACCURACY = {
    "FO6W": 0.5,
    "GN9K": 0.4567,
    "GW3U": 0.4353,
    "LG9T": 0.5,
    "OY0D": 0.5,
    "TC6O": 0.5,
    "UA9J": 0.5194,
    "UK4Z": 0.5,
    "VE4H": 0.5612,
    "VS9Y": 0.4459,
    "XC0Y": 0.5409,
    "YW1W": 0.5361,
}

HORIZON = 40
TICKS = 10
SQRT_HALF = math.sqrt(0.5)
PHI = 0.5**0.1
EGRID = np.arange(-40.0, 26.0)


def _norm_pdf(z):
    return 0.3989422804014327 * np.exp(-0.5 * z * z)


def _norm_cdf(z):
    x = np.abs(z) * SQRT_HALF
    t = 1.0 / (1.0 + 0.3275911 * x)
    erf = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t * np.exp(-x * x)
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


class _R7BaseDealer:
    def __init__(
        self,
        risk_bp=8.0,
        exit_frac=0.5,
        order_value=10.0,
        notional_bps=0.0,
        prior_n=800.0,
        min_dev=0.004,
        margin=1.0,
        breach_guard=4,
        ramp=4,
        max_lots=60,
        call_lots=400,
        race_bp=3.0,
        fade=1.0,
        lag_hedges=6,
        fast=True,
        trade_formula=True,
        still_max=16,
        decay_sd=0.12,
        clock_z=0.35,
        win_mid=2.0,
        win_width=2.0,
        win_top=0.8,
        win_n0=10.0,
        win_keep=0.995,
    ):
        self.risk_bp = risk_bp

        self.exit_frac = exit_frac

        self.order_value = order_value

        self.notional_bps = notional_bps

        self.prior_n = prior_n

        self.min_dev = min_dev

        self.margin = margin

        self.breach_guard = breach_guard

        self.ramp = ramp
        self.max_lots = max_lots

        self.call_lots = call_lots
        self.race_bp = race_bp

        self.fade = fade
        self.lag_hedges = lag_hedges

        self.fast = fast
        self.trade_formula = trade_formula

        self.win_mid, self.win_width, self.win_top, self.win_n0, self.win_keep = (
            win_mid,
            win_width,
            win_top,
            win_n0,
            win_keep,
        )

        self.still_max = still_max

        self.decay_sd = decay_sd

        self.clock_z = clock_z
        self.rules = _parse_rules(RULES)
        self._reset()

    def _reset(self):
        self.ready = False
        self.iv = 0
        self.u = 0
        self.ver = None
        self.pub = None
        self.r = None
        self.tips = {}
        self.seen = set()
        self.active = None
        self.pend_up = self.pend_dn = None
        self.n_intervals = 400
        self.lq = []
        self.att = None
        self.wcnt = np.zeros((3, len(EGRID)))
        self.wwin = np.zeros((3, len(EGRID)))
        self._win_curves()
        self.clock = 0
        self.lagging = False
        self.hedges_seen = 0
        self.hedge_rate = 10.0
        self.inflight = None
        self.settle_delay = 1
        self.closing_now = False
        self.J = None
        self.ev_done = set()
        self._alpha_cache = {}
        self._i_arb_cache = None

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
        known = {f"K{i:03d}": s for i, s in enumerate(ROOT_SIGMA, 1)}
        med = float(np.median(ROOT_SIGMA))
        self.s2 = np.array([known.get(p, med) for p in roots]) ** 2
        g = lambda key, default: np.array(
            [float(products[p].get(key) or default) for p in ids]
        )
        self.k = g("liquidity", 1e9)
        self.hl = np.maximum(g("impact_half_life", 10.0), 0.5)
        self.fee = g("fee_rate", 0.0002)
        self.tick = g("tick_size", 0.01)
        self.imax_l, self.imax_s = (
            g("interval_max_long", 1e9),
            g("interval_max_short", 1e9),
        )
        self.smax_l, self.smax_s = g("max_long", 1e9), g("max_short", 1e9)
        self.mrisk = g("max_risk", 1e9)
        self.pen = g("breach_penalty_per_unit", 0.0)
        self.decay = 0.5 ** (0.5 / self.hl)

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
        self.var_g = np.where(self.is_formula, 0.52e-8, 0.1e-8)

        self.cust = {}
        self.x0 = []
        self.right = []
        self.count = []
        self.n_intervals = int((market.get("round") or {}).get("NUM_INTERVALS") or 400)
        self.settle_delay = int(
            (market.get("round") or {}).get("SETTLE_DELAY_INTERVALS") or 1
        )
        self.I = np.zeros(n)
        self.gap = np.zeros(n)
        self.J = np.zeros(nr)
        self.ev_done = set()
        self.r = None
        self.pub = None
        self._n_prod = n
        self._ids_t = tuple(ids)
        self._tick_l = self.tick.tolist()
        self._g_pairs = [
            tuple((gi, float(self.G[gi, i])) for gi in self.g_of[i]) for i in range(n)
        ]
        self._c_nz = [tuple(int(j) for j in np.nonzero(C[i])[0]) for i in range(n)]
        self._c_mask = [sum(1 << j for j in js) for js in self._c_nz]
        self._inv_s2 = 1.0 / np.maximum(self.s2, 1e-12)
        self._inv_k = 1.0 / self.k
        self._inv_2k_l = (0.5 / self.k).tolist()
        self._decay_m1 = self.decay - 1.0
        self._i_arb_cache = None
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

    def _observe(self, market, boundary):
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

        clock = boundary or (
            int((d == 0).sum()) <= self.still_max
            and float(np.median(np.abs(d) / self.sdY)) >= self.clock_z
        )
        if clock:
            dI = self.I * (self.decay - 1.0)
            dg = self.gap * (PHI - 1.0)
            y = d - dI - dg
            var = (
                self.var_g
                + (self.tick / pub) ** 2 / 6.0
                + (self.decay_sd * self.I) ** 2
            )
            w = 1.0 / np.sqrt(var)
            keep = np.ones(len(d), dtype=bool)
            x = np.zeros(len(self.ridx))
            for _ in range(3):
                x = np.linalg.lstsq(
                    self.E[keep] * w[keep, None], y[keep] * w[keep], rcond=None
                )[0]
                res = y - self.E @ x
                new_keep = np.abs(res) * w <= 4.0
                if np.array_equal(new_keep, keep) or new_keep.sum() < len(x):
                    break
                keep = new_keep

            self.root_move = x
            gain = np.where(keep, (self.decay_sd * self.I) ** 2 / var, 1.0)
            self.I += dI + gain * res
            if not boundary:
                self.u = min(self.u + 1, TICKS - 1)
            self.dbg = (int(keep.sum()), True)
        else:
            self.I += d
            self.dbg = (0, False)
        self.I = np.clip(self.I, -0.05, 0.05)
        self.pub = pub
        self._levels(clock_step=clock)

    def _levels(self, clock_step=False):
        self.fair = self.pub * np.exp(-self.I)
        self.r = self.fair[self.ridx]
        self.V = self.C @ self.r
        if clock_step:
            f = self.is_formula
            z = np.log(np.maximum(self.pub[f], 1e-9) / np.maximum(self.V[f], 1e-9))
            shrink = 4e-8 / (4e-8 + (0.20 * self.I[f]) ** 2)
            self.gap[f] = np.clip(shrink * (z - self.I[f]), -0.005, 0.005)
            self.I[f] = np.clip(z - self.gap[f], -0.05, 0.05)
            self.fair[f] = self.pub[f] * np.exp(-self.I[f])
        self.Vef = (
            self.V
            if self.J is None or not self.J.any()
            else self.C @ (self.r * np.exp(-self.J))
        )
        self._i_arb_cache = None
        if clock_step:
            self._alpha_cache.clear()

    def _events(self, market):
        if self.root_move is None:
            return
        rpos = {p: j for j, p in enumerate(self.roots)}
        for k, e in enumerate(market.get("events") or ()):
            key = (e.get("product_id"), e.get("first_interval"), e.get("last_interval"))
            j = rpos.get(e.get("product_id"))
            if key in self.ev_done or j is None:
                continue
            first, last = (
                int(e.get("first_interval") or 0),
                int(e.get("last_interval") or 0),
            )
            if self.iv < first:
                continue
            if self.iv > last:
                self.ev_done.add(key)
                continue
            x = float(self.root_move[j])
            mean = max(float(e.get("mean_abs_pct") or 1.0) / 100.0, 1e-4)

            prior = min(1.0 / (last - self.iv + 1), 0.15)
            s = math.sqrt(self.s2[j])
            if abs(x) < 2.5 * s:
                continue
            ax = max(abs(x), 1e-6)
            mu = math.log(mean) - 0.125
            f1 = (
                0.5
                * math.exp(-0.5 * ((math.log(ax) - mu) / 0.5) ** 2)
                / (ax * 0.5 * math.sqrt(2 * math.pi))
            )
            f0 = math.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
            if prior * f1 <= (1.0 - prior) * f0:
                continue
            self.J[j] += x
            self.ev_done.add(key)
        self._levels()

    def _exposures(self):
        V = np.maximum(self.V, 1e-9)
        E = self.C * self.r[None, :] / V[:, None]
        self.E = E
        E2 = E * E
        self.E2 = E2
        var = E2 @ self.s2
        self.varY = np.maximum(var, 1e-12)
        self.sdY = np.sqrt(self.varY)
        self.B = E * self.s2[None, :] / self.varY[:, None]
        cap = np.maximum(self.imax_l[self.ridx], 1.0)
        lam = self.risk_bp * 1e-4 / (cap * self.r)
        self.lam = lam
        self.quad = E2 @ lam
        LE = E * lam[None, :]
        e_rows = []
        for i, (js, rmask) in enumerate(zip(self._c_nz, self._c_mask)):
            kk = len(js)
            if kk == 1 and abs(float(E[i, js[0]]) - 1.0) < 1e-15:
                j0 = js[0]
                e_rows.append((1, rmask, (j0, float(LE[i, j0]))))
            elif kk == 2:
                j0, j1 = js
                e_rows.append(
                    (
                        2,
                        rmask,
                        (
                            j0,
                            float(E[i, j0]),
                            float(LE[i, j0]),
                            j1,
                            float(E[i, j1]),
                            float(LE[i, j1]),
                        ),
                    )
                )
            elif kk == 3:
                j0, j1, j2 = js
                e_rows.append(
                    (
                        3,
                        rmask,
                        (
                            j0,
                            float(E[i, j0]),
                            float(LE[i, j0]),
                            j1,
                            float(E[i, j1]),
                            float(LE[i, j1]),
                            j2,
                            float(E[i, j2]),
                            float(LE[i, j2]),
                        ),
                    )
                )
            elif kk == 4:
                j0, j1, j2, j3 = js
                e_rows.append(
                    (
                        4,
                        rmask,
                        (
                            j0,
                            float(E[i, j0]),
                            float(LE[i, j0]),
                            j1,
                            float(E[i, j1]),
                            float(LE[i, j1]),
                            j2,
                            float(E[i, j2]),
                            float(LE[i, j2]),
                            j3,
                            float(E[i, j3]),
                            float(LE[i, j3]),
                        ),
                    )
                )
            elif kk == 5:
                j0, j1, j2, j3, j4 = js
                e_rows.append(
                    (
                        5,
                        rmask,
                        (
                            j0,
                            float(E[i, j0]),
                            float(LE[i, j0]),
                            j1,
                            float(E[i, j1]),
                            float(LE[i, j1]),
                            j2,
                            float(E[i, j2]),
                            float(LE[i, j2]),
                            j3,
                            float(E[i, j3]),
                            float(LE[i, j3]),
                            j4,
                            float(E[i, j4]),
                            float(LE[i, j4]),
                        ),
                    )
                )
            else:
                e_rows.append(
                    (
                        0,
                        rmask,
                        (
                            tuple((j, float(E[i, j])) for j in js),
                            tuple((j, float(LE[i, j])) for j in js),
                        ),
                    )
                )
        self._e_rows = e_rows

    def _new_interval(self, market):
        iv = int(market.get("interval_id") or 0)
        if market.get("closing") and iv == self.iv:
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
            self.hedge_rate = 0.6 * self.hedge_rate + 0.4 * self.hedges_seen
            self.lagging = self.hedge_rate < self.lag_hedges
        self.hedges_seen = 0
        self.iv, self.u = iv, 0
        self.clock = (iv - 1) * TICKS
        self.root_move = None
        self._observe(market, boundary=True)
        self._events(market)
        self._exposures()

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
        self.tips[iv] = (
            p,
            np.array(sgn),
            np.array(c, dtype=int),
            self.Vef[p].copy() if len(p) else np.zeros(0),
            self.clock,
        )
        self._activate()

    def _activate(self):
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
        self.active = (
            (p[keep], sgn[keep], xx[keep], v0[keep], t0[keep]) if keep.any() else None
        )
        self._alpha_cache.clear()

    def _alpha(self, exclude_from=None):
        nr = len(self.ridx)
        m = np.zeros(nr)
        if self.active is None:
            return m
        ck = (self.iv, self.u, exclude_from)
        cached = self._alpha_cache.get(ck)
        if cached is not None:
            return cached
        p, sgn, x, v0, t0 = self.active
        if exclude_from is not None:
            k = t0 < exclude_from
            p, sgn, x, v0, t0 = p[k], sgn[k], x[k], v0[k], t0[k]
        now = self.clock + self.u
        tau = HORIZON - (now - t0)
        k = tau > 0
        if not k.any():
            return m
        p, sgn, x, v0, tau = p[k], sgn[k], x[k], v0[k], tau[k]
        h0 = float(max(TICKS - self.u, 1))
        h = np.array([h0, float(TICKS), float(TICKS), float(TICKS)])
        starts = np.array([0.0, h0, h0 + TICKS, h0 + 2 * TICKS])
        y0 = np.log(self.Vef[p] / v0)
        d = 2.0 * x - 1.0
        sd_num = sgn * d * 0.3989422804014327
        one_mx = 1.0 - x
        prec0 = (1.0 / h)[:, None] * self._inv_s2[None, :]
        prec = prec0.copy()
        eta = np.zeros((4, nr))
        E = self.E
        E2 = self.E2
        n_prod = self._n_prod
        m_len = len(p)
        tau_s = np.zeros(m_len)
        nu_s = np.zeros(m_len)
        S_tau = np.empty((4, n_prod))
        S_nu = np.empty((4, n_prod))
        bc = np.bincount
        c_erf = 0.3275911 * SQRT_HALF
        dtau = tau - h0
        blk = np.rint(dtau * (1.0 / TICKS)).astype(int)
        fast_blk = bool(
            np.all((blk >= 0) & (blk <= 3) & (np.abs(dtau - blk * TICKS) < 1e-9))
        )
        if fast_blk:
            contig = m_len <= 1 or bool(np.all(blk[:-1] <= blk[1:]))
            if contig:
                b0, b1, b2, b3 = np.searchsorted(blk, [0, 1, 2, 3])
                p0, p1, p2, p3 = p[b0:b1], p[b1:b2], p[b2:b3], p[b3:m_len]
            else:
                m0, m1, m2, m3 = (blk == 0), (blk == 1), (blk == 2), (blk == 3)
                p0, p1, p2, p3 = p[m0], p[m1], p[m2], p[m3]
            for it in range(5):
                v = 1.0 / prec
                v_post = np.maximum((E2 @ np.cumsum(v, axis=0).T)[p, blk], 1e-12)
                if it == 0:
                    prec_cav = 1.0 / v_post
                    v_cav = v_post
                    m_cav = 0.0
                else:
                    mu_proj = (E @ np.cumsum(eta * v, axis=0).T)[p, blk]
                    inv_vp = 1.0 / v_post
                    prec_cav = np.maximum(inv_vp - tau_s, 0.25 * inv_vp)
                    v_cav = 1.0 / prec_cav
                    m_cav = (mu_proj * inv_vp - nu_s) * v_cav
                sd = np.sqrt(v_cav)
                z = (y0 + m_cav) / sd
                ex = np.exp(-0.5 * z * z)
                t = 1.0 / (1.0 + c_erf * np.abs(z))
                erf = (
                    1.0
                    - (
                        (
                            (((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                            - 0.284496736
                        )
                        * t
                        + 0.254829592
                    )
                    * t
                    * ex
                )
                cdf = 0.5 * (1.0 + np.sign(sgn * z) * erf)
                alpha = sd_num * ex / np.maximum(one_mx + d * cdf, 1e-12)
                v_new = v_cav * np.clip(1.0 - alpha * (z + alpha), 0.1, 1.0)
                inv_vn = 1.0 / v_new
                tau_new = np.maximum(inv_vn - prec_cav, 0.0)
                nu_new = (m_cav + alpha * sd) * inv_vn - m_cav * prec_cav
                tau_s = 0.4 * tau_s + 0.6 * tau_new
                nu_s = 0.4 * nu_s + 0.6 * nu_new
                if contig:
                    st3 = (
                        bc(p3, weights=tau_s[b3:m_len], minlength=n_prod)
                        if b3 < m_len
                        else np.zeros(n_prod)
                    )
                    st2 = st3 + (
                        bc(p2, weights=tau_s[b2:b3], minlength=n_prod)
                        if b2 < b3
                        else 0.0
                    )
                    st1 = st2 + (
                        bc(p1, weights=tau_s[b1:b2], minlength=n_prod)
                        if b1 < b2
                        else 0.0
                    )
                    st0 = st1 + (
                        bc(p0, weights=tau_s[b0:b1], minlength=n_prod)
                        if b0 < b1
                        else 0.0
                    )
                    sn3 = (
                        bc(p3, weights=nu_s[b3:m_len], minlength=n_prod)
                        if b3 < m_len
                        else np.zeros(n_prod)
                    )
                    sn2 = sn3 + (
                        bc(p2, weights=nu_s[b2:b3], minlength=n_prod)
                        if b2 < b3
                        else 0.0
                    )
                    sn1 = sn2 + (
                        bc(p1, weights=nu_s[b1:b2], minlength=n_prod)
                        if b1 < b2
                        else 0.0
                    )
                    sn0 = sn1 + (
                        bc(p0, weights=nu_s[b0:b1], minlength=n_prod)
                        if b0 < b1
                        else 0.0
                    )
                else:
                    st3 = bc(p3, weights=tau_s[m3], minlength=n_prod)
                    st2 = st3 + bc(p2, weights=tau_s[m2], minlength=n_prod)
                    st1 = st2 + bc(p1, weights=tau_s[m1], minlength=n_prod)
                    st0 = st1 + bc(p0, weights=tau_s[m0], minlength=n_prod)
                    sn3 = bc(p3, weights=nu_s[m3], minlength=n_prod)
                    sn2 = sn3 + bc(p2, weights=nu_s[m2], minlength=n_prod)
                    sn1 = sn2 + bc(p1, weights=nu_s[m1], minlength=n_prod)
                    sn0 = sn1 + bc(p0, weights=nu_s[m0], minlength=n_prod)
                S_tau[0], S_tau[1], S_tau[2], S_tau[3] = st0, st1, st2, st3
                S_nu[0], S_nu[1], S_nu[2], S_nu[3] = sn0, sn1, sn2, sn3
                prec = prec0 + S_tau @ E2
                eta = S_nu @ E
        else:
            W = np.clip((tau[:, None] - starts[None, :]) / h[None, :], 0.0, 1.0)
            W2 = W * W
            W0_, W1_, W2_, W3_ = W[:, 0], W[:, 1], W[:, 2], W[:, 3]
            W20, W21, W22, W23 = W2[:, 0], W2[:, 1], W2[:, 2], W2[:, 3]
            for it in range(5):
                v = 1.0 / prec
                v_post = np.maximum(((E2 @ v.T)[p] * W2).sum(1), 1e-12)
                if it == 0:
                    prec_cav = 1.0 / v_post
                    v_cav = v_post
                    m_cav = 0.0
                else:
                    mu_proj = ((E @ (eta * v).T)[p] * W).sum(1)
                    inv_vp = 1.0 / v_post
                    prec_cav = np.maximum(inv_vp - tau_s, 0.25 * inv_vp)
                    v_cav = 1.0 / prec_cav
                    m_cav = (mu_proj * inv_vp - nu_s) * v_cav
                sd = np.sqrt(v_cav)
                z = (y0 + m_cav) / sd
                ex = np.exp(-0.5 * z * z)
                t = 1.0 / (1.0 + c_erf * np.abs(z))
                erf = (
                    1.0
                    - (
                        (
                            (((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                            - 0.284496736
                        )
                        * t
                        + 0.254829592
                    )
                    * t
                    * ex
                )
                cdf = 0.5 * (1.0 + np.sign(sgn * z) * erf)
                alpha = sd_num * ex / np.maximum(one_mx + d * cdf, 1e-12)
                v_new = v_cav * np.clip(1.0 - alpha * (z + alpha), 0.1, 1.0)
                inv_vn = 1.0 / v_new
                tau_new = np.maximum(inv_vn - prec_cav, 0.0)
                nu_new = (m_cav + alpha * sd) * inv_vn - m_cav * prec_cav
                tau_s = 0.4 * tau_s + 0.6 * tau_new
                nu_s = 0.4 * nu_s + 0.6 * nu_new
                S_tau[0] = bc(p, weights=W20 * tau_s, minlength=n_prod)
                S_tau[1] = bc(p, weights=W21 * tau_s, minlength=n_prod)
                S_tau[2] = bc(p, weights=W22 * tau_s, minlength=n_prod)
                S_tau[3] = bc(p, weights=W23 * tau_s, minlength=n_prod)
                S_nu[0] = bc(p, weights=W0_ * nu_s, minlength=n_prod)
                S_nu[1] = bc(p, weights=W1_ * nu_s, minlength=n_prod)
                S_nu[2] = bc(p, weights=W2_ * nu_s, minlength=n_prod)
                S_nu[3] = bc(p, weights=W3_ * nu_s, minlength=n_prod)
                prec = prec0 + S_tau @ E2
                eta = S_nu @ E
        mu = eta / prec
        settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - now
        sw = np.clip((settle - starts) / h, 0.0, 1.0)
        res = sw @ mu
        self._alpha_cache[ck] = res
        return res

    def _positions(self, portfolio):
        pos = portfolio.get("positions")
        q = np.zeros(self._n_prod)
        if pos:
            idx = self.idx
            for p, v in pos.items():
                if v:
                    i = idx.get(p)
                    if i is not None:
                        q[i] = float(v)
        return q

    def _caps(self, closing):
        if closing:
            w = 0.0
        else:
            left = self.n_intervals - self.iv
            w = 1.0 if left >= self.ramp else max(0.0, left / max(self.ramp, 1))
        lo = self.smax_l + w * (self.imax_l - self.smax_l)
        so = self.smax_s + w * (self.imax_s - self.smax_s)
        cap_l = np.minimum(lo, self.mrisk) - self.margin
        cap_s = np.minimum(so, self.mrisk) - self.margin
        gcap = (
            np.minimum(self.g_ses + w * (self.g_int - self.g_ses), self.g_risk)
            - self.margin
        )
        return cap_l, cap_s, gcap

    def _breaches(self, portfolio):
        return int(portfolio.get("breach_count", portfolio.get("breaches", 0)) or 0)

    def _bounds(self, q):
        if self.inflight is None:
            return q, q
        p = q + self.inflight[0]
        return np.maximum(q, p), np.minimum(q, p)

    def _track(self, portfolio, trades):
        n = int(np.count_nonzero(trades))
        if n:
            base = int(portfolio.get("exchange_trades") or 0)
            prev = self.inflight[0] if self.inflight is not None else 0.0
            self.inflight = (prev + trades, base + n)

    def _settle_inflight(self, portfolio):
        if (
            self.inflight is not None
            and int(portfolio.get("exchange_trades") or 0) >= self.inflight[1]
        ):
            self.inflight = None

    def _impact_arb(self):
        c = self._i_arb_cache
        if c is not None:
            return c
        f = self.is_formula
        v_pub = self.C @ self.pub[self.ridx]
        z_pub = np.zeros(self._n_prod)
        z_pub[f] = np.log(np.maximum(self.pub[f], 1e-9) / np.maximum(v_pub[f], 1e-9))
        res = np.where(
            f & (self.I * z_pub > 0.0),
            np.sign(self.I) * np.minimum(np.abs(self.I), np.abs(z_pub)),
            0.0,
        )
        self._i_arb_cache = res
        return res

    def _alpha_trades(self, q, m, cap_l, cap_s, gcap, guard, dm=None):
        n_prod = len(q)
        X = (q * self.V) @ self.E
        g = m - self.lam * X
        race = self.race_bp * 1e-4 if self.lagging else 0.0
        fee_base = self.fee + race
        fee_ent = (
            self.fee * (1.0 + (0.0 if self.closing_now else self.exit_frac)) + race
        )
        qv = self.quad * self.V
        slope = self._inv_k + qv
        i_arb = self._impact_arb()
        f_arb = 0.0 if self.lagging else max(self.fade, 0.60)
        cu = np.maximum(self.I, 0.0) + f_arb * np.minimum(i_arb, 0.0)
        cd_a = np.maximum(-self.I, 0.0) + f_arb * np.minimum(-i_arb, 0.0)
        pu = self.pend_up if self.pend_up is not None else 0.0
        pd = self.pend_dn if self.pend_dn is not None else 0.0
        hi, lo = self._bounds(q)
        ub = np.minimum(self.max_lots, np.maximum(np.floor(cap_l - hi - pu), 0.0))
        lb = -np.minimum(self.max_lots, np.maximum(np.floor(cap_s + lo - pd), 0.0))
        if not self.trade_formula:
            ub[self.is_formula] = 0.0
            lb[self.is_formula] = 0.0
        if guard:
            ub = np.where(q < 0, np.minimum(ub, np.floor(-q)), 0.0)
            lb = np.where(q > 0, np.maximum(lb, -np.floor(q)), 0.0)
        n = np.zeros(n_prod)
        mu0_all = self.E @ g
        mask = (
            np.abs(mu0_all) + np.abs(self.gap) + f_arb * np.abs(i_arb)
        ) > 0.5 * fee_base
        mask[self.ridx] = True
        cand = np.nonzero(mask & ((ub > 0) | (lb < 0)))[0]
        if len(cand):
            edge0 = np.maximum(
                mu0_all[cand] - fee_base[cand] - cu[cand] - self.gap[cand],
                -mu0_all[cand] - fee_base[cand] - cd_a[cand] + self.gap[cand],
            )
            cand = cand[np.argsort(-edge0)]
            th_b_base = fee_base + cu + self.gap
            th_s_base = fee_base + cd_a - self.gap
            th_b_ent = fee_ent + cu + self.gap
            th_s_ent = fee_ent + cd_a - self.gap
            th_b = np.where(q < 0, th_b_base, th_b_ent)
            th_s = np.where(q > 0, th_s_base, th_s_ent)
            tb1 = th_b + slope
            ts1 = -(th_s + slope)
            e_rows = self._e_rows
            g_l = g.tolist()
            V_l = self.V.tolist()
            qv_l = qv.tolist()
            sl_l = slope.tolist()
            q_l = q.tolist()
            tb_l = th_b.tolist()
            ts_l = th_s.tolist()
            tbe_l = th_b_ent.tolist()
            tse_l = th_s_ent.tolist()
            tb1_l = tb1.tolist()
            ts1_l = ts1.tolist()
            ub_l = ub.tolist()
            lb_l = lb.tolist()
            n_l = [0.0] * n_prod
            cand_l = cand.tolist()
            dirty_prev = (1 << len(g_l)) - 1
            _int = int
            for _ in range(5):
                dirty_now = 0
                dirty_any = dirty_prev
                for i in cand_l:
                    kind, rmask, data = e_rows[i]
                    if not (rmask & dirty_any):
                        continue
                    if kind == 1:
                        mu_i = g_l[data[0]]
                    elif kind == 0:
                        mu_i = 0.0
                        for j, e in data[0]:
                            mu_i += e * g_l[j]
                    elif kind == 4:
                        mu_i = (
                            data[1] * g_l[data[0]]
                            + data[4] * g_l[data[3]]
                            + data[7] * g_l[data[6]]
                            + data[10] * g_l[data[9]]
                        )
                    elif kind == 2:
                        mu_i = data[1] * g_l[data[0]] + data[4] * g_l[data[3]]
                    elif kind == 3:
                        mu_i = (
                            data[1] * g_l[data[0]]
                            + data[4] * g_l[data[3]]
                            + data[7] * g_l[data[6]]
                        )
                    else:
                        mu_i = (
                            data[1] * g_l[data[0]]
                            + data[4] * g_l[data[3]]
                            + data[7] * g_l[data[6]]
                            + data[10] * g_l[data[9]]
                            + data[13] * g_l[data[12]]
                        )
                    ni = n_l[i]
                    if ni:
                        mu_i += ni * qv_l[i]
                    if mu_i >= tb1_l[i]:
                        sl_i = sl_l[i]
                        nn = float(_int((mu_i - tb_l[i]) / sl_i))
                        qi = q_l[i]
                        if qi < 0.0 and nn > -qi:
                            db2 = mu_i - tbe_l[i]
                            b2 = _int(db2 / sl_i) if db2 > 0.0 else 0
                            qc = _int(-qi)
                            nn = float(b2 if b2 > qc else qc)
                        ubi = ub_l[i]
                        if nn > ubi:
                            nn = ubi
                    elif mu_i <= ts1_l[i]:
                        sl_i = sl_l[i]
                        s = _int((-mu_i - ts_l[i]) / sl_i)
                        nn = -float(s)
                        qi = q_l[i]
                        if qi > 0.0 and s > qi:
                            ds2 = -mu_i - tse_l[i]
                            s2 = _int(ds2 / sl_i) if ds2 > 0.0 else 0
                            qc = _int(qi)
                            nn = -float(s2 if s2 > qc else qc)
                        lbi = lb_l[i]
                        if nn < lbi:
                            nn = lbi
                    else:
                        if not ni:
                            continue
                        nn = 0.0
                    if nn != ni:
                        dn_v = (nn - ni) * V_l[i]
                        if kind == 1:
                            g_l[data[0]] -= dn_v * data[1]
                        elif kind == 0:
                            for j, le in data[1]:
                                g_l[j] -= dn_v * le
                        elif kind == 4:
                            g_l[data[0]] -= dn_v * data[2]
                            g_l[data[3]] -= dn_v * data[5]
                            g_l[data[6]] -= dn_v * data[8]
                            g_l[data[9]] -= dn_v * data[11]
                        elif kind == 2:
                            g_l[data[0]] -= dn_v * data[2]
                            g_l[data[3]] -= dn_v * data[5]
                        elif kind == 3:
                            g_l[data[0]] -= dn_v * data[2]
                            g_l[data[3]] -= dn_v * data[5]
                            g_l[data[6]] -= dn_v * data[8]
                        else:
                            g_l[data[0]] -= dn_v * data[2]
                            g_l[data[3]] -= dn_v * data[5]
                            g_l[data[6]] -= dn_v * data[8]
                            g_l[data[9]] -= dn_v * data[11]
                            g_l[data[12]] -= dn_v * data[14]
                        n_l[i] = nn
                        dirty_now |= rmask
                        dirty_any |= rmask
                if not dirty_now:
                    break
                dirty_prev = dirty_now
            n = np.array(n_l)
            g = np.array(g_l)
        if dm is not None:
            edm = self.E @ dm
            lim = np.floor(np.abs(edm) / slope)
            n = np.where(
                np.sign(n) == np.sign(edm), np.sign(n) * np.minimum(np.abs(n), lim), 0.0
            )
        tot = np.abs(n).sum()
        if self.lagging and tot > self.call_lots:
            mu = self.E @ g
            score = np.where(
                n > 0, mu - np.maximum(self.I, 0.0), -mu - np.maximum(-self.I, 0.0)
            )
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
        if len(self.g_int) and n[self.in_group].any():
            gu = (
                self.G @ hi + (self.G @ pu if self.pend_up is not None else 0.0)
            ).tolist()
            gd = (
                self.G @ lo - (self.G @ pd if self.pend_dn is not None else 0.0)
            ).tolist()
            gcap_l = gcap.tolist()
            g_pairs = self._g_pairs
            nz_g = np.nonzero(n * self.in_group)[0]
            for i in nz_g[np.argsort(-np.abs(n[nz_g]))].tolist():
                ni = float(n[i])
                s = 1.0 if ni > 0.0 else -1.0
                x = abs(ni)
                for gi, w in g_pairs[i]:
                    room = gcap_l[gi] - gu[gi] if s > 0.0 else gcap_l[gi] + gd[gi]
                    cap_x = float(math.floor(room / w))
                    if cap_x < 0.0:
                        cap_x = 0.0
                    if cap_x < x:
                        x = cap_x
                x = s * x
                n[i] = x
                if x > 0.0:
                    for gi, w in g_pairs[i]:
                        gu[gi] += w * x
                elif x < 0.0:
                    for gi, w in g_pairs[i]:
                        gd[gi] += w * x
        return n

    def _limit_trades(self, q, cap_l, cap_s, gcap, closing):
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
        ids = self.ids
        res = []
        for i in np.nonzero(trades)[0].tolist():
            ti = float(trades[i])
            qty = abs(ti)
            if qty >= 1.0:
                res.append((ids[i], "BUY" if ti > 0.0 else "SELL", qty))
        return res

    def _win_curves(self):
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
            trades = self._alpha_trades(
                q, m_new, cap_l, cap_s, gcap, guard, dm=m_new - m_old
            )
            sent += trades
            orders = self._orders(trades)
            if not orders:
                return None
            self._track(portfolio, trades)
            return [
                {
                    "type": "trades",
                    "trades": [
                        {"product_id": p, "side": s, "quantity": x}
                        for p, s, x in orders
                    ],
                }
            ]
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
            hi, lo = self._bounds(q)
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
            a = -np.sign(dq)
            val = self.V[ii]
            fair = self.fair[ii]
            res = val * (1.0 + gp[ii]) - 0.5 * dq * val * val * self.quad[ii]
            price = fair[:, None] * (1.0 + a[:, None] * EGRID[None, :] * 1e-4)
            value = (
                a[:, None] * (price - res[:, None]) * qty[:, None]
                + self.order_value
                + self.notional_bps * 1e-4 * (fair * qty)[:, None]
            )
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
                            d < 0 and glo[gi] - gdn[gi] + w * d < -gcap[gi]
                        ):
                            ok = False
                            break
                if ok and guard:
                    gq = self.G @ q
                    ok = abs(q[i] + d) < abs(q[i]) and all(
                        abs(gq[gi] + self.G[gi, i] * d) < abs(gq[gi])
                        for gi in self.g_of[i]
                    )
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
                p = (
                    math.floor(px[k] / t + 1e-9) * t
                    if d > 0
                    else math.ceil(px[k] / t - 1e-9) * t
                )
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


class _R7FixDealer(_R7BaseDealer):
    def __init__(
        self,
        target=False,
        delay=False,
        nochase=False,
        exec_impact=False,
        favclock=False,
        **kw,
    ):
        self.f_target, self.f_delay, self.f_nochase, self.f_exec_impact = (
            target,
            delay,
            nochase,
            exec_impact,
        )
        self.f_favclock = favclock
        self._stats_path = None
        super().__init__(**kw)

    def _reset(self):
        super()._reset()
        self.T = None
        self.need_T = True
        self.pub_clk = None
        self.own_clk = None
        self.clk_move = None
        self.cd_num = 0.0
        self.cd_den = 0.0
        self.cd_n = 0
        self.dec = None
        self.st = dict(
            targets=0,
            slices=0,
            skip_chase=0,
            skip_impact=0,
            skip_fav=0,
            dec_samples=0,
            dec_skipped=0,
        )

    def _observe(self, market, boundary):
        rm = getattr(self, "root_move", None)
        first = self.pub is None
        super()._observe(market, boundary)
        rm2 = getattr(self, "root_move", None)
        if first or boundary or (rm2 is not None and rm2 is not rm):
            self.need_T = True
            if self.pub_clk is not None and not first:
                self.clk_move = np.log(self.pub / self.pub_clk)
            self.pub_clk = self.pub.copy()
            self.own_clk = np.zeros(len(self.pub))

    def _cdelay(self):
        if not self.f_delay or self.cd_den <= 0:
            return 0.0
        return max(self.cd_num / self.cd_den, 0.0)

    def _record(self, portfolio, trades):
        if not (self.f_delay and np.count_nonzero(trades)):
            return
        self.dec = dict(
            n=trades.copy(),
            pub=self.pub.copy(),
            cash=float(portfolio.get("cash") or 0.0),
            fees=float(portfolio.get("fees_paid") or 0.0),
            pens=float(portfolio.get("penalties_paid") or 0.0),
            ct=int(portfolio.get("customer_trades") or 0),
            et=int(portfolio.get("exchange_trades") or 0),
            nf=int(np.count_nonzero(trades)),
        )

    def _learn_delay(self, portfolio):
        d, self.dec = self.dec, None
        if d is None:
            return
        et = int(portfolio.get("exchange_trades") or 0)
        ct = int(portfolio.get("customer_trades") or 0)
        pens = float(portfolio.get("penalties_paid") or 0.0)
        if et - d["et"] != d["nf"] or ct != d["ct"] or pens != d["pens"]:
            self.st["dec_skipped"] += 1
            return
        paid = (d["cash"] - float(portfolio.get("cash") or 0.0)) - (
            float(portfolio.get("fees_paid") or 0.0) - d["fees"]
        )
        n, p = d["n"], d["pub"]
        a = np.abs(n)
        walk = float(np.sum(a * p * (a + 1.0) / (2.0 * self.k)))
        drift = paid - float(np.sum(n * p)) - walk
        self.cd_num += drift
        self.cd_den += float(np.sum(a * p))
        self.st["dec_samples"] += 1

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        fee0 = self.fee
        try:
            c = self._cdelay()
            if c > 0:
                self.fee = fee0 + c
            n = super()._alpha_trades(q, m, cap_l, cap_s, gcap, guard)
        finally:
            self.fee = fee0
        self.st["targets"] += 1
        return q + n

    def _slices(self, q, cap_l, cap_s, guard):
        want = self.T - q
        sl = np.sign(want) * np.ceil(np.abs(want) / 2.0)
        pu = self.pend_up if self.pend_up is not None else 0.0
        pd = self.pend_dn if self.pend_dn is not None else 0.0
        hi, lo = self._bounds(q)
        sl = np.minimum(sl, np.maximum(np.floor(cap_l - hi - pu), 0.0))
        sl = np.maximum(sl, -np.maximum(np.floor(cap_s + lo - pd), 0.0))
        if guard:
            sl = np.where(np.abs(q + sl) < np.abs(q), sl, 0.0)
        s = np.sign(sl)
        if self.f_nochase and self.pub_clk is not None:
            push = s * (np.log(self.pub / self.pub_clk) - self.own_clk / self.k)
            chase = (s != 0) & (push > self.tick / self.pub)
            self.st["skip_chase"] += int(chase.sum())
            sl = np.where(chase, 0.0, sl)
            s = np.sign(sl)
        if self.f_favclock and self.clk_move is not None:
            unfav = (s != 0) & (s * self.clk_move > 0)
            self.st["skip_fav"] += int(unfav.sum())
            sl = np.where(unfav, 0.0, sl)
            s = np.sign(sl)
        if self.f_exec_impact:
            hurdle = (
                self.fee * (1 + (0.0 if self.closing_now else self.exit_frac))
                + self._cdelay()
            )
            bad = (s != 0) & (s * self.I > hurdle)
            self.st["skip_impact"] += int(bad.sum())
            sl = np.where(bad, 0.0, sl)
        self.st["slices"] += int(np.count_nonzero(sl))
        return sl

    def _sent(self, portfolio, trades):
        if self.own_clk is not None:
            self.own_clk = self.own_clk + trades
        self._record(portfolio, trades)

    def _dump(self):
        return None

    def on_market(self, market, portfolio, exchange=None):
        if not self.f_target:
            return super().on_market(market, portfolio, exchange)
        try:
            if not self.ready:
                self._setup(market)
            self._new_interval(market)
            q = self._positions(portfolio)
            self._settle_inflight(portfolio)
            self.wcnt *= self.win_keep
            self.wwin *= self.win_keep
            if not getattr(self, "s7", False):
                self._win_curves()
            sent = np.zeros(len(q))
            self.att = (q.copy(), self.lq, sent)
            self.lq = []
            self._dump()
            if not self.fast or market.get("closing") or self.lagging:
                return None
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(False)
            if self.inflight is not None:
                return None
            self._learn_delay(portfolio)
            m = self._alpha()
            self.T = self._target(q, m, cap_l, cap_s, gcap, guard)
            self.need_T = False
            trades = self._slices(q, cap_l, cap_s, guard)
            sent += trades
            orders = self._orders(trades)
            if not orders:
                return None
            self._track(portfolio, trades)
            self._sent(portfolio, trades)
            return [
                {
                    "type": "trades",
                    "trades": [
                        {"product_id": p, "side": s, "quantity": x}
                        for p, s, x in orders
                    ],
                }
            ]
        except Exception:
            return None

    def hedge(self, market, portfolio):
        if not self.f_target:
            return super().hedge(market, portfolio)
        try:
            if not self.ready:
                self._setup(market)
                self._new_interval(market)
            self._observe(market, boundary=False)
            closing = bool(market.get("closing"))
            self.closing_now = closing
            self.hedges_seen += 1
            q = self._positions(portfolio)
            self.inflight = None
            if self.att is not None:
                self._learn_fills(q)
            self._learn_delay(portfolio)
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(closing)
            fix = self._limit_trades(q, cap_l, cap_s, gcap, closing)
            self._last_fix = fix
            if closing:
                self.pend_up = self.pend_dn = None
            qf = q + fix
            if self.need_T or self.T is None:
                m = self._alpha()
                self.T = self._target(qf, m, cap_l, cap_s, gcap, guard)
                self.need_T = False
            trades = fix + self._slices(qf, cap_l, cap_s, guard)
            orders = self._orders(trades)
            if orders:
                self._track(portfolio, trades)
                self._sent(portfolio, trades)
            return orders
        except Exception:
            return []


V4 = dict(fade=0.0, target=True, delay=True, nochase=True)
EQUIV_OFF = dict(
    size_scale=1.0,
    limit_px=False,
    pricing="fixed",
    guard=False,
    gn_backstop=False,
    cadence="every",
    live_order=False,
    action_cap=None,
    group_room=False,
    one_per_version=False,
    act_cap_iv=None,
)
INFLIGHT_CLOCKS = 2


def _set_egrid(lo):
    global EGRID
    EGRID = np.arange(float(lo), 26.0)


MAX_ACTIONS_IV = 60


class _R7CoreDealer(_R7FixDealer):
    def __init__(
        self,
        size_scale=1.0,
        limit_px=True,
        pricing="budget",
        guard=True,
        gn_backstop=True,
        cadence="clock",
        live_order=True,
        guard_iv=40,
        gn_thresh=2.5,
        gn_start=3,
        gn_window=20,
        bud_m0=0.0,
        bud_c=2.0,
        limit_tol=1.0,
        limit_slack=None,
        action_cap=240,
        group_room=True,
        conc_cap_bp=None,
        fix_nolimit=True,
        reject_hold=True,
        one_per_version=True,
        act_cap_iv=MAX_ACTIONS_IV,
        guard_mode="sticky",
        guard_m=0.0,
        guard_n=20,
        egrid_lo=-40.0,
        **kw,
    ):
        for k, v in V4.items():
            kw.setdefault(k, v)
        self.c_size, self.c_limit, self.c_pricing, self.c_guard = (
            size_scale,
            limit_px,
            pricing,
            guard,
        )
        self.c_gn, self.c_cadence, self.c_live = gn_backstop, cadence, live_order
        self.guard_iv, self.gn_thresh, self.gn_start, self.bud_m0, self.bud_c = (
            guard_iv,
            gn_thresh,
            gn_start,
            bud_m0,
            bud_c,
        )
        self.gn_window = gn_window
        self.limit_tol = limit_tol
        self.limit_slack = limit_slack
        self.action_cap = action_cap
        self.group_room = group_room
        self.conc_cap_bp = conc_cap_bp
        self.c_fixA, self.c_fixB = fix_nolimit, reject_hold
        self.c_fixC, self.act_cap_iv = one_per_version, act_cap_iv
        self.guard_mode, self.guard_m, self.guard_n = guard_mode, guard_m, guard_n
        self.egrid_lo = egrid_lo
        _set_egrid(egrid_lo)
        super().__init__(**kw)
        if pricing == "budget":
            self.order_value = 0.0

    def _reset(self):
        super()._reset()
        self.clk_seq = 0
        self.sent_seq = -1
        self.guard_on = False
        self.guard_last_trig = None
        self._guard_iv_seen = None
        self.gn_by_iv = {}
        self.gn_ratio = 0.0
        self._last_edges = None
        self._last_fix = None
        self.qmap = {}
        self.awaiting = None
        self.ack_stats = dict(acks=0, rejected=0, item_errors=0, timeouts=0, codes={})
        self.bud = dict(start=None, last=None, sig=None, wins=None, last_ct=None)
        self.ack_fills = []
        self.reject_clk = None
        self.last_send_pv = None
        self.acts_iv = 0
        self.acts_iv_iv = None
        self._last_ct = 0
        self.capst = dict(
            gn_cells_cut=0,
            gn_first_iv=None,
            guard_iv=None,
            lots_pre_scale=0.0,
            lots_post_scale=0.0,
            lots_sent=0.0,
            lots_limit_rejected=0.0,
            last_sent=[],
        )

    def _observe(self, market, boundary):
        rm = getattr(self, "root_move", None)
        first = self.pub is None
        super()._observe(market, boundary)
        rm2 = getattr(self, "root_move", None)
        if first or boundary or (rm2 is not None and rm2 is not rm):
            self.clk_seq += 1
            if (
                self.awaiting is not None
                and self.clk_seq - self.awaiting[0] > INFLIGHT_CLOCKS
            ):
                self.awaiting = None
                self.inflight = None
                self.ack_stats["timeouts"] += 1

    def _new_interval(self, market):
        iv = int(market.get("interval_id") or 0)
        if (
            self.c_live
            and self.ready
            and iv == self.iv
            and iv > 0
            and not market.get("closing")
        ):
            self._observe(market, boundary=False)
            return
        return super()._new_interval(market)

    def quote(self, orders, market, portfolio):
        out = super().quote(orders, market, portfolio)
        if self.conc_cap_bp and out:
            try:
                cap = self.conc_cap_bp * 1e-4
                side = {o.get("order_id"): o.get("side") for o in orders}
                for o, px in list(out.items()):
                    if px is None:
                        continue
                    i = self.idx.get(
                        next(
                            (
                                x.get("product_id")
                                for x in orders
                                if x.get("order_id") == o
                            ),
                            None,
                        )
                    )
                    if i is None:
                        continue
                    t = self.tick[i]
                    pub = self.pub[i]
                    if side.get(o) == "BUY":
                        floor = math.ceil(pub * (1 - cap) / t - 1e-9) * t
                        if px < floor:
                            out[o] = round(floor, 10)
                    else:
                        ceil_ = math.floor(pub * (1 + cap) / t + 1e-9) * t
                        if px > ceil_:
                            out[o] = round(ceil_, 10)
            except Exception:
                pass
        if self.c_live and out:
            quoted = [o for o, p in out.items() if p is not None]
            for o, (i, d, j, c) in zip(quoted, self.lq):
                self.qmap[o] = (j, c)
        return out

    def _learn_fills(self, q):
        if self.c_live:
            self.att = None
            return
        return super()._learn_fills(q)

    def on_customer_result(self, result):
        try:
            if not self.c_live:
                return None
            o = result.get("order_id")
            m = self.qmap.pop(o, None)
            if m is not None:
                j, c = m
                self.wcnt[c, j] += 1.0
                self.wwin[c, j] += 1.0 if result.get("traded") else 0.0
        except Exception:
            pass
        return None

    def on_ack(self, ack):
        try:
            if not isinstance(ack, dict):
                return None
            self.ack_stats["acks"] += 1
            if ack.get("status") == "rejected":
                self.ack_stats["rejected"] += 1
                c = ack.get("code") or "?"
                self.ack_stats["codes"][c] = self.ack_stats["codes"].get(c, 0) + 1
            errs = ack.get("errors") or {}
            if errs:
                self.ack_stats["item_errors"] += len(errs)
                ls = self.capst.get("last_sent") or []
                self.capst["lots_limit_rejected"] += float(
                    sum(
                        ls[int(i)]
                        for i, c in errs.items()
                        if c == "LIMIT" and int(i) < len(ls)
                    )
                )
                for c in errs.values():
                    self.ack_stats["codes"][c] = self.ack_stats["codes"].get(c, 0) + 1
            exs = ack.get("executions") or (
                [ack["execution"]] if ack.get("execution") else []
            )
            for ex in exs:
                self.ack_fills.append(ex)
                if len(self.ack_fills) > 4000:
                    del self.ack_fills[:2000]

            det = self.capst.get("last_det") or []
            if (
                (self.limit_tol != 1.0 or self.limit_slack)
                and det
                and ack.get("status") != "rejected"
            ):
                ok_idx = [i for i in range(len(det)) if str(i) not in errs]
                for i, ex in zip(ok_idx, exs):
                    pid, sd, qty, lp1 = det[i]
                    px = float(ex.get("price", 0.0))
                    if lp1 is not None and ((px > lp1) if sd == "BUY" else (px < lp1)):
                        self.capst.setdefault("beyond1", []).append(
                            (
                                int(self.iv),
                                pid,
                                sd,
                                float(qty),
                                px,
                                float(ex.get("fee", 0.0)),
                            )
                        )

            is_trade = (
                "executions" in ack
                or "execution" in ack
                or (
                    ack.get("status") == "rejected"
                    and ack.get("code") in ("STALE_PRICE", "TRADING_HALTED", "ENDED")
                )
            )
            if is_trade:
                self.awaiting = None
                self.inflight = None
                if errs or ack.get("status") == "rejected":
                    self.reject_clk = self.clk_seq
                self.dec = (
                    None if (errs or ack.get("status") == "rejected") else self.dec
                )
        except Exception:
            pass
        return None

    def _slices(self, q, cap_l, cap_s, guard):
        if self.c_cadence == "clock" and self.sent_seq == self.clk_seq:
            return np.zeros(len(q))
        want = self.T - q
        if not want.any():
            return np.zeros(len(q))
        scale = self.c_size * (0.5 if self.guard_on else 1.0)
        aw = np.abs(want)
        frac = np.where((q * want) < 0, 0.90, 0.70) * scale
        self.capst["lots_pre_scale"] += float(np.ceil(aw * 0.5).sum())
        sl = np.sign(want) * np.minimum(aw, np.ceil(aw * frac))
        pu = self.pend_up if self.pend_up is not None else 0.0
        pd = self.pend_dn if self.pend_dn is not None else 0.0
        hi, lo = self._bounds(q)
        sl = np.minimum(sl, np.maximum(np.floor(cap_l - hi - pu), 0.0))
        sl = np.maximum(sl, -np.maximum(np.floor(cap_s + lo - pd), 0.0))
        if guard:
            sl = np.where(np.abs(q + sl) < np.abs(q), sl, 0.0)
        if not sl.any():
            return sl
        up, dn, slope = self._edges_now(self._alpha())
        self._last_edges = (up, dn, slope)
        edge = np.where(sl > 0, up, dn)
        s = np.sign(sl)
        if self.f_nochase and self.pub_clk is not None:
            push = s * (np.log(self.pub / self.pub_clk) - self.own_clk * self._inv_k)
            is_red = (q * sl) < 0
            tp = self.tick / self.pub
            chase_lim = np.where(
                is_red,
                np.maximum(edge, tp),
                np.maximum(tp, 0.35 * np.maximum(edge, 0.0)),
            )
            chase = (s != 0) & (push > chase_lim)
            if chase.any():
                self.st["skip_chase"] += int(chase.sum())
                sl = np.where(chase, 0.0, sl)
                s = np.sign(sl)
        if self.f_favclock and self.clk_move is not None:
            unfav = (s != 0) & (s * self.clk_move > 0)
            if unfav.any():
                self.st["skip_fav"] += int(unfav.sum())
                sl = np.where(unfav, 0.0, sl)
                s = np.sign(sl)
        if self.f_exec_impact:
            hurdle = (
                self.fee * (1 + (0.0 if self.closing_now else self.exit_frac))
                + self._cdelay()
            )
            bad = (s != 0) & (s * self.I > hurdle)
            if bad.any():
                self.st["skip_impact"] += int(bad.sum())
                sl = np.where(bad, 0.0, sl)
        asl = np.abs(sl)
        self.capst["lots_post_scale"] += float(asl.sum())
        if self.c_gn and self.iv >= self.gn_start and self.gn_ratio >= self.gn_thresh:
            grow = (sl != 0) & (np.abs(q + sl) > np.abs(q))
            if grow.any():
                self.ack_stats["gn_binds"] = self.ack_stats.get("gn_binds", 0) + 1
                self.capst["gn_cells_cut"] += int(grow.sum())
                if self.capst["gn_first_iv"] is None:
                    self.capst["gn_first_iv"] = int(self.iv)
                sl = np.where(grow, 0.0, sl)
                asl = np.abs(sl)
        tot = float(asl.sum())
        if self.action_cap and tot > self.action_cap:
            try:
                edge = np.where(sl > 0, up, dn)
                vpl = self.V * (edge - 0.5 * asl * slope)
                is_red = (q * sl) < 0
                vpl = np.where(is_red, vpl + 0.5 * self.V * self.fee, vpl)
                keep = np.zeros(len(sl))
                room = float(self.action_cap)
                for i in sorted(np.nonzero(sl)[0], key=lambda i: -vpl[i]):
                    if room <= 0:
                        break
                    if vpl[i] <= 0 and not is_red[i]:
                        continue
                    take = min(abs(sl[i]), room)
                    keep[i] = np.sign(sl[i]) * take
                    room -= take
                sl = keep
                self.capst["action_cap_cuts"] = self.capst.get("action_cap_cuts", 0) + 1
            except Exception:
                pass
        nz_cnt = int(np.count_nonzero(sl))
        if self.group_room and len(self.g_int) and nz_cnt:
            try:
                gcap = self._caps(bool(self.closing_now))[2]
                gpu = self.G @ self.pend_up if self.pend_up is not None else 0.0
                gpd = self.G @ self.pend_dn if self.pend_dn is not None else 0.0
                for _ in range(2):
                    g = self.G @ (q + sl)
                    over_up = g + gpu - gcap
                    over_dn = -gcap - (g - gpd)
                    bad_g = np.nonzero((over_up > 1e-9) | (over_dn > 1e-9))[0]
                    if not len(bad_g):
                        break
                    for gi in bad_g:
                        sgn = 1.0 if over_up[gi] > 1e-9 else -1.0
                        excess = over_up[gi] if sgn > 0 else over_dn[gi]
                        for i in sorted(
                            np.nonzero((np.sign(sl) == sgn) & (self.G[gi] > 0))[0],
                            key=lambda i: -abs(self.G[gi, i] * sl[i]),
                        ):
                            if excess <= 1e-9:
                                break
                            w = self.G[gi, i]
                            cut = min(abs(sl[i]), math.ceil(excess / w))
                            sl[i] -= sgn * cut
                            excess -= cut * w
                            self.capst["group_room_cuts"] = (
                                self.capst.get("group_room_cuts", 0) + 1
                            )
                nz_cnt = int(np.count_nonzero(sl))
            except Exception:
                pass
        if nz_cnt:
            self.sent_seq = self.clk_seq
        self.st["slices"] += nz_cnt
        return sl

    def _sent(self, portfolio, trades):
        super()._sent(portfolio, trades)
        nz = np.nonzero(trades)[0]
        if len(nz):
            self.awaiting = (self.clk_seq, int(len(nz)))
            if self.c_gn:
                iv = self.iv
                by_iv = self.gn_by_iv
                bkt = by_iv.get(iv)
                if bkt is None:
                    bkt = [{}, 0.0, 0.0]
                    by_iv[iv] = bkt
                cells = bkt[0]
                dg = 0.0
                dn = 0.0
                for i in nz.tolist():
                    t = float(trades[i])
                    at = abs(t)
                    c = cells.get(i)
                    if c is None:
                        cells[i] = [at, t]
                        dg += at
                        dn += at
                    else:
                        old_an = abs(c[1])
                        c[0] += at
                        c[1] += t
                        dg += at
                        dn += abs(c[1]) - old_an
                bkt[1] += dg
                bkt[2] += dn
                lo_iv = iv - self.gn_window
                for k in [k for k in by_iv if k <= lo_iv]:
                    del by_iv[k]
                g = 0.0
                n = 0.0
                for b in by_iv.values():
                    g += b[1]
                    n += b[2]
                self.gn_ratio = g / n if n > 0.0 else 0.0

    def _limit_for(self, pid, side, qty, up, dn):
        i = self.idx[pid]
        sg = 1.0 if side == "BUY" else -1.0
        walk = (float(qty) + 1.0) / (2.0 * self.k[i])
        edge = max(0.0, float(up[i] if sg > 0 else dn[i]))
        extra = self._cdelay() if self.limit_slack == "delay" else 0.0
        lp = self.pub[i] * math.exp(sg * self.limit_tol * (walk + edge + extra))
        self._lp1 = self.pub[i] * math.exp(sg * (walk + edge))
        t = self.tick[i]
        lp = math.floor(lp / t + 1e-9) * t if sg > 0 else math.ceil(lp / t - 1e-9) * t
        return round(lp, 10)

    def _send_blocked(self, market):
        iv = int(market.get("interval_id") or 0)
        if self.acts_iv_iv != iv:
            self.acts_iv_iv, self.acts_iv = iv, 0
        pv = market.get("price_version")
        if self.c_fixC and pv is not None and pv == self.last_send_pv:
            self.capst["version_holds"] = self.capst.get("version_holds", 0) + 1
            return True
        if self.act_cap_iv and self.acts_iv >= self.act_cap_iv:
            self.capst["iv_cap_holds"] = self.capst.get("iv_cap_holds", 0) + 1
            return True
        return False

    def _mark_send(self, market):
        self.last_send_pv = market.get("price_version")
        self.acts_iv += 1

    def hedge(self, market, portfolio):
        ct = int(portfolio.get("customer_trades") or 0)
        new_cf = ct > self._last_ct
        if new_cf:
            self._last_ct = ct
            self.need_T = True
            self.sent_seq = -1
            self.reject_clk = None
        if not new_cf and self._send_blocked(market):
            try:
                self._observe(market, boundary=False)
            except Exception:
                pass
            return []
        out = self._hedge_core(market, portfolio)
        if out:
            self._mark_send(market)
        return out

    def _hedge_core(self, market, portfolio):
        if (
            self.c_fixB
            and self.reject_clk is not None
            and self.reject_clk == self.clk_seq
        ):
            try:
                self._observe(market, boundary=False)
            except Exception:
                pass
            if self.reject_clk == self.clk_seq:
                self.capst["reject_holds"] = self.capst.get("reject_holds", 0) + 1
                return []
        self.reject_clk = None
        self._last_edges = None
        self._last_fix = None
        res = super().hedge(market, portfolio)
        if not self.c_limit or not res:
            return res
        try:
            ed = self._last_edges
            up, dn = (
                (ed[0], ed[1]) if ed is not None else self._edges_now(self._alpha())[:2]
            )
            fixv = self._last_fix
            if fixv is None:
                q = getattr(self, "_q_last", None)
                cap_l, cap_s, gcap = self._caps(bool(self.closing_now))
                fixv = (
                    self._limit_trades(q, cap_l, cap_s, gcap, bool(self.closing_now))
                    if q is not None
                    else None
                )
            out, det = [], []
            for p, sd, x in res:
                i = self.idx[p]
                if (
                    self.c_fixA
                    and fixv is not None
                    and fixv[i] != 0
                    and (fixv[i] > 0) == (sd == "BUY")
                ):
                    out.append((p, sd, x))
                    det.append((p, sd, x, None))
                    continue
                lpx = self._limit_for(p, sd, x, up, dn)
                out.append((p, sd, x, lpx))
                det.append((p, sd, x, self._lp1))
            self.capst["last_sent"] = [t[2] for t in out]
            self.capst["lots_sent"] += float(sum(self.capst["last_sent"]))
            self.capst["last_det"] = det
            return out
        except Exception:
            return res

    def _edges_now(self, m):
        q = getattr(self, "_q_last", np.zeros(len(self.pub)))
        X = (q * self.V) @ self.E
        mu = self.E @ (m - self.lam * X)
        cd = self._cdelay()
        fee_b = self.fee + cd
        fee_e = self.fee * (1.0 + (0.0 if self.closing_now else self.exit_frac)) + cd
        fee_up = np.where(q < 0, fee_b, fee_e)
        fee_dn = np.where(q > 0, fee_b, fee_e)
        slope = self._inv_k + self.quad * self.V
        i_arb = self._impact_arb()
        f_arb = 0.0 if self.lagging else max(self.fade, 0.60)
        cu = np.maximum(self.I, 0.0) + f_arb * np.minimum(i_arb, 0.0)
        cd_i = np.maximum(-self.I, 0.0) + f_arb * np.minimum(-i_arb, 0.0)
        up = mu - fee_up - cu - self.gap
        dn = -mu - fee_dn - cd_i + self.gap
        return up, dn, slope

    def _positions(self, portfolio):
        q = super()._positions(portfolio)
        self._q_last = q
        return q

    def on_market(self, market, portfolio, exchange=None):
        self._last_edges = None
        out = super().on_market(market, portfolio, exchange)
        if out and self._send_blocked(market):
            self.inflight = self.awaiting = self.dec = None
            out = None
        elif out:
            self._mark_send(market)
        if self.c_limit and out:
            try:
                ed = self._last_edges
                up, dn = (
                    (ed[0], ed[1])
                    if ed is not None
                    else self._edges_now(self._alpha())[:2]
                )
                det = []
                for a in out:
                    for it in a.get("trades", []):
                        it["limit_price"] = self._limit_for(
                            it["product_id"], it["side"], it["quantity"], up, dn
                        )
                        det.append(
                            (it["product_id"], it["side"], it["quantity"], self._lp1)
                        )
                self.capst["last_det"] = det
                self.capst["last_sent"] = [d[2] for d in det]
            except Exception:
                pass
        if self.ready and (self.c_pricing == "budget" or self.c_guard):
            try:
                q = (
                    self._q_last
                    if self._q_last is not None
                    else self._positions(portfolio)
                )
                eq = float(portfolio.get("cash") or 0.0) + float(q @ self.fair)
                b = self.bud
                if b["start"] is None:
                    b["start"] = eq
                    b["last"] = eq
                    b["last_ct"] = int(portfolio.get("customer_trades") or 0)
                pnl = eq - b["start"]
                if self.c_guard and self.guard_mode == "mid":
                    if self.guard_on and pnl >= 0:
                        self.guard_on = False
                        self.capst["guard_releases"] = (
                            self.capst.get("guard_releases", 0) + 1
                        )
                    elif (
                        not self.guard_on
                        and self.iv >= self.guard_iv
                        and pnl < -self.guard_m
                        and (
                            self.guard_last_trig is None
                            or self.iv - self.guard_last_trig >= self.guard_n
                        )
                    ):
                        if self.capst["guard_iv"] is None:
                            self.capst["guard_iv"] = int(self.iv)
                        self.guard_on = True
                        self.guard_last_trig = int(self.iv)
                        self.capst["guard_fires"] = self.capst.get("guard_fires", 0) + 1
                    if self.guard_on and self._guard_iv_seen != self.iv:
                        self._guard_iv_seen = self.iv
                        self.capst["guard_on_ivs"] = (
                            self.capst.get("guard_on_ivs", 0) + 1
                        )
                elif self.c_guard and self.iv >= self.guard_iv and pnl < 0:
                    if not self.guard_on:
                        self.capst["guard_iv"] = int(self.iv)
                    self.guard_on = True
                if self.c_pricing == "budget":
                    dp = abs(eq - b["last"])
                    b["last"] = eq
                    b["sig"] = dp if b["sig"] is None else 0.9 * b["sig"] + 0.1 * dp
                    ct = int(portfolio.get("customer_trades") or 0)
                    w = ct - b["last_ct"]
                    b["last_ct"] = ct
                    b["wins"] = (
                        max(w, 1)
                        if b["wins"] is None
                        else 0.9 * b["wins"] + 0.1 * max(w, 1)
                    )
                    left = max(self.n_intervals - self.iv, 1)
                    M = self.bud_m0 + self.bud_c * b["sig"] * math.sqrt(left)
                    allow = max(0.0, pnl - M) / left
                    self.order_value = (
                        0.0 if self.guard_on else allow / max(b["wins"], 1.0)
                    )
            except Exception:
                pass
        return out

    def _dump(self):
        return None


T_GUARD = 0.235


class GuardMixin:
    def _g_init(self, t_guard):
        self.t_guard = float(t_guard)
        self.g_st = dict(calls=0, guarded=0, dropped=0, kept=0)

    def _g_filter(self, res, portfolio, elapsed):
        self.g_st["calls"] += 1
        if (
            not res
            or elapsed <= self.t_guard
            or bool(getattr(self, "closing_now", False))
        ):
            return res
        pos = (portfolio or {}).get("positions") or {}

        def reduce_ok(pid, side, qty):
            q0 = float(pos.get(pid, 0.0) or 0.0)
            d = qty if side == "BUY" else -qty
            return abs(q0 + d) <= abs(q0) + 1e-9

        out, dropped, kept = [], 0, 0
        for x in res:
            if isinstance(x, dict) and "trades" in x:
                items = [
                    it
                    for it in x["trades"]
                    if reduce_ok(
                        it.get("product_id"),
                        it.get("side"),
                        float(it.get("quantity") or 0),
                    )
                ]
                dropped += len(x["trades"]) - len(items)
                kept += len(items)
                if items:
                    out.append(dict(x, trades=items))
            elif isinstance(x, (tuple, list)) and len(x) >= 3:
                if reduce_ok(x[0], x[1], float(x[2])):
                    out.append(x)
                    kept += 1
                else:
                    dropped += 1
            else:
                out.append(x)
        if dropped:
            self.g_st["guarded"] += 1
            self.g_st["dropped"] += dropped
            self.g_st["kept"] += kept
            try:
                self.capst["guard_time"] = dict(self.g_st)
            except Exception:
                pass
            if not out:
                self.awaiting = None
                self.inflight = None
        return out

    def hedge(self, market, portfolio):
        t0 = time.perf_counter()
        r = super().hedge(market, portfolio)
        try:
            return self._g_filter(r, portfolio, time.perf_counter() - t0)
        except Exception:
            return r

    def on_market(self, market, portfolio, exchange=None):
        t0 = time.perf_counter()
        r = super().on_market(market, portfolio, exchange)
        try:
            return self._g_filter(r, portfolio, time.perf_counter() - t0)
        except Exception:
            return r


T_DEADLINE = 0.5


class DeadlineMixin:
    def _dl_init(self, t_deadline):
        self.t_deadline = float(t_deadline)
        self._dl_t0 = None
        self.dl_st = dict(slices_cut=0, quotes_cut=0)

    def _dl_late(self):
        return (
            self._dl_t0 is not None
            and time.perf_counter() - self._dl_t0 > self.t_deadline
        )

    def _slices(self, q, cap_l, cap_s, guard):
        if self._dl_late() and not bool(getattr(self, "closing_now", False)):
            self.dl_st["slices_cut"] += 1
            try:
                self.capst["deadline"] = dict(self.dl_st)
            except Exception:
                pass
            return np.zeros(len(q))
        return super()._slices(q, cap_l, cap_s, guard)

    def hedge(self, market, portfolio):
        self._dl_t0 = time.perf_counter()
        try:
            return super().hedge(market, portfolio)
        finally:
            self._dl_t0 = None

    def on_market(self, market, portfolio, exchange=None):
        self._dl_t0 = time.perf_counter()
        try:
            return super().on_market(market, portfolio, exchange)
        finally:
            self._dl_t0 = None

    def quote(self, orders, market, portfolio):
        self._dl_t0 = time.perf_counter()
        try:
            out = super().quote(orders, market, portfolio)
            if out and self._dl_late():
                self.dl_st["quotes_cut"] += 1
                try:
                    self.capst["deadline"] = dict(self.dl_st)
                except Exception:
                    pass
                qm = getattr(self, "qmap", None)
                if isinstance(qm, dict):
                    for o in out:
                        qm.pop(o, None)
                self.lq = []
                n = len(self.pub) if getattr(self, "pub", None) is not None else 0
                if n:
                    self.pend_up = np.zeros(n)
                    self.pend_dn = np.zeros(n)

                return {
                    o.get("order_id"): None
                    for o in orders
                    if o.get("order_id") is not None
                }
            return out
        finally:
            self._dl_t0 = None


SESSIONS = [
    3,
    5,
    11,
    12,
    14,
    15,
    18,
    21,
    27,
    29,
    30,
    32,
    35,
    36,
    38,
    39,
    41,
    42,
    45,
    48,
    54,
    57,
    60,
    63,
    65,
    66,
    71,
    72,
    74,
    81,
    86,
    90,
    93,
    96,
    98,
    99,
]
P_EDGES = [
    -40.0,
    -20.0,
    -10.0,
    -5.0,
    0.0,
    2.5,
    5.0,
    7.5,
    10.0,
    12.5,
    15.0,
    17.5,
    20.0,
    25.0,
    30.0,
    35.0,
    40.0,
    45.0,
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
    100.0,
    120.0,
    140.0,
    160.0,
    200.0,
    250.0,
    300.0,
    400.0,
]
P_CELLS = [
    [
        0.0,
        0.000151,
        0.000235,
        0.000771,
        0.000452,
        0.000938,
        0.00129,
        0.001877,
        0.002496,
        0.00372,
        0.005412,
        0.006635,
        0.022987,
        0.038435,
        0.057234,
        0.06794,
        0.072296,
        0.067253,
        0.11879,
        0.09515,
        0.080489,
        0.07042,
        0.055826,
        0.068727,
        0.038804,
        0.028014,
        0.036508,
        0.025635,
        0.014174,
        0.017341,
    ],
    [
        1.7e-05,
        3.3e-05,
        3.3e-05,
        0.000133,
        0.0001,
        0.00015,
        0.00025,
        0.000267,
        0.000666,
        0.001016,
        0.001283,
        0.002149,
        0.007348,
        0.01433,
        0.023694,
        0.031758,
        0.035424,
        0.03699,
        0.07548,
        0.07518,
        0.079729,
        0.091176,
        0.097191,
        0.156425,
        0.091826,
        0.049204,
        0.056652,
        0.036324,
        0.015879,
        0.019295,
    ],
    [
        1.7e-05,
        5.9e-05,
        0.000192,
        0.000368,
        0.000293,
        0.000452,
        0.000686,
        0.001054,
        0.001573,
        0.002108,
        0.002845,
        0.004334,
        0.014776,
        0.026472,
        0.039909,
        0.052133,
        0.054191,
        0.05481,
        0.098902,
        0.087984,
        0.089406,
        0.088402,
        0.080479,
        0.103169,
        0.054735,
        0.03422,
        0.043498,
        0.03048,
        0.01496,
        0.017495,
    ],
    [
        0.000271,
        0.002506,
        0.004556,
        0.010551,
        0.008552,
        0.013616,
        0.018002,
        0.022337,
        0.027418,
        0.03299,
        0.036529,
        0.037918,
        0.085167,
        0.09023,
        0.093549,
        0.087944,
        0.079544,
        0.064811,
        0.096056,
        0.065065,
        0.040983,
        0.024657,
        0.014242,
        0.016901,
        0.009518,
        0.006029,
        0.005555,
        0.002506,
        0.00083,
        0.001169,
    ],
    [
        8.3e-05,
        0.000782,
        0.001182,
        0.00278,
        0.002564,
        0.003629,
        0.005061,
        0.006876,
        0.00864,
        0.011703,
        0.014151,
        0.015416,
        0.041237,
        0.057185,
        0.068939,
        0.075315,
        0.077579,
        0.078594,
        0.143138,
        0.123061,
        0.087917,
        0.057235,
        0.037474,
        0.038456,
        0.016931,
        0.00924,
        0.008274,
        0.003596,
        0.001498,
        0.001465,
    ],
    [
        0.000226,
        0.001557,
        0.00283,
        0.006379,
        0.005609,
        0.007778,
        0.010833,
        0.013763,
        0.016811,
        0.021641,
        0.023056,
        0.026757,
        0.063099,
        0.076636,
        0.086683,
        0.089479,
        0.083979,
        0.074644,
        0.121066,
        0.087687,
        0.061165,
        0.039624,
        0.023065,
        0.023399,
        0.012357,
        0.007401,
        0.007099,
        0.003198,
        0.001021,
        0.001155,
    ],
    [
        0.008627,
        0.033165,
        0.037784,
        0.058655,
        0.036646,
        0.043133,
        0.046207,
        0.049179,
        0.052388,
        0.053034,
        0.052541,
        0.04979,
        0.095403,
        0.089137,
        0.071068,
        0.058638,
        0.043439,
        0.033114,
        0.041452,
        0.020599,
        0.010155,
        0.005417,
        0.003447,
        0.003057,
        0.001647,
        0.000832,
        0.000696,
        0.000442,
        0.000221,
        8.5e-05,
    ],
    [
        0.003005,
        0.011938,
        0.014271,
        0.024681,
        0.016857,
        0.019812,
        0.024228,
        0.028627,
        0.031263,
        0.034335,
        0.036585,
        0.038969,
        0.086938,
        0.096927,
        0.09822,
        0.088432,
        0.073573,
        0.063717,
        0.092075,
        0.05408,
        0.026645,
        0.014624,
        0.007169,
        0.006162,
        0.002535,
        0.001679,
        0.001461,
        0.000504,
        0.000269,
        0.00042,
    ],
    [
        0.005805,
        0.020669,
        0.025332,
        0.040792,
        0.027161,
        0.031825,
        0.035725,
        0.039039,
        0.04309,
        0.044399,
        0.045716,
        0.046295,
        0.093235,
        0.094485,
        0.088068,
        0.075553,
        0.060135,
        0.047385,
        0.062727,
        0.033192,
        0.016458,
        0.008439,
        0.004563,
        0.004463,
        0.002214,
        0.001158,
        0.001158,
        0.000478,
        0.00026,
        0.000185,
    ],
    [
        0.000251,
        0.001271,
        0.002475,
        0.006053,
        0.005669,
        0.008026,
        0.010351,
        0.013678,
        0.019147,
        0.02224,
        0.026103,
        0.028745,
        0.065566,
        0.07575,
        0.081954,
        0.082673,
        0.077539,
        0.06575,
        0.10595,
        0.075131,
        0.055082,
        0.038577,
        0.028661,
        0.034113,
        0.022207,
        0.013862,
        0.017541,
        0.009515,
        0.003194,
        0.002926,
    ],
    [
        6.7e-05,
        0.000317,
        0.0005,
        0.001067,
        0.000883,
        0.001234,
        0.002384,
        0.003034,
        0.004117,
        0.005451,
        0.007235,
        0.009718,
        0.026788,
        0.037857,
        0.049076,
        0.05546,
        0.058394,
        0.060061,
        0.116605,
        0.11047,
        0.100152,
        0.087333,
        0.065912,
        0.081448,
        0.042191,
        0.023688,
        0.027138,
        0.012686,
        0.005068,
        0.003667,
    ],
    [
        7.5e-05,
        0.000788,
        0.001308,
        0.003144,
        0.002632,
        0.004334,
        0.005784,
        0.00778,
        0.010622,
        0.013061,
        0.015844,
        0.019106,
        0.045966,
        0.058457,
        0.070512,
        0.07472,
        0.074075,
        0.067997,
        0.116754,
        0.097431,
        0.078652,
        0.057736,
        0.040583,
        0.04926,
        0.026977,
        0.018208,
        0.020447,
        0.010479,
        0.004125,
        0.003144,
    ],
    [
        0.002119,
        0.013826,
        0.022774,
        0.045313,
        0.031908,
        0.038013,
        0.044186,
        0.047718,
        0.050241,
        0.053622,
        0.051503,
        0.050056,
        0.091534,
        0.087952,
        0.076582,
        0.063899,
        0.052563,
        0.041259,
        0.05485,
        0.0292,
        0.016702,
        0.009655,
        0.00624,
        0.00767,
        0.003717,
        0.00222,
        0.002573,
        0.001211,
        0.000421,
        0.000471,
    ],
    [
        0.000669,
        0.0043,
        0.00768,
        0.015544,
        0.010859,
        0.013754,
        0.016632,
        0.020028,
        0.023324,
        0.025449,
        0.02826,
        0.02831,
        0.067848,
        0.081685,
        0.091172,
        0.089633,
        0.085768,
        0.078188,
        0.12395,
        0.07531,
        0.040893,
        0.023642,
        0.013486,
        0.015711,
        0.007161,
        0.003731,
        0.003631,
        0.001891,
        0.00082,
        0.000669,
    ],
    [
        0.001406,
        0.008647,
        0.015009,
        0.029758,
        0.021747,
        0.025916,
        0.03057,
        0.034638,
        0.037443,
        0.038899,
        0.039108,
        0.041461,
        0.08457,
        0.08853,
        0.088119,
        0.081079,
        0.070541,
        0.058955,
        0.082913,
        0.046734,
        0.025573,
        0.015017,
        0.008948,
        0.010397,
        0.005098,
        0.003005,
        0.003114,
        0.001574,
        0.000628,
        0.000603,
    ],
    [
        0.021546,
        0.063979,
        0.066097,
        0.093286,
        0.051062,
        0.053961,
        0.053701,
        0.054187,
        0.05344,
        0.049742,
        0.048753,
        0.045853,
        0.079796,
        0.06384,
        0.050853,
        0.038839,
        0.028231,
        0.021251,
        0.026477,
        0.013872,
        0.008073,
        0.00415,
        0.003455,
        0.00283,
        0.001198,
        0.00059,
        0.000469,
        0.000295,
        8.7e-05,
        8.7e-05,
    ],
    [
        0.007638,
        0.024524,
        0.027759,
        0.042375,
        0.026455,
        0.028995,
        0.034415,
        0.038835,
        0.041393,
        0.044391,
        0.045779,
        0.047219,
        0.091051,
        0.093456,
        0.083616,
        0.070964,
        0.058465,
        0.047185,
        0.066865,
        0.036972,
        0.018935,
        0.008926,
        0.004437,
        0.004929,
        0.002117,
        0.000677,
        0.001101,
        0.000288,
        0.000169,
        6.8e-05,
    ],
    [
        0.014129,
        0.0442,
        0.045523,
        0.067284,
        0.039894,
        0.043031,
        0.046477,
        0.049554,
        0.049889,
        0.050267,
        0.05007,
        0.048677,
        0.089964,
        0.080373,
        0.064903,
        0.05233,
        0.0409,
        0.0313,
        0.040315,
        0.021907,
        0.01119,
        0.006239,
        0.003876,
        0.003902,
        0.001882,
        0.000619,
        0.000705,
        0.000335,
        0.00018,
        8.6e-05,
    ],
    [
        0.001532,
        0.013035,
        0.024045,
        0.045844,
        0.029609,
        0.035838,
        0.040279,
        0.042781,
        0.043461,
        0.044091,
        0.045605,
        0.044261,
        0.087093,
        0.079588,
        0.069514,
        0.062316,
        0.051527,
        0.041249,
        0.063405,
        0.040977,
        0.026597,
        0.01763,
        0.012065,
        0.014754,
        0.008168,
        0.005275,
        0.005326,
        0.002263,
        0.001021,
        0.000851,
    ],
    [
        0.000437,
        0.002554,
        0.005562,
        0.012031,
        0.009443,
        0.010737,
        0.013173,
        0.014484,
        0.017189,
        0.019155,
        0.021272,
        0.024095,
        0.054054,
        0.064488,
        0.073797,
        0.076334,
        0.073612,
        0.071797,
        0.121516,
        0.091288,
        0.065782,
        0.044123,
        0.030614,
        0.034462,
        0.018668,
        0.010199,
        0.010485,
        0.004721,
        0.00205,
        0.001882,
    ],
    [
        0.001001,
        0.007038,
        0.014421,
        0.026732,
        0.019265,
        0.022856,
        0.026581,
        0.028599,
        0.031063,
        0.032383,
        0.034208,
        0.035385,
        0.073536,
        0.077076,
        0.078809,
        0.073065,
        0.066086,
        0.058551,
        0.089993,
        0.061528,
        0.041103,
        0.027531,
        0.018172,
        0.021981,
        0.011815,
        0.007299,
        0.007534,
        0.003481,
        0.00143,
        0.00148,
    ],
    [
        0.0117,
        0.05892,
        0.073505,
        0.102604,
        0.055894,
        0.052903,
        0.053536,
        0.052199,
        0.049032,
        0.04773,
        0.04393,
        0.041168,
        0.072572,
        0.058797,
        0.049279,
        0.038776,
        0.029838,
        0.025035,
        0.033023,
        0.017734,
        0.010327,
        0.006597,
        0.004346,
        0.004645,
        0.002094,
        0.001425,
        0.001548,
        0.00051,
        0.000123,
        0.000211,
    ],
    [
        0.004033,
        0.019501,
        0.025695,
        0.038543,
        0.024827,
        0.025083,
        0.029694,
        0.032417,
        0.033897,
        0.035327,
        0.036331,
        0.038236,
        0.082378,
        0.086445,
        0.087823,
        0.077477,
        0.068407,
        0.058265,
        0.079689,
        0.045724,
        0.025848,
        0.015383,
        0.008747,
        0.009444,
        0.004203,
        0.002518,
        0.002263,
        0.001106,
        0.000442,
        0.000255,
    ],
    [
        0.007607,
        0.039155,
        0.049112,
        0.069791,
        0.040678,
        0.042116,
        0.044181,
        0.044121,
        0.043897,
        0.044697,
        0.043656,
        0.04394,
        0.082347,
        0.074937,
        0.067244,
        0.054964,
        0.046436,
        0.037219,
        0.049645,
        0.027701,
        0.01561,
        0.009466,
        0.006368,
        0.006781,
        0.003408,
        0.001799,
        0.001678,
        0.00074,
        0.000404,
        0.000301,
    ],
    [
        0.051612,
        0.11648,
        0.099308,
        0.121267,
        0.062833,
        0.061205,
        0.056476,
        0.052639,
        0.046572,
        0.042909,
        0.038529,
        0.033316,
        0.057387,
        0.042134,
        0.030777,
        0.022792,
        0.016706,
        0.011958,
        0.015834,
        0.0075,
        0.004574,
        0.003023,
        0.001512,
        0.001434,
        0.000426,
        0.000426,
        9.7e-05,
        0.000155,
        5.8e-05,
        5.8e-05,
    ],
    [
        0.019839,
        0.050841,
        0.051552,
        0.070893,
        0.041881,
        0.044779,
        0.047339,
        0.050556,
        0.05077,
        0.050681,
        0.049419,
        0.046414,
        0.086003,
        0.076243,
        0.061116,
        0.049685,
        0.039517,
        0.030327,
        0.038113,
        0.020976,
        0.010506,
        0.005244,
        0.002844,
        0.00256,
        0.001049,
        0.000267,
        0.000302,
        0.000231,
        3.6e-05,
        1.8e-05,
    ],
    [
        0.033763,
        0.083889,
        0.076719,
        0.10027,
        0.055663,
        0.056331,
        0.055107,
        0.054161,
        0.052704,
        0.049096,
        0.044801,
        0.040702,
        0.070328,
        0.055431,
        0.042965,
        0.032122,
        0.024701,
        0.019395,
        0.023161,
        0.012615,
        0.006502,
        0.003608,
        0.002235,
        0.002198,
        0.00077,
        0.000334,
        0.00025,
        8.3e-05,
        4.6e-05,
        4.6e-05,
    ],
]


P_POS = 0.5
PNL_FIELD = [
    144120.59,
    115227.67,
    106175.31,
    92369.99,
    38564.96,
    31990.91,
    30125.93,
    29988.46,
    27822.15,
    10230.73,
    7435.38,
    52.52,
]
PRIOR_RATE = 183.5461


MS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
NT = 23.0


def _phi(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def make(Base):
    class Dealer(Base):
        def __init__(
            self,
            s7=True,
            grid_max=150.0,
            start=20,
            w_pool=15.0,
            w_prior=40.0,
            fade_iv=15.0,
            m0=0.1,
            m_top=3.0,
            up=1.3,
            down=0.7,
            ahead=0.15,
            s_floor=0.1,
            brake_iv=6,
            brake_frac=1.0,
            pfix=50.0,
            m_bot=20000.0,
            w_leg=1250.0,
            pace_n=15,
            rt_q=2,
            rt_n=10,
            guard=False,
            bonus_mode="shadow",
            meta_fix=True,
            **kw,
        ):
            self.s7 = s7
            self.s7c = dict(
                grid_max=grid_max,
                start=start,
                w_pool=w_pool,
                w_prior=w_prior,
                fade=0.5 ** (1.0 / fade_iv),
                m0=m0,
                m_top=m_top,
                up=up,
                down=down,
                ahead=ahead,
                s_floor=s_floor,
                brake_iv=brake_iv,
                brake_frac=brake_frac,
                pfix=pfix,
                m_bot=m_bot,
                w_leg=w_leg,
                pace_n=pace_n,
                rt_q=rt_q,
                rt_n=rt_n,
                bonus_mode=bonus_mode,
                meta_fix=meta_fix,
            )
            super().__init__(guard=guard, **kw)
            if s7:
                self.order_value = 0.0
                self.notional_bps = 0.0
                if bonus_mode != "budget":
                    self.c_pricing = "s7"

            self.s7_EG = np.arange(-grid_max, 26.0)
            e = np.array(P_EDGES, float)
            self.s7_edges = e
            self.s7_prior = np.array(P_CELLS, float)
            self.s7_H = np.zeros_like(self.s7_prior)
            self.s7_terc = None
            self.s7_st = dict(
                scale_o=1.0,
                scale_n=1.0,
                lam_o=0.0,
                lam_n=0.0,
                iv=None,
                eq0=None,
                eq=0.0,
                spend=0.0,
                cust_net=0.0,
                spend_o=0.0,
                spend_n=0.0,
                wins_o=0,
                wins_n=0,
                orders=0,
                notional=0.0,
                brake_o=False,
                brake_n=False,
                gate=False,
                plans=0,
            )
            self.s7_riv = {}
            self.s7_hist = []
            self.s7_cur = {}
            self.s7_sample = []
            self.s7_cur_sample = {}
            self.s7_q = {}
            self.s7_P = None
            self.s7_meta = {}

        def _s7_curves(self):
            H = self.s7_H
            tot = H.sum(0)
            shared = tot / tot.sum() if tot.sum() > 0 else self.s7_prior.mean(0)
            c = self.s7c
            post = H + c["w_pool"] * shared[None, :] + c["w_prior"] * self.s7_prior
            cdf = np.concatenate([np.zeros((27, 1)), np.cumsum(post, 1)], 1)
            cdf = cdf / cdf[:, -1:]
            conc = -self.s7_EG
            self.s7_P = np.stack(
                [np.interp(conc, self.s7_edges, cdf[k]) for k in range(27)]
            )
            self.s7_cdf = cdf
            self.s7_gr27 = np.array(
                [float(np.interp(0.5, cdf[k], self.s7_edges)) for k in range(27)]
            )
            self._s7_eg_l = self.s7_EG.tolist()

        def _s7_pwin(self, cell, e):
            return np.interp(e, self.s7_edges, self.s7_cdf[cell])

        def _s7_cell(self, i, qty, cl):
            if self.s7_terc is None:
                self.s7_terc = np.quantile(self.fair, [1 / 3.0, 2 / 3.0])
                self._s7_t0 = float(self.s7_terc[0])
                self._s7_t1 = float(self.s7_terc[1])
            fi = float(self.fair[i])
            t = 0 if fi < self._s7_t0 else 1 if fi < self._s7_t1 else 2
            qi = 0 if qty <= 2 else 1 if qty <= 4 else 2
            return (qi * 3 + t) * 3 + int(cl)

        def _s7_gr_bp(self, cell):
            return float(self.s7_gr27[cell])

        def _s7_interval(self):
            st, c = self.s7_st, self.s7c
            if self.s7_cur or self.s7_cur_sample:
                self.s7_hist.append(self.s7_cur)
                self.s7_cur = {}
                self.s7_sample.append(list(self.s7_cur_sample.values()))
                self.s7_cur_sample = {}
                self.s7_hist = self.s7_hist[-c["pace_n"] :]
                self.s7_sample = self.s7_sample[-c["pace_n"] :]
            self.s7_H *= c["fade"]
            self._s7_curves()
            iv = int(self.iv or 0)
            book = st["eq"] + st["spend"]
            left = max(self.n_intervals - iv, 0)
            proj_book = book * self.n_intervals / max(iv, 1)

            st["gate"] = (st["eq"] + max(book, 0.0) * left / max(iv, 1)) < c[
                "m_bot"
            ] or iv < 1
            if iv < c["start"]:
                best_o = best_n = 0.0
                for lab, (o, n, edge) in self.s7_riv.items():
                    if book > 0 and edge / book <= -1.0:
                        continue
                    best_o, best_n = max(best_o, o), max(best_n, n)
                for leg, mine, best in (
                    ("o", st["orders"], best_o),
                    ("n", st["notional"], best_n),
                ):
                    if iv >= 2:
                        k = "scale_" + leg
                        st[k] = max(
                            c["s_floor"],
                            st[k]
                            * (
                                c["down"] if mine > (1 + c["ahead"]) * best else c["up"]
                            ),
                        )
                    br = False
                    if iv >= c["brake_iv"]:
                        wins = st["wins_" + leg]
                        sp = st["spend_" + leg]
                        need = max((1 + c["ahead"]) * best - mine, 0.0)
                        unit = sp / max(wins if leg == "o" else st["notional"], 1.0)
                        br = unit * need > c["brake_frac"] * max(book, 0.0)
                    st["brake_" + leg] = br
            else:
                self._s7_points(iv, left, proj_book)

        def _s7_points(self, iv, left, proj_book):
            st, c = self.s7_st, self.s7c
            st["lam_o"] = st["lam_n"] = 0.0
            rows = [x for r in self.s7_sample for x in r]
            if not rows or proj_book <= 0 or left <= 0 or len(self.s7_hist) < 2:
                return
            cell = np.array([r[0] for r in rows])
            nt = np.array([r[1] for r in rows])
            B = np.array([r[2] for r in rows])
            per = 1.0 / len(self.s7_sample)
            gr = np.array([self._s7_gr_bp(k) for k in range(27)])[cell]
            Go = float(np.median(gr * nt * 1e-4))
            Gn = float(np.median(gr)) * 1e-4
            mult = np.geomspace(0.1, 3.0, 24)
            E = np.maximum(gr, 1.0)[:, None] * mult[None, :]
            P = np.stack([self._s7_pwin(k, E[j]) for j, k in enumerate(cell)])
            margin = (B[:, None] - E) * nt[:, None] * 1e-4
            names = [k for k in self.s7_riv]
            if not names:
                return
            H = self.s7_hist
            po = np.array([[h.get(k, (0, 0))[0] for k in names] for h in H], float)
            pn = np.array([[h.get(k, (0, 0))[1] for k in names] for h in H], float)
            ro = np.array([self.s7_riv[k][0] for k in names]) + po.mean(0) * left
            rn = np.array([self.s7_riv[k][1] for k in names]) + pn.mean(0) * left
            e = left / math.sqrt(len(H))
            so = e * po.std(0, ddof=1) + 1.0
            sn = e * pn.std(0, ddof=1) + 1.0
            pts = (
                lambda x, tot, sd: c["w_leg"]
                * ((NT - float(_phi((tot - x) / sd).sum())) / NT) ** 2
            )
            ar = np.arange(len(rows))
            best = -1e18
            pnl_now = st["eq"]
            book_rate = (st["eq"] + st["spend"]) / max(iv, 1)
            for lo in MS:
                for ln in MS:
                    obj = P * (margin + lo * Go + ln * Gn * nt[:, None])
                    k = np.argmax(obj, 1)
                    w = np.where(obj[ar, k] > 0, P[ar, k], 0.0)
                    do = float(w.sum()) * left * per
                    dn = float((w * nt).sum()) * left * per
                    cost = float((-w * margin[ar, k]).sum()) * left * per
                    if lo + ln > 0 and pnl_now + book_rate * left - cost < c["m_bot"]:
                        continue
                    v = (
                        pts(st["orders"] + do, ro, so)
                        + pts(st["notional"] + dn, rn, sn)
                        - c["pfix"] * 100.0 * cost / proj_book
                    )
                    if v > best:
                        best = v
                        st["lam_o"] = lo * Go
                        st["lam_n"] = ln * Gn
            st["plans"] += 1

        def _s7_bonus(self, cells, qty, nt):
            st, c = self.s7_st, self.s7c
            if c["bonus_mode"] == "budget":
                return np.full(len(cells), max(float(self.order_value), 0.0))
            if st["gate"]:
                return np.zeros(len(cells))
            if int(self.iv or 0) >= c["start"]:
                return st["lam_o"] + st["lam_n"] * nt
            gr = np.array([self._s7_gr_bp(k) for k in cells]) * nt * 1e-4
            t = cells // 3 % 3
            b = np.zeros(len(cells))
            if not st["brake_o"]:
                b += np.where(
                    (qty <= c["rt_q"]) & (t == 0),
                    min(c["m0"] * st["scale_o"], c["m_top"]) * gr,
                    0.0,
                )
            if not st["brake_n"]:
                b += np.where(
                    (qty >= c["rt_n"]) & (t == 2),
                    min(c["m0"] * st["scale_n"], c["m_top"]) * gr,
                    0.0,
                )
            return b

        def _new_interval(self, market):
            iv0 = self.iv
            out = super()._new_interval(market)
            if self.s7 and self.ready and self.iv != iv0:
                try:
                    self._s7_interval()
                except Exception:
                    pass
            return out

        def on_market(self, market, portfolio, exchange=None):
            out = super().on_market(market, portfolio, exchange)
            if self.s7 and self.ready:
                try:
                    q = (
                        self._q_last
                        if getattr(self, "_q_last", None) is not None
                        else self._positions(portfolio)
                    )
                    eq = float(portfolio.get("cash") or 0.0) + float(q @ self.fair)
                    st = self.s7_st
                    if st["eq0"] is None:
                        st["eq0"] = eq
                    st["eq"] = eq - st["eq0"]
                except Exception:
                    pass
            return out

        def quote(self, orders, market, portfolio):
            if not self.s7:
                return super().quote(orders, market, portfolio)
            try:
                return self._s7_quote(orders, market, portfolio)
            except Exception:
                return {}

        def _s7_quote(self, orders, market, portfolio):
            if not self.ready:
                self._setup(market)
                self._new_interval(market)
            self._observe(market, boundary=False)
            if self.s7_P is None:
                self._s7_curves()
            q = self._positions(portfolio)
            self._settle_inflight(portfolio)
            hi, lo = self._bounds(q)
            m = self._alpha()
            X = (q * self.V) @ self.E
            gp = self.E @ (m - self.lam * X)
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(bool(market.get("closing")))
            has_g = len(self.g_int) > 0
            ghi_l = (self.G @ hi).tolist() if has_g else None
            glo_l = (self.G @ lo).tolist() if has_g else None
            gcap_l = gcap.tolist() if has_g else None
            xhat = self._accuracy().tolist()
            n_x = len(xhat)
            idx_d = self.idx
            cust_d = self.cust
            meta_fix = self.s7c["meta_fix"]
            s7_meta = self.s7_meta
            oid, ii, dq, cl = [], [], [], []
            for o in orders:
                o_id = o.get("order_id")
                sd = o.get("side")
                cid = o.get("customer_id")
                if meta_fix and o_id is not None:
                    s7_meta[o_id] = (sd, cid)
                i = idx_d.get(o.get("product_id"))
                qty = float(o.get("quantity") or 0.0)
                if i is None or qty <= 0.0:
                    continue
                oid.append(o_id)
                ii.append(i)
                dq.append(-qty if sd == "BUY" else qty)
                cc = cust_d.get(cid)
                x = xhat[cc] if cc is not None and cc < n_x else 0.5
                cl.append(0 if x >= 0.52 else 1 if x <= 0.48 else 2)
            if meta_fix:
                while len(s7_meta) > 20000:
                    s7_meta.pop(next(iter(s7_meta)))
            out = {}
            if not oid:
                self.lq = []
                return out
            ii_a = np.array(ii)
            dq_a = np.array(dq)
            cl_a = np.array(cl)
            qty_a = np.abs(dq_a)
            a = -np.sign(dq_a)
            val = self.V[ii_a]
            fair = self.fair[ii_a]
            res = val * (1.0 + gp[ii_a]) - 0.5 * dq_a * val * val * self.quad[ii_a]
            cd = self._cdelay()
            c_rep = self.fee[ii_a] + (qty_a + 1.0) / np.maximum(self.k[ii_a], 1.0) + cd
            pa = np.maximum(self.pub[ii_a], fair) * (1.0 + c_rep)
            pb = np.minimum(self.pub[ii_a], fair) * (1.0 - c_rep)
            res = np.where((cap_l[ii_a] - hi[ii_a]) >= qty_a, np.minimum(res, pa), res)
            res = np.where((cap_s[ii_a] + lo[ii_a]) >= qty_a, np.maximum(res, pb), res)
            nt = fair * qty_a
            if self.s7_terc is None:
                self.s7_terc = np.quantile(self.fair, [1 / 3.0, 2 / 3.0])
                self._s7_t0 = float(self.s7_terc[0])
                self._s7_t1 = float(self.s7_terc[1])
            cells = (
                ((qty_a > 2).astype(int) + (qty_a > 4).astype(int)) * 3
                + (fair >= self._s7_t0).astype(int)
                + (fair >= self._s7_t1).astype(int)
            ) * 3 + cl_a
            B = a * (fair - res) / fair * 1e4
            bonus = self._s7_bonus(cells, qty_a, nt)
            EG = self.s7_EG
            price = fair[:, None] * (1.0 + a[:, None] * EG[None, :] * 1e-4)
            value = (
                a[:, None] * (price - res[:, None]) * qty_a[:, None] + bonus[:, None]
            )
            obj = value * self.s7_P[cells]
            j = np.argmax(obj, axis=1)
            best = obj[np.arange(len(ii)), j]
            px = price[np.arange(len(ii)), j]
            cells_l = cells.tolist()
            nt_l = nt.tolist()
            B_l = B.tolist()
            cur_sample = self.s7_cur_sample
            for k, o in enumerate(oid):
                cur_sample[o] = (cells_l[k], nt_l[k], B_l[k])
            hi_l = hi.tolist()
            lo_l = lo.tolist()
            cap_l_l = cap_l.tolist()
            cap_s_l = cap_s.tolist()
            best_l = best.tolist()
            px_l = px.tolist()
            j_l = j.tolist()
            bonus_l = bonus.tolist()
            qty_l = qty_a.tolist()
            up_l = [0.0] * len(q)
            dn_l = [0.0] * len(q)
            gup_l = [0.0] * len(self.g_int)
            gdn_l = [0.0] * len(self.g_int)
            gq_l = (self.G @ q).tolist() if guard else None
            q_l = q.tolist() if guard else None
            g_pairs = self._g_pairs
            tick_l = self._tick_l
            eg_l = self._s7_eg_l
            eg_off = len(eg_l) - 66
            s7_q = self.s7_q
            c_live = getattr(self, "c_live", False)
            qmap = self.qmap
            floor = math.floor
            ceil = math.ceil
            lq = []
            for k in np.argsort(-(best / np.maximum(qty_a, 1.0))).tolist():
                o = oid[k]
                i = ii[k]
                d = dq[k]
                if best_l[k] <= 0.0 or px_l[k] <= 0.0:
                    out[o] = None
                    continue
                ok = (
                    (hi_l[i] + up_l[i] + d <= cap_l_l[i])
                    if d > 0.0
                    else (lo_l[i] - dn_l[i] + d >= -cap_s_l[i])
                )
                gp_i = g_pairs[i]
                if ok and gp_i:
                    if d > 0.0:
                        for gi, w in gp_i:
                            if ghi_l[gi] + gup_l[gi] + w * d > gcap_l[gi]:
                                ok = False
                                break
                    else:
                        for gi, w in gp_i:
                            if glo_l[gi] - gdn_l[gi] + w * d < -gcap_l[gi]:
                                ok = False
                                break
                if ok and guard:
                    ok = abs(q_l[i] + d) < abs(q_l[i]) and all(
                        abs(gq_l[gi] + w * d) < abs(gq_l[gi]) for gi, w in gp_i
                    )
                if not ok:
                    out[o] = None
                    continue
                if d > 0.0:
                    up_l[i] += d
                    for gi, w in gp_i:
                        gup_l[gi] += w * d
                else:
                    dn_l[i] -= d
                    for gi, w in gp_i:
                        gdn_l[gi] -= w * d
                t = tick_l[i]
                p = (
                    floor(px_l[k] / t + 1e-9) * t
                    if d > 0.0
                    else ceil(px_l[k] / t - 1e-9) * t
                )
                if p <= 0.0:
                    out[o] = None
                    continue
                out[o] = round(p, 10)
                jk = j_l[k]
                e = -eg_l[jk]
                legs = 0.0 if bonus_l[k] <= 0.0 else 1.0
                s7_q[o] = (cells_l[k], e, B_l[k], nt_l[k], legs, int(qty_l[k]))
                jj = jk - eg_off
                jj = 0 if jj < 0 else (65 if jj > 65 else jj)
                lq.append((i, d, jj, cl[k]))
                if c_live:
                    qmap[o] = (jj, cl[k])
            self.pend_up = np.array(up_l)
            self.pend_dn = np.array(dn_l)
            self.lq = lq
            return out

        def on_customer_result(self, result):
            if self.s7:
                try:
                    self._s7_result(result)
                except Exception:
                    pass
            return super().on_customer_result(result)

        def _s7_result(self, r):
            o = r.get("order_id")
            mine = self.s7_q.pop(o, None)
            side, cust = r.get("side"), r.get("customer_id")
            if self.s7c["meta_fix"]:
                ms, mc = self.s7_meta.pop(o, (None, None))
                side = side or ms
                cust = cust or mc
            known = side is not None or not self.s7c["meta_fix"]
            i = self.idx.get(r.get("product_id"))
            px = r.get("price")
            if i is None or px is None or not r.get("winner"):
                return
            fair = float(self.fair[i])
            qty = float(r.get("quantity") or 0.0)
            buy = side == "BUY"
            conc = ((fair - px) if buy else (px - fair)) / fair * 1e4
            if not known:
                self.s7_st["unseen"] = self.s7_st.get("unseen", 0) + 1
            nt = qty * float(px)
            st = self.s7_st
            if r.get("traded"):
                lab = "me"
                st["orders"] += 1
                st["notional"] += nt
                if mine is not None:
                    cell, e, B, nt0, legs, _ = mine
                    sp = max(0.0, (e - B) * nt0 * 1e-4)
                    st["spend"] += sp
                    st["cust_net"] += (B - e) * nt0 * 1e-4
                    if legs > 0:
                        if qty <= self.s7c["rt_q"]:
                            st["spend_o"] += sp
                            st["wins_o"] += 1
                        else:
                            st["spend_n"] += sp
                            st["wins_n"] += 1

                    cdf = self.s7_cdf[cell]
                    ce = np.interp(e, self.s7_edges, cdf)
                    if ce > 0:
                        pm = np.clip(np.diff(np.minimum(cdf, ce)), 0, None)
                        self.s7_H[cell] += pm / ce
            else:
                lab = str(r.get("winner"))
                rv = self.s7_riv.setdefault(lab, [0, 0.0, 0.0])
                rv[0] += 1
                rv[1] += nt
                if not known:
                    cur = self.s7_cur.setdefault(lab, [0, 0.0])
                    cur[0] += 1
                    cur[1] += nt
                    return
                rv[2] += -conc * nt * 1e-4
                cc = self.cust.get(cust)
                if cc is not None and cc < len(self.x0):
                    pn = self.prior_n
                    x = (self.right[cc] + pn * self.x0[cc]) / (self.count[cc] + pn)
                else:
                    x = 0.5
                cell = self._s7_cell(i, qty, 0 if x >= 0.52 else 1 if x <= 0.48 else 2)
                b = bisect.bisect_left(P_EDGES, conc) - 1
                if b < 0:
                    b = 0
                elif b >= self.s7_H.shape[1]:
                    b = self.s7_H.shape[1] - 1
                self.s7_H[cell, b] += 1.0
            cur = self.s7_cur.setdefault(lab, [0, 0.0])
            cur[0] += 1
            cur[1] += nt

    return Dealer


N_TEAMS = 23
W_PNL, W_ORD, W_NOT = 2500.0, 1250.0, 1250.0
W0 = 10.0
W_P = 100.0
LIVE_GAP = 13000.0
SIG = (56000.0 - 13000.0) / 2.0
GRID_N = 12


_PTS_ENEG = np.array([-15.0, -8.0, -4.0, -1.0, 0.0])
_PTS_EGEOM = np.geomspace(0.15, 5.0, 19)
_PTS_BGEOM = np.r_[0.0, np.geomspace(0.1, 10.0, GRID_N)]


def _Phi(z):
    return _norm_cdf(np.asarray(z, float))


def leg_points(x, riv_mean, riv_sd, p_pos, weight, n=N_TEAMS):
    riv_mean = np.asarray(riv_mean, float)
    riv_sd = np.maximum(np.asarray(riv_sd, float), 1e-9)
    if riv_mean.size == 0:
        return weight
    q = np.asarray(p_pos, float) * _Phi((riv_mean - x) / riv_sd)
    m = float(q.sum())
    v = float((q * (1.0 - q)).sum())
    return weight * (max(n - m, 0.0) ** 2 + v) / n**2


def _leg_points_vec(x, riv_mean, riv_sd, p_pos, weight, n=N_TEAMS):
    if riv_mean.size == 0:
        return np.full(x.shape, weight, dtype=float)
    q = p_pos * _norm_cdf((riv_mean[None, :] - x[:, None]) / riv_sd)
    m = q.sum(axis=1)
    v = (q * (1.0 - q)).sum(axis=1)
    return weight * (np.maximum(n - m, 0.0) ** 2 + v) / (n * n)


_Base = make(_R7CoreDealer)


class _PtsDealer(_Base):
    def __init__(
        self,
        grid_max=120.0,
        guard=False,
        live_gap=LIVE_GAP,
        sig=SIG,
        p_pos=None,
        pnl_field_scale=1.0,
        **kw,
    ):
        super().__init__(grid_max=grid_max, guard=guard, **kw)
        self.pt = dict(
            live_gap=float(live_gap),
            sig=float(sig),
            p_pos=float(P_POS if p_pos is None else p_pos),
            field=np.array(PNL_FIELD, float) * float(pnl_field_scale),
            prior_rate=float(PRIOR_RATE),
        )
        self.pt_log = []
        self.pt_need_plan = False

    def _s7_bonus(self, cells, qty, nt):
        st = self.s7_st
        return st["lam_o"] + st["lam_n"] * nt

    def _s7_interval(self):
        st, c = self.s7_st, self.s7c
        if self.s7_cur or self.s7_cur_sample:
            self.s7_hist.append(self.s7_cur)
            self.s7_cur = {}
            self.s7_sample.append(list(self.s7_cur_sample.values()))
            self.s7_cur_sample = {}
            self.s7_hist = self.s7_hist[-c["pace_n"] :]
            self.s7_sample = self.s7_sample[-c["pace_n"] :]
        self.s7_H *= c["fade"]
        self._s7_curves()
        self.pt_need_plan = True

    def _s7_quote(self, orders, market, portfolio):
        if self.pt_need_plan:
            self.pt_need_plan = False
            try:
                self._pts_plan()
            except Exception:
                pass
        return super()._s7_quote(orders, market, portfolio)

    def _pts_plan(self):
        st = self.s7_st
        c = self.s7c
        p = self.pt
        iv = int(self.iv or 0)
        left = max(self.n_intervals - iv, 0)
        st["lam_o"] = st["lam_n"] = 0.0
        rows = [x for r in self.s7_sample for x in r]
        if not rows or left <= 0:
            return
        per = 1.0 / len(self.s7_sample)
        if len(rows) > 600:
            step = len(rows) / 600.0
            per *= step
            rows = [rows[int(i * step)] for i in range(600)]
        arr = np.array(rows, dtype=float)
        cell = arr[:, 0].astype(int)
        nt = arr[:, 1]
        B = arr[:, 2]
        gr27 = self.s7_gr27
        gr = gr27[cell]
        Go = max(float(np.median(gr * nt * 1e-4)), 1e-6)
        Gn = max(float(np.median(gr)) * 1e-4, 1e-9)
        E_pos27 = np.minimum(
            np.maximum(gr27, 1.0)[:, None] * _PTS_EGEOM[None, :], c["grid_max"]
        )
        E27 = np.concatenate([np.broadcast_to(_PTS_ENEG, (27, 5)), E_pos27], axis=1)
        edges = self.s7_edges
        cdf = self.s7_cdf
        P27 = np.empty((27, 24), dtype=float)
        for k in range(27):
            P27[k] = np.interp(E27[k], edges, cdf[k])
        names = list(self.s7_riv)
        H = self.s7_hist
        if names and H:
            po = np.array([[h.get(k, (0, 0))[0] for k in names] for h in H], float)
            pn = np.array([[h.get(k, (0, 0))[1] for k in names] for h in H], float)
            cnt_o = np.array([self.s7_riv[k][0] for k in names], float)
            cnt_n = np.array([self.s7_riv[k][1] for k in names], float)
            seen = max(iv, 1)
            fo = cnt_o.mean() / seen
            fn = cnt_n.mean() / seen
            pace_o = (cnt_o + W0 * fo) / (seen + W0)
            pace_n = (cnt_n + W0 * fn) / (seen + W0)
            ro = cnt_o + pace_o * left
            rn = cnt_n + pace_n * left
            e = left / math.sqrt(len(H))
            so = np.maximum(
                e * (po.std(0, ddof=1) if len(H) > 1 else po.std(0)) + 1.0, 1e-9
            )[None, :]
            sn = np.maximum(
                e * (pn.std(0, ddof=1) if len(H) > 1 else pn.std(0)) + 1.0, 1e-9
            )[None, :]
            cedge_end = np.array([self.s7_riv[k][2] for k in names], float) * (
                self.n_intervals / seen
            )
            w_r = min(iv / 30.0, 1.0)
            p_pos_vec = (1.0 - w_r) * p["p_pos"] + w_r * np.clip(
                _norm_cdf((cedge_end + 60000.0) / 60000.0), 0.05, 0.95
            )
        else:
            ro = rn = so = sn = np.zeros(0)
            p_pos_vec = p["p_pos"]
        book_now = st["eq"] - st["cust_net"]
        rate = (book_now + p["prior_rate"] * W_P) / (iv + W_P)
        pnl_now = st["eq"]
        rem_gap = p["live_gap"] * (left / max(self.n_intervals, 1))
        bids_o = Go * _PTS_BGEOM
        bids_n = Gn * _PTS_BGEOM
        nb = len(bids_o)
        M = nb * nb
        k_o, k_n = self._pts_calib()
        acc = np.zeros((M, 3), dtype=float)
        cost_pos = np.zeros(M, dtype=float)
        order = np.argsort(cell)
        cell_s = cell[order]
        splits = np.flatnonzero(np.diff(cell_s)) + 1
        starts_c = np.r_[0, splits]
        ends_c = np.r_[splits, len(cell_s)]
        nt_s = nt[order]
        B_s = B[order]
        inv_nt_s = 1e4 / nt_s
        nt4_s = nt_s * 1e-4
        W_rhs = np.column_stack((np.ones(len(nt_s)), nt_s, B_s * nt4_s))
        ln_e4 = bids_n * 1e4
        for st_i, en_i in zip(starts_c, ends_c):
            ck = int(cell_s[st_i])
            ha = [0.0]
            hb = [0.0]
            hx = []
            Pk = P27[ck].tolist()
            Ek = E27[ck].tolist()
            for m in range(24):
                a = Pk[m]
                if a <= 0.0:
                    continue
                b = -a * Ek[m]
                if a == ha[-1]:
                    if b <= hb[-1]:
                        continue
                    ha.pop()
                    hb.pop()
                    if hx:
                        hx.pop()
                while len(ha) >= 2:
                    x_int = (hb[-1] - b) / (a - ha[-1])
                    if x_int <= hx[-1]:
                        ha.pop()
                        hb.pop()
                        hx.pop()
                    else:
                        break
                x_int = (hb[-1] - b) / (a - ha[-1])
                ha.append(a)
                hb.append(b)
                hx.append(x_int)
            if len(ha) == 1:
                continue
            ha_arr = np.array(ha, dtype=float)
            hae_arr = -np.array(hb, dtype=float)
            hx_arr = np.array(hx, dtype=float)
            base_13 = (
                B_s[st_i:en_i][None, :] + bids_o[:, None] * inv_nt_s[st_i:en_i][None, :]
            )
            s_mat = (base_13[:, None, :] + ln_e4[None, :, None]).reshape(M, en_i - st_i)
            idx = np.searchsorted(hx_arr, s_mat, side="left")
            acc += ha_arr[idx] @ W_rhs[st_i:en_i]
            cost_pos += hae_arr[idx] @ nt4_s[st_i:en_i]
        do = acc[:, 0] * (per * k_o)
        dn = acc[:, 1] * (per * k_n)
        cost = (cost_pos - acc[:, 2]) * (per * k_n)
        O_end = st["orders"] + do * left
        N_end = st["notional"] + dn * left
        pnl_end = pnl_now + (rate - cost) * left - rem_gap
        sig = max(p["sig"], 1e-9)
        pp = _norm_cdf(pnl_end / p["sig"])
        e_o = _leg_points_vec(O_end, ro, so, p_pos_vec, W_ORD)
        e_n = _leg_points_vec(N_end, rn, sn, p_pos_vec, W_NOT)
        e_p = _leg_points_vec(pnl_end, p["field"], sig, 1.0, W_PNL)
        v = pp * (e_o + e_n + e_p)
        bi = int(np.argmax(v))
        lo_best = float(bids_o[bi // nb])
        ln_best = float(bids_n[bi % nb])
        best = (
            float(v[bi]),
            lo_best,
            ln_best,
            (pp[bi], e_o[bi], e_n[bi], e_p[bi], O_end[bi], N_end[bi], pnl_end[bi]),
        )
        st["lam_o"], st["lam_n"] = best[1], best[2]
        self._pts_after(best)
        st["plans"] += 1
        if best[3] is not None:
            self.pt_log.append(
                (iv, best[1], best[2]) + tuple(round(float(x), 2) for x in best[3])
            )

    def _pts_calib(self):
        return 1.0, 1.0

    def _pts_after(self, best):
        return None

    def _dump(self):
        return None


K_CAL = 5.0


class DealerCal(_PtsDealer):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.pt_cal = []
        self.pt_pending = None

    def _pts_calib(self):
        st = self.s7_st
        if self.pt_pending is not None:
            po, pn, o0, n0 = self.pt_pending
            self.pt_cal.append((po, pn, st["orders"] - o0, st["notional"] - n0))
            self.pt_cal = self.pt_cal[-int(self.s7c["pace_n"]) :]
            self.pt_pending = None
        if not self.pt_cal:
            self.pt_k = (1.0, 1.0)
            return self.pt_k
        P = np.array(self.pt_cal, float)
        mo, mn = max(P[:, 0].mean(), 1e-9), max(P[:, 1].mean(), 1e-9)
        k_o = (P[:, 2].sum() + K_CAL * mo) / (P[:, 0].sum() + K_CAL * mo)
        k_n = (P[:, 3].sum() + K_CAL * mn) / (P[:, 1].sum() + K_CAL * mn)
        self.pt_k = (float(k_o), float(k_n))
        return self.pt_k

    def _pts_after(self, best):
        st = self.s7_st
        if best[3] is None:
            return
        iv = int(self.iv or 0)
        left = max(self.n_intervals - iv, 1)
        pp, e_o, e_n, e_p, O_end, N_end, pnl_end = best[3]
        po = (O_end - st["orders"]) / left
        pn = (N_end - st["notional"]) / left
        k_o, k_n = getattr(self, "pt_k", (1.0, 1.0))
        self.pt_pending = (
            po / max(k_o, 1e-9),
            pn / max(k_n, 1e-9),
            st["orders"],
            st["notional"],
        )
        if self.pt_log:
            self.pt_log[-1] = self.pt_log[-1] + (round(k_o, 3), round(k_n, 3))


WARM_CAP_S = 3.0
WARM_RFQS = 280


def _warm_market(iv, n_rfq):
    ids = [f"K{k:03d}" for k in range(1, 301)]
    spec = {
        "tick_size": 0.01,
        "lot_size": 1,
        "max_long": 25,
        "max_short": 25,
        "interval_max_long": 50,
        "interval_max_short": 50,
        "breach_penalty_per_unit": 1.0,
        "fee_per_unit": 0.0,
        "fee_rate": 0.0002,
        "liquidity": 10000.0,
        "impact_half_life": 8.0,
        "max_risk": 75,
        "max_risk_penalty_per_unit": 5.0,
    }
    prods = {
        p: dict(
            spec,
            product_id=p,
            initial_price=100.0,
            multiplier=1.0,
            tradable_against_exchange=True,
        )
        for p in ids
    }
    orders = [
        {
            "order_id": f"warm{iv}-{k}",
            "customer_id": f"W{k % 12:03d}",
            "product_id": ids[(k * 7) % 300],
            "side": "BUY" if k % 2 else "SELL",
            "quantity": float((2, 4, 10)[k % 3]),
            "expires_interval": iv,
        }
        for k in range(n_rfq)
    ]
    return {
        "type": "market",
        "interval_id": iv,
        "price_version": iv * 10,
        "prices": {p: 100.0 for p in ids},
        "interval_seconds": 5.0,
        "closes_at": 0.0,
        "closing": False,
        "events": [],
        "groups": [],
        "products": prods,
        "active_orders": orders,
        "round": {"NUM_INTERVALS": 400, "SETTLE_DELAY_INTERVALS": 1},
    }


class WarmMixin:
    _warming = False

    def _warm_up(self, kw):
        cls = type(self)
        if WarmMixin._warming:
            return
        t0 = time.perf_counter()
        self.warm_ms = None
        self.warm_steps = 0
        WarmMixin._warming = True
        try:
            w = cls(**kw)
            pf = {
                "type": "portfolio",
                "cash": 1e6,
                "positions": {},
                "exchange_trades": 0,
                "customer_trades": 0,
                "breach_count": 0,
                "halted": False,
                "fees_paid": 0.0,
                "penalties_paid": 0.0,
            }
            for iv in (1, 2):
                m = _warm_market(iv, WARM_RFQS)
                for step in ("on_market", "quote", "hedge"):
                    if time.perf_counter() - t0 > WARM_CAP_S:
                        break
                    try:
                        if step == "on_market":
                            w.on_market(m, pf)
                        elif step == "quote":
                            w.quote(m["active_orders"], m, pf)
                        else:
                            w.hedge(m, pf)
                        self.warm_steps += 1
                    except Exception:
                        pass
            del w
            gc.collect()
        except Exception:
            pass
        finally:
            WarmMixin._warming = False
            self.warm_ms = (time.perf_counter() - t0) * 1e3


class LimitExactMixin:
    def _limit_for(self, pid, side, qty, up, dn):
        i = self.idx[pid]
        sg = 1.0 if side == "BUY" else -1.0
        walk = (float(qty) + 1.0) * self._inv_2k_l[i]
        edge = float(up[i] if sg > 0.0 else dn[i])
        if edge < 0.0:
            edge = 0.0
        pub_i = float(self.pub[i])
        if self.limit_tol == 1.0 and self.limit_slack is None:
            lp = pub_i * math.exp(sg * (walk + edge))
            self._lp1 = lp
            return lp
        extra = self._cdelay() if self.limit_slack == "delay" else 0.0
        lp = pub_i * math.exp(sg * self.limit_tol * (walk + edge + extra))
        self._lp1 = pub_i * math.exp(sg * (walk + edge))
        return lp


class Dealer(LimitExactMixin, WarmMixin, GuardMixin, DeadlineMixin, DealerCal):
    def __init__(self, t_guard=T_GUARD, t_deadline=T_DEADLINE, warm=True, **kw):
        super().__init__(**kw)
        self._g_init(t_guard)
        self._dl_init(t_deadline)
        if warm:
            self._warm_up(dict(kw, t_guard=t_guard, t_deadline=t_deadline, warm=False))
