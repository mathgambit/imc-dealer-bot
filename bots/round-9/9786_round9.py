import bisect
import collections
import gc
import heapq
import json
import math
import operator
import os
import time

import numpy as np


def _SUMPROD(a, b):
    acc = 0.0
    for x, y in zip(a, b):
        acc += x * y
    return acc


HOST_SWITCH = True
HOST_CUT_SLOW = -1
HOST_CUT_FAST = 350
HOST_FIRST = 5
HOST_EVERY = 20
SAFE_SANITISE = True
SAFE_ROW_ISOLATE = True
SAFE_INSTALL_CHECK = True
SAFE_QUOTE_EXC_SCRUB = True
SAFE_LIMIT_EXC_DROP = True


def _safe_count(obj, key, n=1):
    try:
        s = obj.__dict__.get("safe")
        if s is not None:
            s[key] = s.get(key, 0) + n
    except Exception:
        pass


def _safe_staged_ok(st):
    try:
        vals = [st["cdf"], st["u0"], st["th_used"]] + list(st["T"].values())
        return all((bool(np.isfinite(np.asarray(v, dtype=float)).all()) for v in vals))
    except Exception:
        return False


def _safe_limit_drop(obj, res, fixv):
    _safe_count(obj, "limit_exc")
    keep = []
    try:
        if obj.c_fixA and fixv is not None:
            for t in res:
                i = obj.idx[t[0]]
                if fixv[i] != 0 and (fixv[i] > 0) == (t[1] == "BUY"):
                    keep.append((t[0], t[1], t[2]))
    except Exception:
        keep = []
    try:
        obj.capst["last_sent"] = [t[2] for t in keep]
        obj.capst["last_det"] = [(t[0], t[1], t[2], None) for t in keep]
    except Exception:
        pass
    obj.dec = None
    if not keep:
        obj.inflight = None
        obj.awaiting = None
    return keep


import math
import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"
import numpy as np

RULES = "T051,2*T006\nT052,3*T028\nT053,0.5*T005 + 1.5*T051 + 2*T052 + 1.5*T050\nT054,2*T053 + 2*T024\nT055,1.5*T002\nT056,1.5*T055 + T038 + T008 + 1.5*T054 + T002\nT057,0.5*T003 + 0.5*T036 + 1.5*T017 + 0.5*T033\nT058,2*T035\nT059,2*T001 + T028 + 0.25*T056\nT060,0.5*T048 + 2*T001 + 0.25*T022 + 2*T023\nT061,0.5*T052 + 1.5*T017 + 1.5*T057 + 0.25*T045\nT062,0.25*T015 + 2*T043 + 2*T014 + 2*T027 + 0.25*T059\nT063,1.5*T004\nT064,2*T061\nT065,0.25*T015 + T033\nT066,1.5*T055\nT067,2*T064 + 2*T036 + 1.5*T042 + 2*T055 + 0.25*T026\nT068,1.5*T023\nT069,0.5*T064 + T037 + 1.5*T029 + 0.25*T043\nT070,2*T048 + 0.5*T030\nT071,2*T023 + 0.25*T002\nT072,0.25*T029 + 0.5*T031 + 2*T064 + 0.25*T003 + 1.5*T034\nT073,0.5*T035 + 0.5*T008 + 2*T060 + 0.25*T045 + 0.25*T054\nT074,0.5*T026 + T069\nT075,0.25*T002 + 0.25*T045 + 1.5*T071 + T047 + 0.25*T020\nT076,3*T021\nT077,1.5*T020 + 2*T007 + 2*T061\nT078,T051 + 0.5*T018 + 2*T052\nT079,1.5*T041 + 1.5*T001 + 1.5*T037 + T011\nT080,T051 + 1.5*T027\nT081,2*T062 + 0.5*T074 + T028 + 0.25*T023\nT082,2*T048 + 0.25*T046 + 2*T063 + 1.5*T062\nT083,0.5*T071\nT084,1.5*T050 + T076 + 2*T009 + 2*T034 + T061\nT085,T029 + 0.25*T028\nT086,T039 + 1.5*T073 + T060\nT087,T006 + 2*T010\nT088,2*T081 + 0.5*T030 + T051 + 0.5*T007 + 2*T073\nT089,0.25*T002 + T027 + 0.25*T010\nT090,2*T037\nT091,1.5*T071\nT092,2*T039 + T050 + T006 + T057\nT093,1.5*T039 + 2*T073 + 2*T084 + 0.25*T064\nT094,0.5*T037\nT095,T010 + 1.5*T044 + 2*T035 + 2*T018\nT096,2*T034 + 1.5*T035 + 0.25*T021 + 0.5*T044\nT097,T005 + 0.5*T039 + 2*T095 + T065 + T009\nT098,T020 + T025 + T011\nT099,0.5*T015\nT100,0.25*T026 + T087\nT101,0.5*T071\nT102,0.25*T041 + T020 + 1.5*T002\nT103,1.5*T019 + 1.5*T085 + 0.5*T030 + 2*T002 + T029\nT104,0.25*T025 + 1.5*T044\nT105,0.5*T020 + 0.5*T009 + 1.5*T049 + 1.5*T014\nT106,T029 + 1.5*T022\nT107,0.5*T046 + T005 + 0.25*T028 + 2*T063 + 2*T019\nT108,2*T052\nT109,1.5*T035\nT110,3*T100\nT111,0.5*T031\nT112,T012 + 2*T040 + 0.5*T027 + T022 + 2*T032\nT113,2*T025\nT114,0.25*T035 + 2*T012 + 0.5*T003 + 2*T027 + 1.5*T049\nT115,2*T051 + 0.5*T068 + T028\nT116,3*T060\nT117,0.5*T058 + T033 + T007\nT118,0.5*T075\nT119,1.5*T012\nT120,0.5*T017\nT121,0.5*T113 + 1.5*T026 + 0.25*T096 + 0.25*T006\nT122,0.25*T062 + 1.5*T031\nT123,1.5*T065 + 0.5*T039 + T041 + 0.5*T022\nT124,T050 + 2*T030 + 1.5*T056 + 2*T027\nT125,1.5*T111 + 2*T011\nT126,0.25*T120 + T038 + 0.25*T108\nT127,1.5*T013 + 0.25*T032 + 0.5*T114\nT128,0.25*T031 + T067 + 0.25*T010 + 0.25*T032 + 0.5*T003\nT129,2*T002\nT130,1.5*T014\nT131,T040 + 2*T046 + T006 + 1.5*T052 + 0.5*T013\nT132,2*T020 + 0.25*T004 + T023\nT133,0.5*T103\nT134,T007 + 0.25*T010 + T001\nT135,2*T011\nT136,0.5*T064 + 2*T030\nT137,T039 + 0.25*T030 + 0.5*T042\nT138,1.5*T133 + 1.5*T066\nT139,0.25*T033 + 1.5*T024 + 1.5*T108\nT140,2*T023 + T122 + 1.5*T033 + 2*T008\nT141,3*T092\nT142,2*T051 + 0.25*T046 + T039 + 0.5*T009 + 2*T133\nT143,2*T018 + 0.5*T028 + 1.5*T024 + T039 + 0.25*T098\nT144,2*T005 + 2*T022\nT145,0.5*T129 + 1.5*T046\nT146,0.25*T018 + 0.5*T017 + 2*T010 + 0.25*T034 + 0.5*T040\nT147,1.5*T021 + T036 + 0.5*T033\nT148,T003 + 0.5*T042 + 0.25*T026 + T050 + 0.5*T045\nT149,3*T038\nT150,2*T043\nT151,1.5*T032 + 1.5*T014 + 1.5*T011\nT152,1.5*T008\nT153,T033 + T010 + 1.5*T132 + 0.25*T128 + 2*T119\nT154,1.5*T008 + 0.5*T017 + 0.5*T066 + 2*T051\nT155,1.5*T021 + T023 + 0.5*T013 + 2*T035 + 0.5*T006\nT156,2*T002 + 0.25*T023\nT157,T028 + 0.5*T020\nT158,1.5*T008 + T032\nT159,T102 + 2*T031\nT160,0.5*T039 + 0.25*T121 + 0.5*T010 + 1.5*T009\nT161,1.5*T049 + 0.25*T007 + 0.25*T002 + 1.5*T021\nT162,2*T001 + 2*T029 + 2*T140 + 1.5*T153 + 0.5*T006\nT163,2*T132 + 1.5*T024 + 1.5*T136 + 2*T121\nT164,3*T023\nT165,2*T006\nT166,T007 + 1.5*T046 + T019\nT167,2*T006 + T005\nT168,3*T044\nT169,3*T143\nT170,0.5*T072 + 0.5*T015 + 1.5*T123\nT171,1.5*T155\nT172,2*T035\nT173,2*T040 + 1.5*T004 + 0.25*T015\nT174,2*T042 + 0.5*T126 + T039\nT175,0.5*T111\nT176,0.25*T074 + 0.5*T013 + 2*T071\nT177,0.5*T009\nT178,2*T116 + 2*T049 + 0.25*T045\nT179,0.25*T019 + 0.25*T146 + 1.5*T042 + 1.5*T013 + 0.5*T097\nT180,0.25*T002 + 1.5*T160 + T001 + T019 + 0.25*T033\nT181,1.5*T006 + 0.5*T041\nT182,0.5*T179\nT183,T020 + 0.25*T085 + 0.25*T029 + T021 + 0.25*T169\nT184,1.5*T017 + 0.5*T152 + 0.5*T094 + 1.5*T006\nT185,1.5*T088 + 0.25*T018 + 1.5*T035 + 1.5*T049 + 2*T131\nT186,0.5*T008 + 0.5*T016\nT187,3*T031\nT188,1.5*T106 + 2*T142\nT189,1.5*T041 + T146 + 0.5*T038\nT190,0.5*T023\nT191,T006 + 2*T167 + 0.5*T125\nT192,0.5*T034\nT193,2*T005 + 1.5*T002 + 1.5*T009 + 0.5*T035 + 2*T012\nT194,2*T037 + 2*T028 + T010\nT195,0.25*T103 + 0.5*T010 + 0.25*T146 + 0.5*T002 + 0.25*T006\nT196,0.5*T020 + 2*T006 + 1.5*T021\nT197,2*T172 + 0.5*T057 + 1.5*T056 + 1.5*T006\nT198,3*T035\nT199,0.25*T173 + 1.5*T026\nT200,0.5*T020 + 1.5*T043 + 1.5*T041 + T194 + 2*T054\nT201,1.5*T124 + 1.5*T014 + T026 + 1.5*T045\nT202,0.25*T191 + 0.25*T091\nT203,T022 + 1.5*T054 + 1.5*T002\nT204,3*T119\nT205,0.25*T194 + T037 + 0.25*T011\nT206,0.5*T001\nT207,0.5*T010 + T034\nT208,2*T046 + 1.5*T033 + 2*T162 + T007 + 1.5*T035\nT209,3*T023\nT210,3*T034\nT211,0.5*T008\nT212,0.25*T038 + 2*T106 + 0.25*T084\nT213,1.5*T186 + T195\nT214,3*T014\nT215,0.5*T044\nT216,0.25*T020 + 0.5*T035 + 0.25*T033 + 0.5*T135\nT217,1.5*T042 + 2*T193\nT218,0.25*T026 + 0.25*T195 + 1.5*T033 + 2*T089\nT219,1.5*T042 + 1.5*T025\nT220,1.5*T044 + 1.5*T034 + 0.5*T001\nT221,0.5*T022 + 0.25*T175\nT222,1.5*T134 + T050 + 2*T128\nT223,2*T098\nT224,0.5*T049\nT225,0.5*T005\nT226,0.5*T027\nT227,0.25*T002 + 1.5*T026\nT228,0.25*T003 + 0.5*T042 + 0.25*T005 + 0.5*T092\nT229,0.5*T006 + 0.25*T020 + 0.25*T034 + 0.25*T153 + 2*T050\nT230,0.5*T026 + 0.25*T018 + 0.5*T071 + 0.25*T019 + 0.5*T002\nT231,2*T203\nT232,0.5*T003 + 0.5*T147 + 0.5*T001 + 1.5*T124 + T196\nT233,0.5*T015\nT234,2*T226\nT235,T021 + 2*T015 + 0.25*T045 + 2*T020\nT236,0.5*T006 + 0.25*T043 + 2*T035 + 2*T009 + T187\nT237,0.5*T028\nT238,2*T029 + 0.25*T049 + T017\nT239,0.25*T232 + 1.5*T027 + T025 + 0.5*T011\nT240,2*T091\nT241,2*T030 + 1.5*T237 + 0.5*T025 + 1.5*T041\nT242,T219 + 1.5*T038 + 2*T071 + T127\nT243,1.5*T005 + 1.5*T123 + 0.5*T033 + T041\nT244,2*T005\nT245,0.5*T042 + 1.5*T185 + T077 + 2*T026\nT246,2*T218 + 0.5*T030\nT247,0.5*T034\nT248,3*T002\nT249,0.25*T025 + 0.5*T243 + 0.25*T021 + 0.5*T019\nT250,0.5*T196 + 1.5*T032\nT251,0.25*T095 + 1.5*T142 + 0.25*T032 + 2*T024\nT252,2*T029 + T001 + 2*T012\nT253,0.25*T041 + 1.5*T194 + 0.5*T024 + 2*T015 + 1.5*T169\nT254,3*T028\nT255,2*T176 + 1.5*T019\nT256,0.25*T027 + 0.5*T045 + 0.25*T048 + 0.5*T023\nT257,1.5*T121\nT258,T030 + 0.5*T070\nT259,1.5*T159\nT260,T044 + 1.5*T036 + 2*T037 + 0.25*T007\nT261,T183 + 0.5*T030 + 1.5*T014 + 1.5*T010 + 2*T017\nT262,3*T016\nT263,T235 + T007\nT264,2*T033 + 1.5*T016\nT265,T129 + T023\nT266,1.5*T011 + 0.25*T029 + T018 + 2*T033 + 0.25*T028\nT267,3*T154\nT268,1.5*T038 + 2*T035\nT269,0.5*T015 + 0.25*T045 + 2*T162 + T035\nT270,0.5*T044\nT271,3*T018\nT272,2*T027\nT273,2*T022 + 2*T012 + 2*T031 + T045\nT274,3*T037\nT275,T205 + 1.5*T067 + 2*T125\nT276,2*T038 + T032 + T016\nT277,2*T045\nT278,2*T020 + 2*T047 + 0.25*T011 + 0.25*T049 + T004\nT279,T025 + T268\nT280,1.5*T035\nT281,1.5*T063\nT282,2*T020 + 2*T022 + 0.5*T031 + 1.5*T003\nT283,1.5*T003 + 1.5*T011 + 0.25*T045\nT284,2*T035\nT285,2*T226\nT286,2*T047 + 1.5*T015 + 0.5*T023 + 0.5*T085\nT287,2*T047 + 0.5*T060\nT288,0.25*T021 + 2*T003 + 2*T027 + T050\nT289,T037 + 1.5*T002 + T003 + T040\nT290,0.5*T030 + 1.5*T244 + T048 + 2*T038\nT291,T090 + 0.5*T023 + 0.5*T015 + T259 + 0.25*T006\nT292,2*T044 + 2*T104 + T222 + 0.5*T049 + 1.5*T242\nT293,T021 + 1.5*T014 + 2*T029 + 0.25*T041\nT294,T030 + 2*T036\nT295,2*T044 + T057 + 2*T020 + 0.5*T041 + T046\nT296,0.5*T049 + 0.5*T006\nT297,1.5*T290\nT298,0.5*T005 + T014 + 2*T049 + 2*T050 + 1.5*T021\nT299,0.25*T142 + 0.25*T078 + T028 + 0.25*T001 + 2*T044\nT300,0.25*T215 + 0.25*T098 + T209"
ROOT_SIGMA = (
    0.0030357865537616437,
    0.002561444904736387,
    0.002719558787744806,
    0.004711793713650885,
    0.002561444904736387,
    0.00417420651142226,
    0.00208710325571113,
    0.0030041637771599603,
    0.004142583734820577,
    0.002023857702507763,
    0.0035417509793885847,
    0.002276839915321233,
    0.0026563132345414383,
    0.0038263559688037387,
    0.002719558787744806,
    0.0026563132345414383,
    0.0033836370963801657,
    0.002308462691922917,
    0.002276839915321233,
    0.002877672670753225,
    0.0026246904579397545,
    0.001960612149304395,
    0.0030357865537616437,
    0.0026563132345414383,
    0.0033203915431767985,
    0.0032887687665751142,
    0.002846049894151541,
    0.0023400854685246006,
    0.0034785054261852167,
    0.0020554804791094463,
    0.003067409330363328,
    0.004142583734820577,
    0.004616925383845834,
    0.0027828043409481736,
    0.0038263559688037387,
    0.0026879360111431226,
    0.002877672670753225,
    0.003573373755990268,
    0.002561444904736387,
    0.0040160926284138415,
    0.003510128202786901,
    0.001960612149304395,
    0.004269074841227312,
    0.003984469851812158,
    0.003067409330363328,
    0.003573373755990268,
    0.003731487638998687,
    0.0022135943621178654,
    0.0026563132345414383,
    0.0026563132345414383,
)
ACCURACY = {
    "CC8V": 0.541,
    "DO1T": 0.5,
    "FF1G": 0.5,
    "GB1O": 0.451,
    "KW2X": 0.5,
    "LZ1V": 0.5,
    "MP8M": 0.447,
    "OA1C": 0.5,
    "PB8O": 0.5,
    "RF9R": 0.45,
    "VR9J": 0.542,
    "ZM0R": 0.557,
}
HORIZON = 50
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
        (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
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
    vals, wts, cnt = ([], [], [])
    for yi, wi in zip(y, w):
        vals.append(float(yi))
        wts.append(float(wi))
        cnt.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            wt = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wt
            c = cnt[-2] + cnt[-1]
            del vals[-1], wts[-1], cnt[-1]
            vals[-1], wts[-1], cnt[-1] = (v, wt, c)
    return np.repeat(vals, cnt)


class _BaseDealer:
    def __init__(
        self,
        risk_bp=4.0,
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
        known = {f"T{i:03d}": s for i, s in enumerate(ROOT_SIGMA, 1)}
        med = float(np.median(ROOT_SIGMA))
        self.s2 = np.array([known.get(p, med) for p in roots]) ** 2
        g = lambda key, default: np.array(
            [float(products[p].get(key) or default) for p in ids]
        )
        self.k = g("liquidity", 1000000000.0)
        self.hl = np.maximum(g("impact_half_life", 10.0), 0.5)
        self.fee = g("fee_rate", 0.0002)
        self.tick = g("tick_size", 0.01)
        self.imax_l, self.imax_s = (
            g("interval_max_long", 1000000000.0),
            g("interval_max_short", 1000000000.0),
        )
        self.smax_l, self.smax_s = (
            g("max_long", 1000000000.0),
            g("max_short", 1000000000.0),
        )
        self.mrisk = g("max_risk", 1000000000.0)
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
            self.g_int[gi] = float(grp.get("interval_limit") or 1000000000.0)
            self.g_ses[gi] = float(grp.get("limit") or 1000000000.0)
            self.g_risk[gi] = float(grp.get("max_risk") or 1000000000.0)
        self.gross = any((grp.get("measure") == "gross" for grp in groups))
        self.in_group = np.array([bool(x) for x in self.g_of])
        self.is_formula = np.ones(n, dtype=bool)
        self.is_formula[self.ridx] = False
        self.var_g = np.where(self.is_formula, 5.177977468155035e-09, 0.0)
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
            tuple(((gi, float(self.G[gi, i])) for gi in self.g_of[i])) for i in range(n)
        ]
        self._c_nz = [tuple((int(j) for j in np.nonzero(C[i])[0])) for i in range(n)]
        self._c_mask = [sum((1 << j for j in js)) for js in self._c_nz]
        self._inv_s2 = 1.0 / np.maximum(self.s2, 1e-12)
        self._inv_k = 1.0 / self.k
        self._inv_2k_l = (0.5 / self.k).tolist()
        self._inv_k_cap = 1.0 / np.maximum(self.k, 1.0)
        self._decay_m1 = self.decay - 1.0
        self._ig_ids = operator.itemgetter(*ids) if n > 1 else None
        nz_r, nz_c = np.nonzero(C)
        self._e_nz_r = np.ascontiguousarray(nz_r, dtype=np.intp)
        self._e_nz_c = np.ascontiguousarray(nz_c, dtype=np.intp)
        _ig = operator.itemgetter
        meta, off = ([], 0)
        for js, rmask in zip(self._c_nz, self._c_mask):
            kk = len(js)
            meta.append((kk, rmask, js, off, off + kk, _ig(*js) if kk > 5 else None))
            off += kk
        self._e_nz_meta = meta
        is_s = np.array([len(js) == 1 for js in self._c_nz], dtype=bool)
        self._s_rows = np.flatnonzero(is_s)
        self._s_roots = np.array(
            [self._c_nz[i][0] for i in self._s_rows], dtype=np.intp
        )
        self._m_rows = np.flatnonzero(~is_s)
        self._var_g_r = np.ascontiguousarray(self.var_g[self.ridx])
        self._var_g_f = np.ascontiguousarray(self.var_g[self.is_formula])
        self._s2_p_vg_r = np.ascontiguousarray(self.s2 + self.var_g[self.ridx])
        ml, il, st_g, ne_g, pos = ([], [], [], [], 0)
        for gi in range(len(groups)):
            mi = np.nonzero(self.G[gi] > 0.0)[0]
            if mi.size:
                st_g.append(pos)
                ne_g.append(gi)
                ml.append(mi)
                il.append(1.0 / self.G[gi, mi])
                pos += mi.size
        self._g_mem_flat = np.concatenate(ml) if ml else np.empty(0, dtype=np.intp)
        self._g_invw_flat = np.concatenate(il) if il else np.empty(0, dtype=float)
        self._g_starts = np.array(st_g, dtype=np.intp)
        self._g_nonempty = np.array(ne_g, dtype=np.intp)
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
        x0, r, c = (np.array(self.x0), np.array(self.right), np.array(self.count))
        xh = (r + self.prior_n * x0) / (c + self.prior_n)
        if SAFE_INSTALL_CHECK and (not np.isfinite(xh).all()):
            xh = np.where(np.isfinite(xh), xh, x0)
            _safe_count(self, "inst_acc")
        return xh

    def _observe(self, market, boundary):
        prices = market["prices"]
        pub = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.ids])
        if SAFE_INSTALL_CHECK and (not np.isfinite(pub).all()):
            pub = np.where(np.isfinite(pub), pub, 0.0)
            _safe_count(self, "price_nonfinite")
        if self.pub is None:
            self.pub = np.where(pub > 0, pub, 1.0)
            self._levels()
            return
        pub = np.where(pub > 0, pub, self.pub)
        if not boundary and np.array_equal(pub, self.pub):
            return
        I_prev = self.I.copy() if SAFE_INSTALL_CHECK else None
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
                Aw = self.E[keep] * w[keep, None]
                bw = y[keep] * w[keep]
                if SAFE_INSTALL_CHECK and (
                    not (np.isfinite(Aw).all() and np.isfinite(bw).all())
                ):
                    x = np.zeros(len(self.ridx))
                    res = y - self.E @ x
                    _safe_count(self, "fit_nonfinite")
                    break
                try:
                    x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
                except np.linalg.LinAlgError:
                    if not SAFE_INSTALL_CHECK:
                        raise
                    x = np.zeros(len(self.ridx))
                    res = y - self.E @ x
                    _safe_count(self, "fit_linalg")
                    break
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
        if I_prev is not None and (not np.isfinite(self.I).all()):
            self.I = np.where(np.isfinite(self.I), self.I, I_prev)
            _safe_count(self, "inst_I")
        self.pub = pub
        self._levels(clock_step=clock)

    def _levels(self, clock_step=False):
        self.fair = self.pub * np.exp(-self.I)
        self.r = self.fair[self.ridx]
        self.V = self.C @ self.r
        if clock_step:
            f = self.is_formula
            z = np.log(np.maximum(self.pub[f], 1e-09) / np.maximum(self.V[f], 1e-09))
            shrink = 4e-08 / (4e-08 + (0.2 * self.I[f]) ** 2)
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
            mean = max(float(e.get("mean_abs_pct") or 1.0) / 100.0, 0.0001)
            prior = min(1.0 / (last - self.iv + 1), 0.15)
            s = math.sqrt(self.s2[j])
            if abs(x) < 2.5 * s:
                continue
            ax = max(abs(x), 1e-06)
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
        V = np.maximum(self.V, 1e-09)
        E = self.C * self.r[None, :] / V[:, None]
        self.E = E
        E2 = E * E
        self.E2 = E2
        var = E2 @ self.s2
        self.varY = np.maximum(var, 1e-12)
        self.sdY = np.sqrt(self.varY)
        self.B = E * self.s2[None, :] / self.varY[:, None]
        cap = np.maximum(self.imax_l[self.ridx], 1.0)
        lam = self.risk_bp * 0.0001 / (cap * self.r)
        self.lam = lam
        self.quad = E2 @ lam
        nz_r, nz_c = (self._e_nz_r, self._e_nz_c)
        e_nz = E[nz_r, nz_c]
        le_nz = e_nz * lam[nz_c]
        en_l, ln_l = (e_nz.tolist(), le_nz.tolist())
        e_rows = []
        is_se = np.zeros(len(V), dtype=bool)
        sr_e = np.full(len(V), -1, dtype=np.intp)
        for i, (kk, rmask, js, o0, o1, gt) in enumerate(self._e_nz_meta):
            if kk == 1 and abs(en_l[o0] - 1.0) < 1e-15:
                j0 = js[0]
                is_se[i] = True
                sr_e[i] = j0
                e_rows.append((1, rmask, (j0, ln_l[o0])))
            elif kk == 2:
                e_rows.append(
                    (
                        2,
                        rmask,
                        (js[0], en_l[o0], ln_l[o0], js[1], en_l[o0 + 1], ln_l[o0 + 1]),
                    )
                )
            elif kk == 3:
                e_rows.append(
                    (
                        3,
                        rmask,
                        (
                            js[0],
                            en_l[o0],
                            ln_l[o0],
                            js[1],
                            en_l[o0 + 1],
                            ln_l[o0 + 1],
                            js[2],
                            en_l[o0 + 2],
                            ln_l[o0 + 2],
                        ),
                    )
                )
            elif kk == 4:
                e_rows.append(
                    (
                        4,
                        rmask,
                        (
                            js[0],
                            en_l[o0],
                            ln_l[o0],
                            js[1],
                            en_l[o0 + 1],
                            ln_l[o0 + 1],
                            js[2],
                            en_l[o0 + 2],
                            ln_l[o0 + 2],
                            js[3],
                            en_l[o0 + 3],
                            ln_l[o0 + 3],
                        ),
                    )
                )
            elif kk == 5:
                e_rows.append(
                    (
                        5,
                        rmask,
                        (
                            js[0],
                            en_l[o0],
                            ln_l[o0],
                            js[1],
                            en_l[o0 + 1],
                            ln_l[o0 + 1],
                            js[2],
                            en_l[o0 + 2],
                            ln_l[o0 + 2],
                            js[3],
                            en_l[o0 + 3],
                            ln_l[o0 + 3],
                            js[4],
                            en_l[o0 + 4],
                            ln_l[o0 + 4],
                        ),
                    )
                )
            else:
                e_rows.append(
                    (0, rmask, (gt, tuple(en_l[o0:o1]), tuple(zip(js, ln_l[o0:o1]))))
                )
        self._e_rows = e_rows
        self._is_single_e = is_se
        self._single_root_e = sr_e
        self._ET = np.ascontiguousarray(E.T)
        self._E_f = np.ascontiguousarray(E[self.is_formula])
        self._E2_f = np.ascontiguousarray(E2[self.is_formula])
        self._Em = np.ascontiguousarray(E[self._m_rows])
        self._EmT = np.ascontiguousarray(self._Em.T)

    def _new_interval(self, market):
        iv = int(market.get("interval_id") or 0)
        if market.get("closing") and iv == self.iv:
            self.clock, self.u = (iv * TICKS, 0)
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
        self.iv, self.u = (iv, 0)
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
        p, sgn, c = ([], [], [])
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
            p, sgn, x, v0, t0 = (p[k], sgn[k], x[k], v0[k], t0[k])
        now = self.clock + self.u
        tau = HORIZON - (now - t0)
        k = tau > 0
        if not k.any():
            return m
        p, sgn, x, v0, tau = (p[k], sgn[k], x[k], v0[k], tau[k])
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
            np.all((blk >= 0) & (blk <= 3) & (np.abs(dtau - blk * TICKS) < 1e-09))
        )
        if fast_blk:
            contig = m_len <= 1 or bool(np.all(blk[:-1] <= blk[1:]))
            if contig:
                b0, b1, b2, b3 = np.searchsorted(blk, [0, 1, 2, 3])
                p0, p1, p2, p3 = (p[b0:b1], p[b1:b2], p[b2:b3], p[b3:m_len])
            else:
                m0, m1, m2, m3 = (blk == 0, blk == 1, blk == 2, blk == 3)
                p0, p1, p2, p3 = (p[m0], p[m1], p[m2], p[m3])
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
                            ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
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
                S_tau[0], S_tau[1], S_tau[2], S_tau[3] = (st0, st1, st2, st3)
                S_nu[0], S_nu[1], S_nu[2], S_nu[3] = (sn0, sn1, sn2, sn3)
                prec = prec0 + S_tau @ E2
                eta = S_nu @ E
        else:
            W = np.clip((tau[:, None] - starts[None, :]) / h[None, :], 0.0, 1.0)
            W2 = W * W
            W0_, W1_, W2_, W3_ = (W[:, 0], W[:, 1], W[:, 2], W[:, 3])
            W20, W21, W22, W23 = (W2[:, 0], W2[:, 1], W2[:, 2], W2[:, 3])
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
                            ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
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
        return (cap_l, cap_s, gcap)

    def _breaches(self, portfolio):
        return int(portfolio.get("breach_count", portfolio.get("breaches", 0)) or 0)

    def _bounds(self, q):
        if self.inflight is None:
            return (q, q)
        p = q + self.inflight[0]
        return (np.maximum(q, p), np.minimum(q, p))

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
        z_pub[f] = np.log(np.maximum(self.pub[f], 1e-09) / np.maximum(v_pub[f], 1e-09))
        res = np.where(
            f & (self.I * z_pub > 0.0),
            np.sign(self.I) * np.minimum(np.abs(self.I), np.abs(z_pub)),
            0.0,
        )
        self._i_arb_cache = res
        return res

    def _alpha_trades(self, q, m, cap_l, cap_s, gcap, guard, dm=None):
        n_prod = len(q)
        X = q * self.V @ self.E
        g = m - self.lam * X
        race = self.race_bp * 0.0001 if self.lagging else 0.0
        fee_base = self.fee + race
        fee_ent = (
            self.fee * (1.0 + (0.0 if self.closing_now else self.exit_frac)) + race
        )
        qv = self.quad * self.V
        slope = self._inv_k + qv
        i_arb = self._impact_arb()
        f_arb = 0.0 if self.lagging else max(self.fade, 0.6)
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
            np.abs(mu0_all) + np.abs(self.gap) + f_arb * np.abs(i_arb) > 0.5 * fee_base
        )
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
            _sp = _SUMPROD
            for _ in range(5):
                dirty_now = 0
                dirty_any = dirty_prev
                for i in cand_l:
                    kind, rmask, data = e_rows[i]
                    if not rmask & dirty_any:
                        continue
                    if kind == 1:
                        mu_i = g_l[data[0]]
                    elif kind == 0:
                        mu_i = _sp(data[1], data[0](g_l))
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
                            for j, le in data[2]:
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
            keep_n, order = (0.0, np.argsort(-np.where(n != 0, score, -np.inf)))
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
                s = sum((quotes[k][0] for k in range(n) if mask >> k & 1))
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
            if (
                not self.fast
                or market.get("closing")
                or (self.lagging and (not FIRST_STRIKE))
            ):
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
            X = q * self.V @ self.E
            g = m - self.lam * X
            gp = self.E @ g
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(bool(market.get("closing")))
            ghi = self.G @ hi if len(self.g_int) else None
            glo = self.G @ lo if len(self.g_int) else None
            xhat = self._accuracy()
            oid, ii, dq, cl = ([], [], [], [])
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
            price = fair[:, None] * (1.0 + a[:, None] * EGRID[None, :] * 0.0001)
            value = (
                a[:, None] * (price - res[:, None]) * qty[:, None]
                + self.order_value
                + self.notional_bps * 0.0001 * (fair * qty)[:, None]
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
                o, i, d = (oid[k], ii[k], dq[k])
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
                        if (
                            d > 0
                            and ghi[gi] + gup[gi] + w * d > gcap[gi]
                            or (d < 0 and glo[gi] - gdn[gi] + w * d < -gcap[gi])
                        ):
                            ok = False
                            break
                if ok and guard:
                    gq = self.G @ q
                    ok = abs(q[i] + d) < abs(q[i]) and all(
                        (
                            abs(gq[gi] + self.G[gi, i] * d) < abs(gq[gi])
                            for gi in self.g_of[i]
                        )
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
                    math.floor(px[k] / t + 1e-09) * t
                    if d > 0
                    else math.ceil(px[k] / t - 1e-09) * t
                )
                if p <= 0:
                    out[o] = None
                    continue
                out[o] = round(p, 10)
                lq.append((int(i), float(d), int(j[k]), int(cl[k])))
            self.pend_up, self.pend_dn = (up, dn)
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


import json
import math
import os

import numpy as np


class _FixDealer(_BaseDealer):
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
            if self.pub_clk is not None and (not first):
                self.clk_move = np.log(self.pub / self.pub_clk)
            self.pub_clk = self.pub.copy()
            self.own_clk = np.zeros(len(self.pub))

    def _cdelay(self):
        if not self.f_delay or self.cd_den <= 0:
            return 0.0
        c = self.cd_num / self.cd_den
        if SAFE_INSTALL_CHECK:
            return c if c >= 0.0 else 0.0
        return max(c, 0.0)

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
        d, self.dec = (self.dec, None)
        if d is None:
            return
        et = int(portfolio.get("exchange_trades") or 0)
        ct = int(portfolio.get("customer_trades") or 0)
        pens = float(portfolio.get("penalties_paid") or 0.0)
        if et - d["et"] != d["nf"] or ct != d["ct"] or pens != d["pens"]:
            self.st["dec_skipped"] += 1
            return
        paid = (
            d["cash"]
            - float(portfolio.get("cash") or 0.0)
            - (float(portfolio.get("fees_paid") or 0.0) - d["fees"])
        )
        n, p = (d["n"], d["pub"])
        a = np.abs(n)
        walk = float(np.sum(a * p * (a + 1.0) / (2.0 * self.k)))
        drift = paid - float(np.sum(n * p)) - walk
        den_add = float(np.sum(a * p))
        if SAFE_INSTALL_CHECK and (
            not (math.isfinite(drift) and math.isfinite(den_add))
        ):
            _safe_count(self, "inst_cd")
            return
        self.cd_num += drift
        self.cd_den += den_add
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
            if (
                not self.fast
                or market.get("closing")
                or (self.lagging and (not FIRST_STRIKE))
            ):
                return None
            guard = self._breaches(portfolio) >= self.breach_guard
            cap_l, cap_s, gcap = self._caps(False)
            if self.inflight is not None or (OPEN_INFLIGHT_SIZE and _of_list(self)):
                if not OPEN_INFLIGHT_SIZE:
                    return None
                return _of_open(self, portfolio, q, sent, cap_l, cap_s, gcap, guard)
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


import math
import os

import numpy as np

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


class _CoreDealer(_FixDealer):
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
        self.c_gn, self.c_cadence, self.c_live = (gn_backstop, cadence, live_order)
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
        self.c_fixA, self.c_fixB = (fix_nolimit, reject_hold)
        self.c_fixC, self.act_cap_iv = (one_per_version, act_cap_iv)
        self.guard_mode, self.guard_m, self.guard_n = (guard_mode, guard_m, guard_n)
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
            and (iv == self.iv)
            and (iv > 0)
            and (not market.get("closing"))
        ):
            self._observe(market, boundary=False)
            return
        return super()._new_interval(market)

    def quote(self, orders, market, portfolio):
        out = super().quote(orders, market, portfolio)
        if self.conc_cap_bp and out:
            try:
                cap = self.conc_cap_bp * 0.0001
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
                        floor = math.ceil(pub * (1 - cap) / t - 1e-09) * t
                        if px < floor:
                            out[o] = round(floor, 10)
                    else:
                        ceil_ = math.floor(pub * (1 + cap) / t + 1e-09) * t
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
                        (
                            ls[int(i)]
                            for i, c in errs.items()
                            if c == "LIMIT" and int(i) < len(ls)
                        )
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
                and (ack.get("status") != "rejected")
            ):
                ok_idx = [i for i in range(len(det)) if str(i) not in errs]
                for i, ex in zip(ok_idx, exs):
                    pid, sd, qty, lp1 = det[i]
                    px = float(ex.get("price", 0.0))
                    if lp1 is not None and (px > lp1 if sd == "BUY" else px < lp1):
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
                self.dec = None if errs or ack.get("status") == "rejected" else self.dec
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
        frac = (
            1.0 if _hs_on(self, SLICE_FULL) else np.where(q * want < 0, 0.9, 0.7)
        ) * scale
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
            is_red = q * sl < 0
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
        if self.c_gn and self.iv >= self.gn_start and (self.gn_ratio >= self.gn_thresh):
            grow = (sl != 0) & (np.abs(q + sl) > np.abs(q))
            if grow.any():
                self.ack_stats["gn_binds"] = self.ack_stats.get("gn_binds", 0) + 1
                self.capst["gn_cells_cut"] += int(grow.sum())
                if self.capst["gn_first_iv"] is None:
                    self.capst["gn_first_iv"] = int(self.iv)
                sl = np.where(grow, 0.0, sl)
                asl = np.abs(sl)
        tot = float(asl.sum())
        if (
            self.action_cap
            and (not _hs_on(self, ACTION_CAP_OFF))
            and (tot > self.action_cap)
        ):
            try:
                edge = np.where(sl > 0, up, dn)
                vpl = self.V * (edge - 0.5 * asl * slope)
                is_red = q * sl < 0
                vpl = np.where(is_red, vpl + 0.5 * self.V * self.fee, vpl)
                keep = np.zeros(len(sl))
                room = float(self.action_cap)
                for i in sorted(np.nonzero(sl)[0], key=lambda i: -vpl[i]):
                    if room <= 0:
                        break
                    if vpl[i] <= 0 and (not is_red[i]):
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
                    bad_g = np.nonzero((over_up > 1e-09) | (over_dn > 1e-09))[0]
                    if not len(bad_g):
                        break
                    for gi in bad_g:
                        sgn = 1.0 if over_up[gi] > 1e-09 else -1.0
                        excess = over_up[gi] if sgn > 0 else over_dn[gi]
                        for i in sorted(
                            np.nonzero((np.sign(sl) == sgn) & (self.G[gi] > 0))[0],
                            key=lambda i: -abs(self.G[gi, i] * sl[i]),
                        ):
                            if excess <= 1e-09:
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
        lp = math.floor(lp / t + 1e-09) * t if sg > 0 else math.ceil(lp / t - 1e-09) * t
        return round(lp, 10)

    def _send_blocked(self, market):
        iv = int(market.get("interval_id") or 0)
        if self.acts_iv_iv != iv:
            self.acts_iv_iv, self.acts_iv = (iv, 0)
        pv = market.get("price_version")
        if self.c_fixC and pv is not None and (pv == self.last_send_pv):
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
            and (self.reject_clk == self.clk_seq)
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
        fixv = None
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
            out, det = ([], [])
            for p, sd, x in res:
                i = self.idx[p]
                if (
                    self.c_fixA
                    and fixv is not None
                    and (fixv[i] != 0)
                    and ((fixv[i] > 0) == (sd == "BUY"))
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
            if not SAFE_LIMIT_EXC_DROP:
                return res
            return _safe_limit_drop(self, res, fixv)

    def _edges_now(self, m):
        q = getattr(self, "_q_last", np.zeros(len(self.pub)))
        X = q * self.V @ self.E
        mu = self.E @ (m - self.lam * X)
        cd = self._cdelay()
        fee_b = self.fee + cd
        fee_e = self.fee * (1.0 + (0.0 if self.closing_now else self.exit_frac)) + cd
        fee_up = np.where(q < 0, fee_b, fee_e)
        fee_dn = np.where(q > 0, fee_b, fee_e)
        slope = self._inv_k + self.quad * self.V
        i_arb = self._impact_arb()
        f_arb = 0.0 if self.lagging else max(self.fade, 0.6)
        cu = np.maximum(self.I, 0.0) + f_arb * np.minimum(i_arb, 0.0)
        cd_i = np.maximum(-self.I, 0.0) + f_arb * np.minimum(-i_arb, 0.0)
        up = mu - fee_up - cu - self.gap
        dn = -mu - fee_dn - cd_i + self.gap
        return (up, dn, slope)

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
                if SAFE_LIMIT_EXC_DROP:
                    _safe_count(self, "limit_exc")
                    self.inflight = self.awaiting = self.dec = None
                    out = None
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
                        and (pnl < -self.guard_m)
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
                elif self.c_guard and self.iv >= self.guard_iv and (pnl < 0):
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
            return abs(q0 + d) <= abs(q0) + 1e-09

        out, dropped, kept = ([], 0, 0)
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
        if self._dl_late() and (not bool(getattr(self, "closing_now", False))):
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
HOST_FIELD = True
PNL_FIELD_FAST = [
    135000,
    120000,
    101938,
    97195,
    90135,
    82976,
    77170,
    68194,
    68148,
    65122,
    63065,
    62053,
    56703,
    54097,
    47519,
    35885,
    34355,
    29744,
]
PNL_FIELD_SLOW = [
    80000,
    70000,
    47299,
    41733,
    33106,
    32635,
    31413,
    30741,
    14085,
    12272,
    10313,
    10285,
    9282,
    7528,
]


def _hf_field(self, p):
    if not HOST_FIELD:
        return p["field"]
    if HOST_SWITCH and self.__dict__.get("_hs_slow") is True:
        return p.get("field_slow", p["field"])
    return p.get("field_fast", p["field"])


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
            st, c = (self.s7_st, self.s7c)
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
            st["gate"] = (
                st["eq"] + max(book, 0.0) * left / max(iv, 1) < c["m_bot"] or iv < 1
            )
            if iv < c["start"]:
                best_o = best_n = 0.0
                for lab, (o, n, edge) in self.s7_riv.items():
                    if book > 0 and edge / book <= -1.0:
                        continue
                    best_o, best_n = (max(best_o, o), max(best_n, n))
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
            st, c = (self.s7_st, self.s7c)
            st["lam_o"] = st["lam_n"] = 0.0
            rows = [x for r in self.s7_sample for x in r]
            if not rows or proj_book <= 0 or left <= 0 or (len(self.s7_hist) < 2):
                return
            cell = np.array([r[0] for r in rows])
            nt = np.array([r[1] for r in rows])
            B = np.array([r[2] for r in rows])
            per = 1.0 / len(self.s7_sample)
            gr = np.array([self._s7_gr_bp(k) for k in range(27)])[cell]
            Go = float(np.median(gr * nt * 0.0001))
            Gn = float(np.median(gr)) * 0.0001
            mult = np.geomspace(0.1, 3.0, 24)
            E = np.maximum(gr, 1.0)[:, None] * mult[None, :]
            P = np.stack([self._s7_pwin(k, E[j]) for j, k in enumerate(cell)])
            margin = (B[:, None] - E) * nt[:, None] * 0.0001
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
            pts = lambda x, tot, sd: (
                c["w_leg"] * ((NT - float(_phi((tot - x) / sd).sum())) / NT) ** 2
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
            st, c = (self.s7_st, self.s7c)
            if c["bonus_mode"] == "budget":
                return np.full(len(cells), max(float(self.order_value), 0.0))
            if st["gate"]:
                return np.zeros(len(cells))
            if int(self.iv or 0) >= c["start"]:
                return st["lam_o"] + st["lam_n"] * nt
            gr = np.array([self._s7_gr_bp(k) for k in cells]) * nt * 0.0001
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
            if self.s7 and self.ready and (self.iv != iv0):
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
                    if SAFE_INSTALL_CHECK and (not math.isfinite(eq)):
                        _safe_count(self, "inst_eq")
                        return out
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
            X = q * self.V @ self.E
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
            oid, ii, dq, cl = ([], [], [], [])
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
            res = np.where(cap_l[ii_a] - hi[ii_a] >= qty_a, np.minimum(res, pa), res)
            res = np.where(cap_s[ii_a] + lo[ii_a] >= qty_a, np.maximum(res, pb), res)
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
            B = a * (fair - res) / fair * 10000.0
            bonus = self._s7_bonus(cells, qty_a, nt)
            EG = self.s7_EG
            price = fair[:, None] * (1.0 + a[:, None] * EG[None, :] * 0.0001)
            tk = self.tick[ii_a][:, None]
            a2 = a[:, None]
            price = a2 * np.ceil(a2 * (price / tk) - 1e-09) * tk
            conc_r = -a2 * (price - fair[:, None]) / fair[:, None] * 10000.0
            ed = self.s7_edges
            cr = np.clip(conc_r, ed[0], ed[-1])
            kb = np.searchsorted(ed, cr, side="right") - 1
            np.clip(kb, 0, len(ed) - 2, out=kb)
            cdf_s = self.s7_cdf
            fl = cdf_s.ravel()
            base = (cells * cdf_s.shape[1])[:, None] + kb
            c_lo = fl[base]
            c_hi = fl[base + 1]
            P_r = c_lo + (cr - ed[kb]) / (ed[kb + 1] - ed[kb]) * (c_hi - c_lo)
            value = (
                a[:, None] * (price - res[:, None]) * qty_a[:, None] + bonus[:, None]
            )
            obj = value * P_r
            ng = obj.shape[1]
            j = ng - 1 - np.argmax(obj[:, ::-1], axis=1)
            best = obj[np.arange(len(ii)), j]
            px = price[np.arange(len(ii)), j]
            fin_l = None
            if SAFE_ROW_ISOLATE and (
                not (np.isfinite(best).all() and np.isfinite(px).all())
            ):
                fin = np.isfinite(best) & np.isfinite(px)
                best = np.where(fin, best, -1.0)
                px = np.where(fin, px, 0.0)
                fin_l = fin.tolist()
                _safe_count(self, "rows_isolated", int((~fin).sum()))
            cells_l = cells.tolist()
            nt_l = nt.tolist()
            B_l = B.tolist()
            er_l = conc_r[np.arange(len(ii)), j].tolist()
            cur_sample = self.s7_cur_sample
            for k, o in enumerate(oid):
                if fin_l is None or fin_l[k]:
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
            if SAFE_QUOTE_EXC_SCRUB:
                s7_q_live, qmap_live = (s7_q, qmap)
                s7_q, qmap = ({}, {})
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
                    hi_l[i] + up_l[i] + d <= cap_l_l[i]
                    if d > 0.0
                    else lo_l[i] - dn_l[i] + d >= -cap_s_l[i]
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
                        (abs(gq_l[gi] + w * d) < abs(gq_l[gi]) for gi, w in gp_i)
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
                    floor(px_l[k] / t + 1e-09) * t
                    if d > 0.0
                    else ceil(px_l[k] / t - 1e-09) * t
                )
                if p <= 0.0:
                    out[o] = None
                    continue
                out[o] = round(p, 10)
                jk = j_l[k]
                e = er_l[k]
                legs = 0.0 if bonus_l[k] <= 0.0 else 1.0
                s7_q[o] = (cells_l[k], e, B_l[k], nt_l[k], legs, int(qty_l[k]))
                jj = jk - eg_off
                jj = 0 if jj < 0 else 65 if jj > 65 else jj
                lq.append((i, d, jj, cl[k]))
                if c_live:
                    qmap[o] = (jj, cl[k])
            if SAFE_QUOTE_EXC_SCRUB:
                s7_q_live.update(s7_q)
                if qmap:
                    qmap_live.update(qmap)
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
            side, cust = (r.get("side"), r.get("customer_id"))
            if self.s7c["meta_fix"]:
                ms, mc = self.s7_meta.pop(o, (None, None))
                side = side or ms
                cust = cust or mc
            known = side is not None or not self.s7c["meta_fix"]
            i = self.idx.get(r.get("product_id"))
            px = r.get("price")
            if i is None or px is None or (not r.get("winner")):
                return
            fair = float(self.fair[i])
            qty = float(r.get("quantity") or 0.0)
            buy = side == "BUY"
            conc = (fair - px if buy else px - fair) / fair * 10000.0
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
                    sp = max(0.0, (e - B) * nt0 * 0.0001)
                    st["spend"] += sp
                    st["cust_net"] += (B - e) * nt0 * 0.0001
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
                        inc = pm / ce
                        if SAFE_INSTALL_CHECK and (not np.isfinite(inc).all()):
                            _safe_count(self, "inst_s1")
                        else:
                            self.s7_H[cell] += inc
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
                rv[2] += -conc * nt * 0.0001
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


N_RANKED = 23
W_PNL, W_ORD, W_NOT = (2500.0, 1250.0, 1250.0)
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


def leg_points(x, riv_mean, riv_sd, p_pos, weight, n=N_RANKED):
    riv_mean = np.asarray(riv_mean, float)
    riv_sd = np.maximum(np.asarray(riv_sd, float), 1e-09)
    if riv_mean.size == 0:
        return weight
    q = np.asarray(p_pos, float) * _Phi((riv_mean - x) / riv_sd)
    m = float(q.sum())
    v = float((q * (1.0 - q)).sum())
    return weight * (max(n - m, 0.0) ** 2 + v) / n**2


def _leg_points_vec(x, riv_mean, riv_sd, p_pos, weight, n=N_RANKED):
    if riv_mean.size == 0:
        return np.full(x.shape, weight, dtype=float)
    q = p_pos * _norm_cdf((riv_mean[None, :] - x[:, None]) / riv_sd)
    m = q.sum(axis=1)
    v = (q * (1.0 - q)).sum(axis=1)
    return weight * (np.maximum(n - m, 0.0) ** 2 + v) / (n * n)


_Base = make(_CoreDealer)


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
            field_fast=np.array(PNL_FIELD_FAST, float) * float(pnl_field_scale),
            field_slow=np.array(PNL_FIELD_SLOW, float) * float(pnl_field_scale),
        )
        self.pt_log = []
        self.pt_need_plan = False

    def _s7_bonus(self, cells, qty, nt):
        st = self.s7_st
        return st["lam_o"] + st["lam_n"] * nt

    def _s7_interval(self):
        st, c = (self.s7_st, self.s7c)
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
        Go = max(float(np.median(gr * nt * 0.0001)), 1e-06)
        Gn = max(float(np.median(gr)) * 0.0001, 1e-09)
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
                e * (po.std(0, ddof=1) if len(H) > 1 else po.std(0)) + 1.0, 1e-09
            )[None, :]
            sn = np.maximum(
                e * (pn.std(0, ddof=1) if len(H) > 1 else pn.std(0)) + 1.0, 1e-09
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
        inv_nt_s = 10000.0 / nt_s
        nt4_s = nt_s * 0.0001
        W_rhs = np.column_stack((np.ones(len(nt_s)), nt_s, B_s * nt4_s))
        ln_e4 = bids_n * 10000.0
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
        sig = max(p["sig"], 1e-09)
        pp = _norm_cdf(pnl_end / p["sig"])
        e_o = _leg_points_vec(O_end, ro, so, p_pos_vec, W_ORD)
        e_n = _leg_points_vec(N_end, rn, sn, p_pos_vec, W_NOT)
        e_p = _leg_points_vec(pnl_end, _hf_field(self, p), sig, 1.0, W_PNL)
        v = pp * (e_o + e_n + e_p)
        if SAFE_INSTALL_CHECK and (not np.isfinite(v).all()):
            _safe_count(self, "inst_plan_rows", int((~np.isfinite(v)).sum()))
            if not np.isfinite(v).any():
                return
            v = np.where(np.isfinite(v), v, -np.inf)
        bi = int(np.argmax(v))
        lo_best = float(bids_o[bi // nb])
        ln_best = float(bids_n[bi % nb])
        if SAFE_INSTALL_CHECK and (
            not (math.isfinite(lo_best) and math.isfinite(ln_best))
        ):
            _safe_count(self, "inst_lam")
            return
        best = (
            float(v[bi]),
            lo_best,
            ln_best,
            (pp[bi], e_o[bi], e_n[bi], e_p[bi], O_end[bi], N_end[bi], pnl_end[bi]),
        )
        st["lam_o"], st["lam_n"] = (best[1], best[2])
        self._pts_after(best)
        st["plans"] += 1
        if best[3] is not None:
            self.pt_log.append(
                (iv, best[1], best[2]) + tuple((round(float(x), 2) for x in best[3]))
            )

    def _pts_calib(self):
        return (1.0, 1.0)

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
        mo, mn = (max(P[:, 0].mean(), 1e-09), max(P[:, 1].mean(), 1e-09))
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
            po / max(k_o, 1e-09),
            pn / max(k_n, 1e-09),
            st["orders"],
            st["notional"],
        )
        if self.pt_log:
            self.pt_log[-1] = self.pt_log[-1] + (round(k_o, 3), round(k_n, 3))


WARM_CAP_S = 3.0
WARM_RFQS = 300


def _warm_market(iv, n_rfq):
    ids = [f"T{k:03d}" for k in range(1, 301)]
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
            "product_id": ids[k * 7 % 300],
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
                "cash": 1000000.0,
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
            self.warm_ms = (time.perf_counter() - t0) * 1000.0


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


class _C2O2Base(Dealer):
    pass


class Dealer(_C2O2Base):
    def quote(self, orders, market, portfolio):
        out = super().quote(orders, market, portfolio)
        try:
            q7 = getattr(self, "s7_q", None)
            if isinstance(out, dict) and isinstance(q7, dict):
                for o, p in out.items():
                    if p is None:
                        q7.pop(o, None)
        except Exception:
            pass
        try:
            if getattr(self, "fair", None) is not None:
                fq = self.__dict__.setdefault("_fair_q", {})
                fq[int(self.iv or 0)] = self.fair.copy()
                for k in [k for k in fq if k < int(self.iv or 0) - 2]:
                    del fq[k]
        except Exception:
            pass
        return out

    def _s7_result(self, r):
        try:
            snap = self.__dict__.get("_fair_q", {}).get(int(r.get("interval_id")))
        except Exception:
            snap = None
        if (
            snap is None
            or getattr(self, "fair", None) is None
            or len(snap) != len(self.fair)
        ):
            return super()._s7_result(r)
        cur = self.fair
        self.fair = snap
        try:
            return super()._s7_result(r)
        finally:
            self.fair = cur


HL_FIT_IV = 20
HL_MIN_N = 200
HL_SHRINK_N = 200
HL_Z = 3.0
HL_RHO_CLIP = (0.05, 20.0)
HL_PIN = True


class _HLBase(Dealer):
    pass


class Dealer(_HLBase):
    def _observe(self, market, boundary):
        pre = None
        if self.pub is not None and self.__dict__.get("_hl_done") is None:
            pre = (self.pub.copy(), self.I.copy(), self.gap.copy())
        super()._observe(market, boundary)
        try:
            if pre is None or not (self.dbg and self.dbg[1]) or self.root_move is None:
                return
            pub0, I0, g0 = pre
            t = np.log(self.pub / pub0) - (self.E @ self.root_move + g0 * (PHI - 1.0))
            sd = np.sqrt(self.var_g + (self.tick / self.pub) ** 2 / 6.0)
            use = np.abs(I0) * (1.0 - self.decay) >= HL_Z * sd
            if not use.any():
                return
            q = 1.0 + t[use] / I0[use]
            rho = np.log(np.clip(q, 1e-12, 1.0 - 1e-12)) / np.log(self.decay[use])
            rho = rho[(q > 0.0) & (rho >= HL_RHO_CLIP[0]) & (rho <= HL_RHO_CLIP[1])]
            if len(rho):
                self.__dict__.setdefault("_hl_s", []).extend(np.log(rho).tolist())
        except Exception:
            pass

    def _new_interval(self, market):
        out = super()._new_interval(market)
        try:
            if self.__dict__.get("_hl_done") is None and int(self.iv or 0) >= HL_FIT_IV:
                s = np.array(self.__dict__.get("_hl_s", []), float)
                n = len(s)
                lr = float(np.median(s)) if n else 0.0
                lr_used = lr * n / (n + HL_SHRINK_N) if n >= HL_MIN_N else 0.0
                if HL_PIN:
                    lr_used = 0.0
                self._hl_done = dict(
                    iv=int(self.iv),
                    n=n,
                    rho_med=math.exp(lr),
                    rho_used=math.exp(lr_used),
                )
                if lr_used != 0.0:
                    dec_new = 0.5 ** (0.5 * math.exp(lr_used) / self.hl)
                    if SAFE_INSTALL_CHECK and (not np.isfinite(dec_new).all()):
                        _safe_count(self, "inst_hl")
                    else:
                        self.decay = dec_new
        except Exception:
            pass
        return out


class _EVHBase(Dealer):
    pass


class Dealer(_EVHBase):
    def _events(self, market):
        if self.root_move is None:
            return
        pend = self.__dict__.setdefault("_evh_pi", {})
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
                pend.pop(key, None)
                continue
            x = float(self.root_move[j])
            if SAFE_INSTALL_CHECK and (not math.isfinite(x)):
                _safe_count(self, "inst_evh")
                continue
            mean = max(float(e.get("mean_abs_pct") or 1.0) / 100.0, 0.0001)
            h = 1.0 / (last - self.iv + 1)
            pi = pend.get(key, 1.0)
            prior = pi * h
            s = max(math.sqrt(self.s2[j]), 1e-12)
            ax = max(abs(x), 1e-06)
            mu = math.log(mean) - 0.125
            f1 = (
                0.5
                * math.exp(-0.5 * ((math.log(ax) - mu) / 0.5) ** 2)
                / (ax * 0.5 * math.sqrt(2 * math.pi))
            )
            f0 = math.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
            if abs(x) >= 2.5 * s and prior * f1 > (1.0 - prior) * f0:
                self.J[j] += x
                self.ev_done.add(key)
                pend.pop(key, None)
                continue
            den = prior * f1 + (1.0 - prior) * f0
            pend[key] = pi * (1.0 - h) * f0 / den if den > 0.0 else pi * (1.0 - h)
        self._levels()

    def evh_state(self):
        return {str(k): float(v) for k, v in self.__dict__.get("_evh_pi", {}).items()}


EPN_NB = max(1, int(round(HORIZON / TICKS)))


class _EPNBase(Dealer):
    pass


class Dealer(_EPNBase):
    def _alpha(self, exclude_from=None):
        NB = EPN_NB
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
            p, sgn, x, v0, t0 = (p[k], sgn[k], x[k], v0[k], t0[k])
        now = self.clock + self.u
        tau = HORIZON - (now - t0)
        k = tau > 0
        if not k.any():
            return m
        p, sgn, x, v0, tau = (p[k], sgn[k], x[k], v0[k], tau[k])
        h0 = float(max(TICKS - self.u, 1))
        h = np.full(NB, float(TICKS))
        h[0] = h0
        starts = np.concatenate([[0.0], h0 + TICKS * np.arange(NB - 1, dtype=float)])
        y0 = np.log(self.Vef[p] / v0)
        d = 2.0 * x - 1.0
        sd_num = sgn * d * 0.3989422804014327
        one_mx = 1.0 - x
        prec0 = (1.0 / h)[:, None] * self._inv_s2[None, :]
        prec = prec0.copy()
        eta = np.zeros((NB, nr))
        E = self.E
        E2 = self.E2
        n_prod = self._n_prod
        m_len = len(p)
        tau_s = np.zeros(m_len)
        nu_s = np.zeros(m_len)
        S_tau = np.empty((NB, n_prod))
        S_nu = np.empty((NB, n_prod))
        bc = np.bincount
        c_erf = 0.3275911 * SQRT_HALF
        dtau = tau - h0
        blk = np.rint(dtau * (1.0 / TICKS)).astype(int)
        fast_blk = bool(
            np.all((blk >= 0) & (blk <= NB - 1) & (np.abs(dtau - blk * TICKS) < 1e-09))
        )
        if fast_blk:
            masks = [blk == b for b in range(NB)]
            pb = [p[mk] for mk in masks]
            W = W2 = None
        else:
            W = np.clip((tau[:, None] - starts[None, :]) / h[None, :], 0.0, 1.0)
            W2 = W * W
        for it in range(5):
            v = 1.0 / prec
            if fast_blk:
                v_post = np.maximum((E2 @ np.cumsum(v, axis=0).T)[p, blk], 1e-12)
            else:
                v_post = np.maximum(((E2 @ v.T)[p] * W2).sum(1), 1e-12)
            if it == 0:
                prec_cav = 1.0 / v_post
                v_cav = v_post
                m_cav = 0.0
            else:
                if fast_blk:
                    mu_proj = (E @ np.cumsum(eta * v, axis=0).T)[p, blk]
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
                        ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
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
            if fast_blk:
                st = np.zeros(n_prod)
                sn = np.zeros(n_prod)
                for b in range(NB - 1, -1, -1):
                    mk = masks[b]
                    if pb[b].size:
                        st = st + bc(pb[b], weights=tau_s[mk], minlength=n_prod)
                        sn = sn + bc(pb[b], weights=nu_s[mk], minlength=n_prod)
                    S_tau[b] = st
                    S_nu[b] = sn
            else:
                for b in range(NB):
                    S_tau[b] = bc(p, weights=W2[:, b] * tau_s, minlength=n_prod)
                    S_nu[b] = bc(p, weights=W[:, b] * nu_s, minlength=n_prod)
            prec = prec0 + S_tau @ E2
            eta = S_nu @ E
        mu = eta / prec
        settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - now
        sw = np.clip((settle - starts) / h, 0.0, 1.0)
        res = sw @ mu
        self._alpha_cache[ck] = res
        return res


P73_LADDER = True
P73_ITEM_CAP = 500


class _P73Base(Dealer):
    pass


class Dealer(_P73Base):
    def _p73_edges(self):
        ed = self._last_edges
        if ed is not None:
            return (ed[0], ed[1])
        return self._edges_now(self._alpha())[:2]

    def _p73_lp(self, pid, side, up, dn):
        i = self.idx[pid]
        sg = 1.0 if side == "BUY" else -1.0
        e = float(up[i] if sg > 0.0 else dn[i])
        return float(self.pub[i]) * math.exp(sg * max(e, 0.0))

    def _p73_cap(self, items):
        if len(items) <= P73_ITEM_CAP:
            return items
        cnt = {}
        for t in items:
            if t[3] is not None and t[2] == 1.0:
                cnt[t[0]] = cnt.get(t[0], 0) + 1
        over = len(items) - P73_ITEM_CAP
        cut = {}
        while over > 0 and cnt:
            p = max(cnt, key=lambda k: (cnt[k], k))
            cnt[p] -= 1
            cut[p] = cut.get(p, 0) + 1
            over -= 1
            if cnt[p] == 0:
                del cnt[p]
        self.capst["p73_cut"] = self.capst.get("p73_cut", 0) + sum(cut.values())
        out = []
        for t in items[::-1]:
            if t[3] is not None and t[2] == 1.0 and (cut.get(t[0], 0) > 0):
                cut[t[0]] -= 1
                continue
            out.append(t)
        return out[::-1]

    def _p73_split(self, triples):
        up, dn = self._p73_edges()
        res = []
        for p, sd, x, lp in triples:
            if lp is None or float(x) < 1.0:
                res.append((p, sd, float(x), lp))
                continue
            lpx = self._p73_lp(p, sd, up, dn)
            res.extend(((p, sd, 1.0, lpx) for _ in range(int(round(float(x))))))
        return self._p73_cap(res)

    def _hedge_core(self, market, portfolio):
        out = super()._hedge_core(market, portfolio)
        if not P73_LADDER or not out:
            return out
        try:
            res = self._p73_split(
                [(t[0], t[1], float(t[2]), t[3] if len(t) > 3 else None) for t in out]
            )
            items = [(a, b, c, e) if e is not None else (a, b, c) for a, b, c, e in res]
            self.capst["last_sent"] = [t[2] for t in items]
            self.capst["last_det"] = [tuple(t) for t in res]
            return items
        except Exception:
            self.capst["p73_fault"] = self.capst.get("p73_fault", 0) + 1
            return out

    def on_market(self, market, portfolio, exchange=None):
        out = super().on_market(market, portfolio, exchange)
        if not P73_LADDER or not out:
            return out
        try:
            det = []
            for a in out:
                trip = [
                    (
                        it["product_id"],
                        it["side"],
                        float(it["quantity"]),
                        it.get("limit_price"),
                    )
                    for it in a.get("trades", [])
                ]
                res = self._p73_split(trip)
                a["trades"] = [
                    dict(
                        product_id=p,
                        side=sd,
                        quantity=x,
                        **{"limit_price": lp} if lp is not None else {},
                    )
                    for p, sd, x, lp in res
                ]
                det.extend(res)
            self.capst["last_det"] = det
            self.capst["last_sent"] = [t[2] for t in det]
            return out
        except Exception:
            self.capst["p73_fault"] = self.capst.get("p73_fault", 0) + 1
            return out


QM0_ON = True
W6_SPLIT = True
W6_PREPAIR_QUOTES = True
QM0_LIMIT_EPS = 1e-09
QM0_RAMP_LT = True
QM0_INF_ACK = True
QM0_PEND_GUARD = True
QM0_RC_FIX = True
NU_BAD_PI = True
U3_W6 = True
U3_QM0 = True


def _u3c(self, k):
    c = self.__dict__.get("_u3n")
    if c is None:
        c = self.__dict__["_u3n"] = {}
    c[k] = c.get(k, 0) + 1


def _w6_match(self, x, exs, errs):
    if any((k < 0 or k >= int(x["n_items"]) for k in errs)):
        return False
    got = {}
    for e in exs:
        i = self.idx.get(e.get("product_id"))
        if i is None or i not in x["prods"]:
            return False
        sd = e.get("side")
        if sd == "BUY":
            if not x["b"][i] > 0.0:
                return False
        elif sd == "SELL":
            if not x["s"][i] < 0.0:
                return False
        else:
            return False
        got[i, sd] = got.get((i, sd), 0.0) + abs(float(e.get("quantity") or 0.0))
    for (i, sd), qx in got.items():
        sent = float(x["b"][i]) if sd == "BUY" else -float(x["s"][i])
        if qx > sent + 1e-09:
            return False
    return True


def _w6_n_items(out):
    n = 0
    for o in out or []:
        if isinstance(o, dict) and "trades" in o:
            n += len(o.get("trades") or [])
        elif isinstance(o, (tuple, list)) and len(o) >= 3:
            n += 1
    return n


class _QM0Base(Dealer):
    pass


class Dealer(_QM0Base):
    def __init__(self, **kw):
        self.__dict__["_qm0_q"] = False
        self.__dict__["_w6inf"] = None
        self.__dict__["_w6n"] = dict(
            restore=0,
            inf_hold=0,
            rc_cut=0,
            rc_pcut=0,
            rc_final=0,
            rc_fail=0,
            lt_skip=0,
            lt_resid=0,
            lt_fail=0,
        )
        super().__init__(**kw)

    def w6_state(self):
        return dict(n=dict(self.__dict__.get("_w6n") or {}))

    def u3_state(self):
        return dict(
            U3_W6=bool(U3_W6),
            U3_QM0=bool(U3_QM0),
            QM0_ON=bool(QM0_ON),
            n=dict(self.__dict__.get("_u3n") or {}),
        )

    def quote(self, orders, market, portfolio):
        if not QM0_ON or not (U3_W6 or U3_QM0):
            return super().quote(orders, market, portfolio)
        snap = None
        if U3_W6:
            _u3c(self, "w6_quote")
        if U3_W6 and QM0_PEND_GUARD:
            pu, pd = (self.pend_up, self.pend_dn)
            snap = (
                None if pu is None else np.array(pu, float),
                None if pd is None else np.array(pd, float),
                list(self.lq),
            )
        if U3_W6 and QM0_INF_ACK:
            try:
                self._w6_settle(portfolio)
            except Exception:
                pass
        self.__dict__["_qm0_q"] = True
        try:
            out = super().quote(orders, market, portfolio)
        finally:
            self.__dict__["_qm0_q"] = False
        if snap is not None and isinstance(out, dict) and (not out) and orders:
            self.pend_up, self.pend_dn, self.lq = (snap[0], snap[1], snap[2])
            self.__dict__["_w6n"]["restore"] += 1
        return out

    def _caps(self, closing):
        cap_l, cap_s, gcap = super()._caps(closing)
        if QM0_ON and U3_QM0 and self.__dict__.get("_qm0_q"):
            _u3c(self, "qm0_caps")
            e = self.margin + QM0_LIMIT_EPS
            return (cap_l + e, cap_s + e, gcap + e)
        return (cap_l, cap_s, gcap)

    def _bounds(self, q):
        if QM0_ON and U3_W6 and QM0_INF_ACK:
            w = self.__dict__.get("_w6inf")
            if w:
                if self.inflight is None:
                    self.__dict__["_w6n"]["inf_hold"] += 1
                if W6_SPLIT:
                    return (q + sum((x["b"] for x in w)), q + sum((x["s"] for x in w)))
                p = q + sum((x["b"] + x["s"] for x in w))
                return (np.maximum(q, p), np.minimum(q, p))
        return super()._bounds(q)

    def _track(self, portfolio, trades):
        super()._track(portfolio, trades)
        if QM0_ON and U3_W6 and QM0_INF_ACK:
            t = np.array(trades, float)
            n = int(np.count_nonzero(t))
            if n:
                w = list(self.__dict__.get("_w6inf") or [])
                base = (
                    int(portfolio.get("exchange_trades") or 0)
                    if not w
                    else max(w[-1]["exp"], int(self.__dict__.get("_w6_chain") or 0))
                )
                _u3c(self, "w6_track")
                w.append(
                    dict(
                        b=np.maximum(t, 0.0),
                        s=np.minimum(t, 0.0),
                        prods=set(np.nonzero(t)[0].tolist()),
                        n_items=n,
                        exp=base + n,
                        new=True,
                    )
                )
                self.__dict__["_w6_chain"] = base + n
                self.__dict__["_w6inf"] = w

    def _w6_settle(self, portfolio):
        w = self.__dict__.get("_w6inf")
        if w and int(portfolio.get("exchange_trades") or 0) >= max(
            w[-1]["exp"], int(self.__dict__.get("_w6_chain") or 0)
        ):
            self.__dict__["_w6inf"] = None
            self.__dict__["_w6_chain"] = 0

    def _w6_sent_call(self, fn, *a):
        w0 = self.__dict__.get("_w6inf")
        w0 = None if w0 is None else list(w0)
        out = fn(*a)
        if QM0_ON and U3_W6 and QM0_INF_ACK and (not out):
            self.__dict__["_w6inf"] = w0
        elif QM0_ON and U3_W6 and QM0_INF_ACK:
            try:
                n_it = _w6_n_items(out)
                for x in self.__dict__.get("_w6inf") or []:
                    if x.get("new"):
                        extra = max(0, n_it - int(x["n_items"]))
                        x["exp"] += extra
                        self.__dict__["_w6_chain"] = (
                            int(self.__dict__.get("_w6_chain") or 0) + extra
                        )
                        x["n_items"] = max(int(x["n_items"]), n_it)
                        x["new"] = False
            except Exception:
                pass
        return out

    def hedge(self, market, portfolio):
        self.__dict__["_w6_in_hedge"] = True
        try:
            if QM0_ON and U3_W6 and QM0_INF_ACK:
                self.__dict__["_w6inf"] = None
                return self._w6_sent_call(super().hedge, market, portfolio)
            return super().hedge(market, portfolio)
        finally:
            self.__dict__["_w6_in_hedge"] = False
            self.__dict__["_w6_fix"] = None

    def on_market(self, market, portfolio, exchange=None):
        if "_w6_gpen" not in self.__dict__:
            try:
                self.__dict__["_w6_gpen"] = {
                    gi: float(g.get("breach_penalty_per_unit") or 0.0)
                    for gi, g in enumerate(market.get("groups") or [])
                }
            except Exception:
                pass
        if QM0_ON and U3_W6 and QM0_INF_ACK:
            try:
                self._w6_settle(portfolio)
            except Exception:
                pass
            return self._w6_sent_call(super().on_market, market, portfolio, exchange)
        return super().on_market(market, portfolio, exchange)

    def on_ack(self, ack):
        if QM0_ON and U3_W6 and QM0_INF_ACK:
            try:
                if isinstance(ack, dict) and (
                    "executions" in ack
                    or "execution" in ack
                    or (
                        ack.get("status") == "rejected"
                        and ack.get("code")
                        in ("STALE_PRICE", "TRADING_HALTED", "ENDED")
                    )
                ):
                    w = list(self.__dict__.get("_w6inf") or [])
                    if w:
                        exs = [
                            e
                            for e in ack.get("executions")
                            or ([ack["execution"]] if ack.get("execution") else [])
                            if isinstance(e, dict)
                        ]
                        errs = [int(k) for k in ack.get("errors") or {}]
                        cn = self.__dict__["_w6n"]
                        if not exs:
                            if len(w) == 1 and _w6_match(self, w[0], exs, errs):
                                w.pop(0)
                                self.__dict__["_w6inf"] = w or None
                            elif len(w) == 1:
                                cn["w6_inflight_mismatch"] = (
                                    cn.get("w6_inflight_mismatch", 0) + 1
                                )
                            else:
                                cn["w6_inflight_ambiguous_hold"] = (
                                    cn.get("w6_inflight_ambiguous_hold", 0) + 1
                                )
                        else:
                            hit = [
                                k
                                for k, x in enumerate(w)
                                if _w6_match(self, x, exs, errs)
                            ]
                            if len(hit) == 1:
                                w.pop(hit[0])
                                self.__dict__["_w6inf"] = w or None
                            elif not hit:
                                cn["w6_inflight_mismatch"] = (
                                    cn.get("w6_inflight_mismatch", 0) + 1
                                )
                            else:
                                cn["w6_inflight_ambiguous_multi"] = (
                                    cn.get("w6_inflight_ambiguous_multi", 0) + 1
                                )
            except Exception:
                pass
        return super().on_ack(ack)

    def _limit_trades(self, q, cap_l, cap_s, gcap, closing):
        if (
            QM0_ON
            and U3_QM0
            and (not closing)
            and (self.n_intervals - self.iv >= self.ramp or QM0_RAMP_LT)
        ):
            _u3c(self, "qm0_lt")
            e = self.margin + QM0_LIMIT_EPS
            cap_l, cap_s, gcap = (cap_l + e, cap_s + e, gcap + e)
        if not (QM0_ON and U3_W6 and QM0_RC_FIX):
            return super()._limit_trades(q, cap_l, cap_s, gcap, closing)
        _u3c(self, "w6_lt")
        out = self._w6_limit_trades(q, cap_l, cap_s, gcap)
        if self.__dict__.get("_w6_in_hedge"):
            self.__dict__["_w6_fix"] = np.array(out, float)
        return out

    def _w6_limit_trades(self, q, cap_l, cap_s, gcap):
        n = len(q)
        want = np.zeros(n)
        over_l = q - cap_l
        over_s = -cap_s - q
        want = np.where(over_l > 0, -np.ceil(over_l), want)
        want = np.where(over_s > 0, np.ceil(over_s), want)
        if not len(self.g_int):
            return want
        try:
            G = self.G
            pu_v = (
                np.asarray(self.pend_up, float)
                if self.pend_up is not None
                else np.zeros(n)
            )
            pd_v = (
                np.asarray(self.pend_dn, float)
                if self.pend_dn is not None
                else np.zeros(n)
            )
            gpu = G @ pu_v
            gpd = G @ pd_v
            out = np.zeros(n)

            def allowed(j, sgn_trade, units):
                if units <= 0:
                    return 0
                side = np.maximum(out, 0.0) if sgn_trade > 0 else np.minimum(out, 0.0)
                base = G @ (q + side) + (gpu if sgn_trade > 0 else -gpd)
                u = int(units)
                if W6_PREPAIR_QUOTES:
                    room_p = (
                        cap_l[j] - (q[j] + side[j]) - pu_v[j]
                        if sgn_trade > 0
                        else q[j] + side[j] - pd_v[j] + cap_s[j]
                    )
                    u = min(u, max(0, int(math.floor(room_p + 1e-09))))
                for g2, w2 in self._g_pairs[j]:
                    worst = base[g2]
                    lim2 = max(
                        gcap[g2], worst * sgn_trade if worst * sgn_trade > 0 else 0.0
                    )
                    while (
                        u > 0
                        and (worst + sgn_trade * w2 * u) * sgn_trade > lim2 + 1e-12
                    ):
                        u -= 1
                return u

            for j in np.nonzero(want)[0]:
                sg = 1.0 if want[j] > 0 else -1.0
                u = allowed(j, sg, abs(want[j]))
                if u < abs(want[j]):
                    self.__dict__["_w6n"]["lt_resid"] = (
                        self.__dict__["_w6n"].get("lt_resid", 0) + 1
                    )
                out[j] += sg * u
            for _ in range(len(self.g_int) * 4):
                moved = False
                for gi in np.nonzero(np.abs(G @ (q + out)) > gcap)[0]:
                    gp = G @ (q + out)
                    excess = abs(gp[gi]) - gcap[gi]
                    if excess <= 0:
                        continue
                    s = np.sign(gp[gi])
                    qq = q + out
                    for j in sorted(
                        np.nonzero(G[gi])[0], key=lambda j: -(G[gi, j] * qq[j] * s)
                    ):
                        if excess <= 0:
                            break
                        w = G[gi, j]
                        have = qq[j] * s
                        if have <= 0:
                            continue
                        u = allowed(j, -s, min(math.ceil(excess / w), math.floor(have)))
                        if u <= 0:
                            self.__dict__["_w6n"]["lt_skip"] += 1
                            continue
                        out[j] -= s * u
                        qq = q + out
                        excess = abs(G[gi] @ qq) - gcap[gi]
                        moved = True
                if not moved:
                    break
            return out
        except Exception:
            self.__dict__["_w6n"]["lt_fail"] += 1
            return np.zeros(n)

    def _slices(self, q, cap_l, cap_s, guard):
        if not (QM0_ON and U3_W6 and QM0_RC_FIX) or not len(self.g_int):
            return super()._slices(q, cap_l, cap_s, guard)
        seq0 = getattr(self, "sent_seq", None)
        gr0 = getattr(self, "group_room", None)
        try:
            if gr0 is not None:
                self.group_room = False
            sl = super()._slices(q, cap_l, cap_s, guard)
        finally:
            if gr0 is not None:
                self.group_room = gr0
        sl = np.array(sl, float)
        nz0 = int(np.count_nonzero(sl))
        if not nz0:
            return sl
        _u3c(self, "w6_rc1")
        try:
            sl = self._w6_group_room(q, sl)
        except Exception:
            self.__dict__["_w6n"]["rc_fail"] += 1
            sl = np.zeros(len(q))
        nz1 = int(np.count_nonzero(sl))
        if nz1 != nz0:
            try:
                self.st["slices"] -= nz0 - nz1
            except Exception:
                pass
            if nz1 == 0 and seq0 is not None:
                self.sent_seq = seq0
        return sl

    def _w6_group_room(self, q, sl):
        G = self.G
        cap_l, cap_s, gcap = self._caps(bool(getattr(self, "closing_now", False)))
        fix = self.__dict__.get("_w6_fix")
        fix = (
            np.zeros(len(q))
            if fix is None or np.shape(fix) != np.shape(q)
            else np.asarray(fix, float)
        )
        q0 = q - fix
        hi, lo = self._bounds(q0)
        hiB = hi + np.maximum(fix, 0.0)
        loB = lo + np.minimum(fix, 0.0)
        pu = self.pend_up if self.pend_up is not None else np.zeros(len(q))
        pdn = self.pend_dn if self.pend_dn is not None else np.zeros(len(q))
        rb = np.maximum(np.floor(cap_l - hiB - pu + 1e-09), 0.0)
        rs = np.maximum(np.floor(cap_s + loB - pdn + 1e-09), 0.0)
        cut_p = (sl > rb) | (sl < -rs)
        if cut_p.any():
            sl = np.where(sl > 0, np.minimum(sl, rb), np.maximum(sl, -rs))
            self.__dict__["_w6n"]["rc_pcut"] = self.__dict__["_w6n"].get(
                "rc_pcut", 0
            ) + int(cut_p.sum())
        base_up = G @ hiB + G @ pu
        base_dn = G @ loB - G @ pdn
        for _ in range(int(np.count_nonzero(sl)) + 1):
            up = base_up + G @ np.maximum(sl, 0.0)
            dn = base_dn + G @ np.minimum(sl, 0.0)
            over_up = up - gcap
            over_dn = -gcap - dn
            bad = np.nonzero((over_up > 1e-09) | (over_dn > 1e-09))[0]
            if not len(bad):
                return sl
            for gi in bad:
                for sgn, excess in ((1.0, over_up[gi]), (-1.0, over_dn[gi])):
                    if excess <= 1e-09:
                        continue
                    for i in sorted(
                        np.nonzero((np.sign(sl) == sgn) & (G[gi] > 0))[0],
                        key=lambda i: -abs(G[gi, i] * sl[i]),
                    ):
                        if excess <= 1e-09:
                            break
                        w = G[gi, i]
                        cut = min(abs(sl[i]), math.ceil(excess / w))
                        sl[i] -= sgn * cut
                        excess -= cut * w
                        self.__dict__["_w6n"]["rc_cut"] += 1
        up = base_up + G @ np.maximum(sl, 0.0)
        dn = base_dn + G @ np.minimum(sl, 0.0)
        for sgn, viol in ((1.0, up - gcap > 1e-09), (-1.0, -gcap - dn > 1e-09)):
            for gi in np.nonzero(viol)[0]:
                m = (np.sign(sl) == sgn) & (G[gi] > 0)
                if m.any():
                    sl[m] = 0.0
                    self.__dict__["_w6n"]["rc_final"] += 1
        return sl

    def w6_room_price(self, inputs=None):
        n = len(self.pub)
        F = np.asarray(self.fair, float)
        pen = np.asarray(self.pen, float)
        if inputs is None:
            q = getattr(self, "_q_last", None)
            q = np.zeros(n) if q is None else q
            X = q * self.V @ self.E
            gp = self.E @ (self._alpha() - self.lam * X)
            cx = self.fee + 1.0 / np.maximum(self.k, 1.0) + self._cdelay()
            inputs = dict(M_up=gp, M_dn=-gp, c_buy=cx, c_sell=cx)

        def one(Mv, cv):
            Mv = np.asarray(Mv, float)
            cv = np.asarray(cv, float)
            v = np.minimum(pen, F * np.maximum(Mv, 0.0) + F * cv)
            bad = ~np.isfinite(v)
            if bad.any():
                v = np.where(bad, pen if NU_BAD_PI else 0.0, v)
            return v

        nu_up = one(inputs["M_up"], inputs["c_sell"])
        nu_dn = one(inputs["M_dn"], inputs["c_buy"])
        ng = len(self.g_int)
        gu = np.zeros(ng)
        gd = np.zeros(ng)
        for gi in range(ng):
            mem = np.nonzero(self.G[gi] > 0)[0]
            w = self.G[gi, mem]
            gpen = float((self.__dict__.get("_w6_gpen") or {}).get(gi, float("nan")))
            if not math.isfinite(gpen):
                gpen = float(np.max(pen[mem])) if NU_BAD_PI and len(mem) else 0.0
            gu[gi] = min(gpen, float(np.min(nu_up[mem] / w))) if len(mem) else gpen
            gd[gi] = min(gpen, float(np.min(nu_dn[mem] / w))) if len(mem) else gpen
        return dict(
            nu_up=nu_up,
            nu_dn=nu_dn,
            nu_g_up=gu,
            nu_g_dn=gd,
            ok=bool(np.isfinite(nu_up).all() and np.isfinite(nu_dn).all()),
        )


U4_E11A = True
U4_KF_Q = 0.03
U4_KF_R = 0.15392272681452157
U4_KF_SIG0 = 0.13
U4_H_EARLY = 15.0
U4_H_LATE = 60.0
U4_T_SWITCH = 50
U4_FLOOR = 1e-06
U4_E = np.array(P_EDGES, float)
U4_NB = len(U4_E) - 1
U4_SBE = U4_E[1:-1]
U4_LO = np.concatenate([[-np.inf], U4_SBE])
U4_HI = np.concatenate([U4_SBE, [np.inf]])
U4_GRID = np.round(np.arange(-1.2, 1.2001, 0.1), 10)
U4_EG = np.exp(U4_GRID)
U4_PK = np.array(
    [
        [
            0.00024953189784926715,
            0.00025039614302987484,
            0.00022074480348393478,
            0.0006022434809731425,
            0.00030852860967646293,
            0.0005214679166736171,
            0.0006006324623834716,
            0.0009872792519906937,
            0.0013207836665809379,
            0.0019852361937655084,
            0.0027067279727641318,
            0.0038594227888066024,
            0.012053785436039476,
            0.018746144421883104,
            0.026977601907356562,
            0.035352298731771405,
            0.04409451730272053,
            0.05095657631316658,
            0.11762533701065754,
            0.12342330890494922,
            0.11475384849761754,
            0.09596436555226422,
            0.07136795227749564,
            0.08573384192809343,
            0.04726789172108047,
            0.035148976235727124,
            0.04898210550158282,
            0.03106249412023675,
            0.014366074234786683,
            0.012509884714593404,
        ],
        [
            0.0006115833665851305,
            0.001410642242805064,
            0.001449228708041048,
            0.002926161346125469,
            0.001804552548212583,
            0.0028941415765010555,
            0.004061274149702458,
            0.006084420480687888,
            0.00853518312725473,
            0.012237046438591213,
            0.017856779301155982,
            0.025081739715545847,
            0.07591132103863485,
            0.10907897640349716,
            0.12108405883213516,
            0.11554592095139486,
            0.1030852636269387,
            0.08416861453617341,
            0.11783523268528051,
            0.06852138929212646,
            0.038403760782595275,
            0.02276541680838627,
            0.014043396652356259,
            0.01759918182269798,
            0.010252906395544851,
            0.006219611446969348,
            0.005862231552141161,
            0.0026773460188193837,
            0.0009339928343844084,
            0.0010586253187152464,
        ],
        [
            0.000515022891162236,
            0.0010073898397024931,
            0.001607975947029317,
            0.008852605258008977,
            0.010584921924550924,
            0.01831413581071231,
            0.028880273930232635,
            0.04147100010728373,
            0.05202013153355327,
            0.06719121062116763,
            0.0812615339564797,
            0.09121306066907572,
            0.18631646540796384,
            0.14905053374280217,
            0.09092738313032964,
            0.05752304194548408,
            0.03830178130394996,
            0.021375845628750837,
            0.022412345238805143,
            0.010723232046456022,
            0.006210123735594978,
            0.0040893600634825,
            0.0028389325889545654,
            0.0032088705699177093,
            0.0017199540349946423,
            0.0008999935073376882,
            0.0008773426640322474,
            0.00034882273253041896,
            0.0001404350163402873,
            0.00011627415331426111,
        ],
        [
            0.0008765102358960847,
            0.0006965805619364157,
            0.0007229720505782229,
            0.0022425881832778194,
            0.0013766493198994261,
            0.0019954670056069783,
            0.002981320313801884,
            0.004493324036704467,
            0.00601789746460632,
            0.008336675972242908,
            0.01189627938443592,
            0.01570332376781672,
            0.04611506171501647,
            0.06606286501497743,
            0.08205626143147374,
            0.08966451651498805,
            0.09072410177178578,
            0.08347456733521627,
            0.13546967953053052,
            0.09693367782316488,
            0.06471187989252407,
            0.04363294030327073,
            0.03108367363785424,
            0.03967592336980338,
            0.024941492692511218,
            0.016551642636760223,
            0.017962974634413313,
            0.008059107739281129,
            0.002598446076812664,
            0.002941599582812714,
        ],
        [
            0.0015732845264880492,
            0.0031884616342675756,
            0.0033107557111083964,
            0.008219020596234347,
            0.005637733659759896,
            0.010147823386791138,
            0.01582114464181339,
            0.025293704480855425,
            0.034443253145726375,
            0.047585731901064285,
            0.061994995959830136,
            0.07440218688773927,
            0.1662090357552792,
            0.1491953406120605,
            0.11030842920253958,
            0.07736040073627837,
            0.05567789832502809,
            0.03691313480559125,
            0.043657407988261177,
            0.02280798104994081,
            0.013371110931381942,
            0.008719659932765631,
            0.005980240953847081,
            0.007572290174718989,
            0.003928469149160864,
            0.002294116940109745,
            0.0023423190031980337,
            0.001203545262737214,
            0.00042026154126472174,
            0.00042026110415845704,
        ],
        [
            0.0009486835332469746,
            0.0023942482394308734,
            0.005373756054917388,
            0.02485713370468537,
            0.027523620424462825,
            0.04651306731962262,
            0.06511130313560745,
            0.08357158253108522,
            0.09113857925594042,
            0.0984540530820846,
            0.09685034772105372,
            0.08812492178213638,
            0.13691956761958873,
            0.08119701732818221,
            0.04459134990846072,
            0.029848067286506092,
            0.021022656118684147,
            0.012845552703398877,
            0.015255479840695077,
            0.009415837537547402,
            0.006215188862827398,
            0.00400413059878957,
            0.0026043707656200777,
            0.0027503336676663447,
            0.001156982380988252,
            0.0005008980826066749,
            0.00042100022893959763,
            0.00023047457788733636,
            8.297084804042445e-05,
            7.682485929680311e-05,
        ],
        [
            0.001435403019205202,
            0.002131942649535579,
            0.0030892045505899377,
            0.009575344874064145,
            0.005834268563368907,
            0.010356194327032548,
            0.015719964065634494,
            0.023890358446133415,
            0.030865802123303636,
            0.039699495509773225,
            0.048629971135536555,
            0.056942808660487,
            0.12469176671014978,
            0.11998355676518836,
            0.10022481091823857,
            0.0822824428801412,
            0.06615791370497698,
            0.05161560191507969,
            0.0687800870498006,
            0.04077759089648052,
            0.025922491901106764,
            0.017592496316719792,
            0.012476588425113873,
            0.015793727909650782,
            0.009529846515761147,
            0.005673019827844431,
            0.005557951530774541,
            0.0026276077455031454,
            0.0010534648564929513,
            0.0010882762063121794,
        ],
        [
            0.002504495992364296,
            0.005759040507253986,
            0.008244878192167137,
            0.024761498352503443,
            0.022983864100072318,
            0.044286838809058836,
            0.06105725570354629,
            0.0778073421574568,
            0.08102298635819398,
            0.08470557114809159,
            0.08274296586389548,
            0.07638754905684027,
            0.12484117350725962,
            0.084692919173434,
            0.055243879846948646,
            0.03906288504709204,
            0.029174782833164246,
            0.020553763977355435,
            0.02700925474420916,
            0.01563997745476668,
            0.010041997703400064,
            0.006662665732287152,
            0.004124355263862169,
            0.0047396015666177705,
            0.0024223592984997113,
            0.001330983634977245,
            0.0012366848131891495,
            0.0005565076640302652,
            0.00021796526358575365,
            0.00018395623387638214,
        ],
        [
            0.005737103720114074,
            0.019187170516303764,
            0.03490970400252528,
            0.09377851723126392,
            0.0793769062030537,
            0.11729432380664505,
            0.12204832721390642,
            0.1158596895943203,
            0.09257277677724998,
            0.07269954410539246,
            0.054910088773637365,
            0.040924740810697115,
            0.05219451590264115,
            0.028939845937922454,
            0.016740404821273678,
            0.011947702420800678,
            0.00908074941083334,
            0.006555583074839767,
            0.009359140390196112,
            0.006086339530091539,
            0.003940950439397912,
            0.002224970757119778,
            0.0013429394616920266,
            0.0012368276203068916,
            0.0005222529495943505,
            0.00021055912571045778,
            0.00017076842478910977,
            8.455513901905487e-05,
            3.150091933111786e-05,
            3.150091933111786e-05,
        ],
    ]
)
U4_LOG_S = np.array(
    [
        0.24351945309150777,
        0.2733462626230097,
        0.3031730721545117,
        0.33299988168601374,
        0.3628266912175157,
        0.3926535007490177,
        0.42248031028051974,
        0.45230711981202176,
        0.4821339293435237,
        0.46642755688117987,
        0.45123478995767263,
        0.4365387905806247,
        0.4223232727727094,
        0.408572484474444,
        0.3952711900402809,
        0.3824046533085456,
        0.36995862122640694,
        0.3579193080116857,
        0.34627337983390044,
        0.3350079399975283,
        0.32411051461101675,
        0.3135690387256203,
        0.3033718429286609,
        0.2935076403763132,
        0.28396551425150574,
        0.2747349056330008,
        0.26580560176217377,
        0.2571677246944524,
        0.24881172032280696,
        0.2407283477610923,
        0.2329086690754463,
        0.22534403935233235,
        0.2180260970921907,
        0.21094675491802292,
        0.2040981905885854,
        0.19747283830620557,
        0.19106338030956146,
        0.18486273874208303,
        0.17886406778693878,
        0.17306074605986835,
        0.1674463692514077,
        0.16201474301033067,
        0.15675987606039923,
        0.1516759735427737,
        0.14675743057668417,
        0.14199882603120864,
        0.13739491650123684,
        0.1329406304809244,
        0.12863106272816516,
        0.12446146881381726,
        0.12042725984962706,
        0.11652399738899233,
        0.1127473884948983,
        0.10909328096954587,
        0.10555765874037143,
        0.10213663739733074,
        0.09882645987648803,
        0.09562349228511427,
        0.09252421986365436,
        0.0895252430800774,
        0.08662327385226884,
        0.083815131894268,
        0.08109774118228935,
        0.07846812653660226,
        0.07592341031546927,
        0.07346080921747063,
        0.0710776311886605,
        0.06877127243111932,
        0.06653921450957664,
        0.06437902155289107,
        0.06228833754727579,
        0.060264883718263405,
        0.05830645599849954,
        0.05641092257855252,
        0.05457622153801693,
        0.052800358554278705,
        0.05108140468639595,
        0.04941749423163282,
        0.04780682265226445,
        0.04624764457034946,
        0.04473827182824151,
        0.043277071612684924,
        0.04186246464040966,
        0.04049292340320983,
        0.03916697047055497,
        0.03788317684784873,
        0.036640160388510035,
        0.035436584258112386,
        0.034271155448874824,
        0.03314262334285354,
        0.03204977832223779,
        0.03099145042520553,
        0.029966508045845535,
        0.02897385667670108,
        0.028012437692537945,
        0.027081227173985187,
        0.02617923476974164,
        0.025305502596083676,
        0.02445910417245144,
        0.023639143391930635,
        0.022844753525485983,
        0.022075096258839858,
        0.02132936076092563,
        0.0206067627828809,
        0.01990654378657917,
        0.019227970101731662,
        0.01857033211062264,
        0.017932943459572224,
        0.017315140296250628,
        0.01671628053199615,
        0.01613574312831724,
        0.015572927406785855,
        0.015027252381555174,
        0.014498156113760022,
        0.013985095087082488,
        0.01348754360378902,
        0.013004993200567763,
        0.012536952083516954,
        0.01208294458165671,
        0.011642510618356739,
        0.011215205200092788,
        0.010800597921963579,
        0.010398272489418865,
        0.010007826255667103,
        0.00962886977424872,
        0.009261026366277732,
        0.008903931701870899,
        0.008557233395299263,
        0.008220590613412213,
        0.007893673696898886,
        0.007576163793966143,
        0.007267752506025995,
        0.00696814154499876,
        0.00667704240185122,
        0.006394176026001281,
        0.006119272515233104,
        0.005852070815777972,
        0.0055923184322276935,
        0.005339771146958166,
        0.005094192748751334,
        0.0048553547703139785,
        0.004623036234401679,
        0.0043970234082657735,
        0.004177109566150564,
        0.003963094759576754,
        0.003754785595155902,
        0.003551995019688979,
        0.0033545421123102334,
        0.003162251883445411,
        0.0029749550803608634,
        0.0027924879990875607,
        0.002614692302510941,
        0.0024414148444245,
        0.0022725074993515766,
        0.0021078269979462544,
        0.0019472347677904518,
        0.001790596779410329,
        0.0016377833973408402,
        0.0014886692360730003,
        0.001343133020723755,
        0.0012010574522736258,
        0.0010623290772224054,
        0.0009268381615180369,
        0.0007944785686186014,
        0.0006651476415519015,
        0.0005387460888416056,
        0.0004151778741731584,
        0.00029435010967689915,
        0.0001761729527097475,
        6.0559506020809416e-05,
        -5.257427881007453e-05,
        -0.00016330969476809152,
        -0.0002717253697373792,
        -0.00037789735387342045,
        -0.00048189920411103974,
        -0.0005838020659019059,
        -0.0006836747522723447,
        -0.0007815838202893466,
        -0.0008775936450196994,
        -0.0009717664910644718,
        -0.0010641625817483106,
        -0.0011548401660404382,
        -0.0012438555832817175,
        -0.0013312633257897286,
        -0.0014171160994113858,
        -0.0015014648820904112,
        -0.0015843589805147407,
        -0.0016658460849068154,
        -0.001745972322017608,
        -0.001824782306383328,
        -0.0019023191899017093,
        float.fromhex("-0x1.0357a0d6d299ap-9"),
        -0.0020537392349289684,
        -0.0021277018107913248,
        -0.002200550202759639,
        -0.00227232093812674,
        -0.0023430493466783534,
        -0.0024127695999520632,
        -0.0024815147492092014,
        -0.002549316762161865,
        -0.002616206558495892,
        -0.0026822140442292483,
        -0.0027473681449440056,
        -0.0028116968379288685,
        -0.002875227183267913,
        -0.0029379853539101405,
        -0.0029999966647532217,
        -0.0030612856007737636,
        -0.003121875844235366,
        -0.0031817903010046738,
        -0.003241051126004704,
        -0.0032996797478337,
        -0.0033576968925768972,
        -0.0034151226068376344,
        -0.003471976280013421,
        -0.003528276665841704,
        -0.0035840419032392894,
        -0.0036392895364585577,
        -0.0036940365345828783,
        -0.0037482993103829026,
        -0.0038020937385546518,
        -0.003855435173359712,
        -0.003908338465687098,
        -0.003960817979555776,
        -0.004012887608076149,
        -0.004064560788888296,
        -0.00411585051909404,
        -0.0041667693696995365,
        -0.004217329499584332,
        -0.0042675426690124895,
        -0.004317420252700756,
        -0.0043669732524583066,
        -0.004416212309412112,
        -0.004465147715831505,
        -0.004513789426565094,
        -0.0045621470701027326,
        -0.004610229959274826,
        -0.004658047101600887,
        -0.004705607209298816,
        -0.004752918708966031,
        -0.004799989750943233,
        -0.0048468282183711684,
        -0.004893441735950491,
        -0.004939837678414434,
        -0.00498602317872372,
        -0.005032005135992797,
        -0.0050777902231562465,
        -0.005123384894383828,
        -0.005168795392252449,
        -0.005214027754683006,
        -0.0052590878216497985,
        -0.005303981241669998,
        -0.005348713478080361,
        -0.005393289815108151,
        -0.0054377153637430635,
        -0.005481995067416618,
        -0.005526133707495375,
        -0.0055701359085940485,
        -0.005614006143714456,
        -0.005657748739215966,
        -0.005701367879623018,
        -0.005744867612275027,
        -0.005788251851823834,
        -0.0058315243845837314,
        -0.005874688872738861,
        -0.005917748858412686,
        -0.005960707767604057,
        -0.006003568913994215,
        -0.006046335502629016,
        -0.006089010633480407,
        -0.0061315973048911695,
        -0.006174098416906718,
        -0.006216516774497665,
        -0.006258855090676756,
        -0.006301115989513593,
        -0.006343302009050541,
        -0.0063854156041230495,
        -0.006427459149087481,
        -0.006469434940459539,
        -0.0065113451994661875,
        -0.006553192074513913,
        -0.006594977643576051,
        -0.006636703916501876,
        -0.006678372837249961,
        -0.006719986286048339,
        -0.006761546081483838,
        -0.006803053982522911,
        -0.0068445116904662364,
        -0.006885920850839223,
        -0.00692728305522054,
        -0.0069685998430106975,
        -0.007009872703142658,
        -0.007051103075736355,
        -0.00709229235369897,
        -0.007133441884272761,
        -0.007174552970532132,
        -0.007215626872831621,
        -0.0072566648102064335,
        -0.007297667961727045,
        -0.007338637467809405,
        -0.007379574431482181,
        -0.007420479919612457,
        -0.007461354964091259,
        -0.007502200562980195,
        -0.007543017681620524,
        -0.007583807253705857,
        -0.007624570182319685,
        -0.007665307340938899,
        -0.0077060195744044135,
        -0.007746707699859963,
        -0.007787372507660124,
        -0.007828014762248564,
        -0.007868635203007516,
        -0.007909234545079372,
        -0.007949813480161369,
        -0.007990372677274211,
        -0.008030912783505498,
        -0.008071434424728768,
        -0.008111938206298994,
        -0.008152424713725244,
        -0.008192894513321319,
        -0.008233348152835045,
        -0.008273786162056936,
        -0.008314209053408912,
        -0.008354617322513698,
        -0.008395011448745576,
        -0.008435391895763075,
        -0.008475759112024184,
        -0.008516113531284685,
        -0.008556455573080168,
        -0.008596785643192197,
        -0.008637104134099242,
        -0.008677411425412791,
        -0.008717707884299198,
        -0.008757993865887666,
        -0.008798269713664871,
        -0.008838535759856669,
        -0.00887879232579725,
        -0.008919039722286217,
        -0.008959278249933953,
        -0.008999508199495649,
        -0.009039729852194426,
        -0.009079943480033801,
        -0.009120149346099955,
        -0.009160347704854084,
        -0.009200538802415153,
        -0.00924072287683338,
        -0.009280900158354779,
        -0.009321070869676998,
        -0.009361235226196783,
        -0.00940139343624934,
        -0.009441545701339833,
        -0.009481692216367299,
        -0.009521833169841232,
        -0.009561968744091036,
        -0.009602099115468662,
        -0.009642224454544546,
        -0.009682344926297163,
        -0.009722460690296347,
        -0.009762571900880614,
        -0.009802678707328667,
        -0.009842781254025258,
        -0.00988287968062165,
        -0.009922974122190804,
        -0.009963064709377446,
        -0.010003151568543263,
        -0.010043234821907318,
        -0.01008331458768185,
        -0.01012339098020365,
        -0.010163464110061093,
        -0.01020353408421704,
        -0.01024360100612769,
        -0.010283664975857545,
        -0.01032372609019061,
        -0.01036378444273792,
        -0.010403840124041584,
        -0.010443893221675386,
        -0.010483943820342099,
        -0.01052399200196761,
        -0.010564037845791952,
        -0.010604081428457365,
        -0.010644122824093452,
        -0.010684162104399573,
        -0.010724199338724483,
        -0.01076423459414343,
        -0.010804267935532665,
        -0.010844299425641548,
        -0.010884329125162264,
        -0.010924357092797283,
        -0.010964383385324569,
        -0.011004408057660679,
        -0.011044431162921805,
        -0.011084452752482776,
        -0.011124472876034148,
        -0.011164491581637438,
        -0.011204508915778507,
        -0.011244524923419243,
        -0.011284539648047494,
        -0.011324553131725413,
        -0.011364565415136193,
    ]
)
U4_CDFK = np.concatenate([np.zeros((9, 1)), np.cumsum(U4_PK, 1)], 1)
U4_CDFK = U4_CDFK / U4_CDFK[:, -1:]
U4_C27 = np.arange(27) // 3
U4_KEEP = 3


class _U4E11a:
    def __init__(self, w_pool, w_prior):
        self.wp, self.wr = (float(w_pool), float(w_prior))
        self.H = np.zeros((9, U4_NB))
        self.T = None
        self.m = 0.0
        self.P = U4_KF_SIG0**2
        self.kt = 1
        self.hist = {}
        self.buf = {}
        self.fw = {}
        self.fin = {}
        self.kf_from = None
        self.dirty = True
        self.cdf = None
        self.scale = None
        self.n = dict(
            iv=0,
            rival=0,
            ours=0,
            late=0,
            drop=0,
            bad=0,
            lvl=0,
            lvl_none=0,
            redo=0,
            build=0,
            build_bad=0,
        )

    @staticmethod
    def _ls(j):
        return U4_LOG_S[min(max(int(j), 1), len(U4_LOG_S)) - 1]

    def _scale(self, j, m):
        return float(np.exp(self._ls(j)) * np.exp(m))

    def advance(self, T):
        T = max(int(T), 1)
        if self.T is not None and T < self.T:
            self.__init__(self.wp, self.wr)
        if self.T is not None and T == self.T:
            return
        if self.T is not None:
            self.finalize(self.T)
        for j in range((0 if self.T is None else self.T) + 1, T + 1):
            f = 0.5 ** (1.0 / (U4_H_EARLY if j <= U4_T_SWITCH else U4_H_LATE))
            self.H *= f
            for k in self.fw:
                self.fw[k] *= f
            self.fw[j] = 1.0
        self._kf_redo()
        while self.kt < T:
            self.hist[self.kt] = (self.m, self.P)
            self._kf_update(self.kt)
            self.kt += 1
            self.P = self.P + U4_KF_Q**2
        self.T = T
        self.dirty = True
        self.n["iv"] += 1
        for d in (self.hist, self.buf, self.fw, self.fin):
            for k in [k for k in d if k < T - U4_KEEP]:
                del d[k]

    def _kf_update(self, j):
        y = self._level(j)
        if y is None:
            self.n["lvl_none"] += 1
            return
        Sv = self.P + U4_KF_R**2
        K = self.P / Sv
        self.m = self.m + K * (y - self.m)
        self.P = (1 - K) * self.P
        self.n["lvl"] += 1

    def _kf_redo(self):
        j0 = self.kf_from
        self.kf_from = None
        if j0 is None or j0 >= self.kt:
            return
        if j0 not in self.hist:
            ks = [k for k in self.hist if k >= j0]
            if not ks:
                return
            j0 = min(ks)
        self.m, self.P = self.hist[j0]
        for j in range(j0, self.kt):
            self.hist[j] = (self.m, self.P)
            self._kf_update(j)
            self.P = self.P + U4_KF_Q**2
        self.n["redo"] += 1
        self.dirty = True

    def _level(self, j):
        rows = self.buf.get(j)
        if not rows:
            return None
        a = np.array(rows, float)
        cell = a[:, 0].astype(int)
        sc = np.exp(self._ls(j)) * U4_EG
        xh = a[:, 2][:, None] / sc[None, :]
        xl = a[:, 1][:, None] / sc[None, :]
        Fh = np.empty(xh.shape)
        Fl = np.empty(xl.shape)
        for k in np.unique(cell):
            mk = cell == k
            Fh[mk] = np.interp(xh[mk], U4_E, U4_CDFK[k])
            Fl[mk] = np.interp(xl[mk], U4_E, U4_CDFK[k])
        lp = np.log(np.maximum(Fh - Fl, U4_FLOOR))
        ll = np.add.reduce(lp, axis=0)
        if not np.isfinite(ll).all():
            return None
        g = int(np.argmax(ll))
        y = float(U4_GRID[g])
        if 0 < g < len(U4_GRID) - 1:
            l0, l1, l2 = (ll[g - 1], ll[g], ll[g + 1])
            den = l0 - 2 * l1 + l2
            d = 0.5 * (l0 - l2) / den if den < 0 else 0.0
            y = y + float(np.clip(d, -0.5, 0.5) * (U4_GRID[1] - U4_GRID[0]))
        return y if math.isfinite(y) else None

    def _build(self):
        tot = self.H.sum(0)
        ts = tot.sum()
        shared = tot / ts if ts > 0 else U4_PK.mean(0)
        post = self.H + self.wp * shared[None, :] + self.wr * U4_PK
        cdf = np.concatenate([np.zeros((9, 1)), np.cumsum(post, 1)], 1)
        cdf = cdf / cdf[:, -1:]
        sc = self._scale(self.T or 1, self.m)
        self.dirty = False
        if np.isfinite(cdf).all() and math.isfinite(sc) and (sc > 0):
            self.cdf, self.scale = (cdf, sc)
            self.n["build"] += 1
        else:
            self.n["build_bad"] += 1

    def ensure(self):
        if self.T is None:
            self.advance(1)
        self._kf_redo()
        if self.dirty or self.cdf is None:
            self._build()
        return (self.cdf, self.scale)

    def finalize(self, j):
        if j not in self.fin and j == self.T:
            self.ensure()
            self.fin[j] = (self.cdf, self.scale)

    def add(self, j, cell, conc, ours):
        if self.T is None or not 0 <= cell < 9 or (not math.isfinite(conc)):
            self.n["bad"] += 1
            return False
        if j > self.T:
            self.n["drop"] += 1
            return False
        if j == self.T:
            self.finalize(j)
        if j not in self.fin or j not in self.fw:
            self.n["drop"] += 1
            return False
        cdfj, scj = self.fin[j]
        w = self.fw[j]
        x = conc / scj
        if ours:
            self.buf.setdefault(j, []).append((cell, -np.inf, conc))
            CR = cdfj[cell]
            Fu = float(np.interp(x, U4_E, CR))
            if Fu > 0:
                pm = np.clip(np.minimum(CR, Fu)[1:] - CR[:-1], 0, None) / Fu
                self.H[cell] += pm * w
            self.n["ours"] += 1
        else:
            sb = int(np.searchsorted(U4_SBE, conc, side="right"))
            self.buf.setdefault(j, []).append(
                (cell, float(U4_LO[sb]), float(U4_HI[sb]))
            )
            b = int(np.searchsorted(U4_E, x, side="left")) - 1
            b = 0 if b < 0 else U4_NB - 1 if b > U4_NB - 1 else b
            self.H[cell, b] += w
            self.n["rival"] += 1
        if j < self.T:
            self.n["late"] += 1
        self.dirty = True
        if j < self.kt:
            self.kf_from = j if self.kf_from is None else min(self.kf_from, j)
        return True


def _u4_pub_snap(self):
    try:
        d = self.__dict__.setdefault("_u4_pub", {})
        iv = int(self.iv or 0)
        d[iv] = self.pub
        for k in [k for k in d if k < iv - U4_KEEP]:
            del d[k]
    except Exception:
        pass


class _U4Base(Dealer):
    pass


class Dealer(_U4Base):
    def _u4_body(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
            self._new_interval(market)
        self._observe(market, boundary=False)
        if U4_E11A:
            _u4_pub_snap(self)
        if self.s7_P is None:
            self._s7_curves()
        q = self._positions(portfolio)
        self._settle_inflight(portfolio)
        hi, lo = self._bounds(q)
        m = self._alpha()
        X = q * self.V @ self.E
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
        oid, ii, dq, cl = ([], [], [], [])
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
        res = np.where(cap_l[ii_a] - hi[ii_a] >= qty_a, np.minimum(res, pa), res)
        res = np.where(cap_s[ii_a] + lo[ii_a] >= qty_a, np.maximum(res, pb), res)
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
        B = a * (fair - res) / fair * 10000.0
        bonus = self._s7_bonus(cells, qty_a, nt)
        EG = self.s7_EG
        price = fair[:, None] * (1.0 + a[:, None] * EG[None, :] * 0.0001)
        tk = self.tick[ii_a][:, None]
        a2 = a[:, None]
        price = a2 * np.ceil(a2 * (price / tk) - 1e-09) * tk
        conc_r = -a2 * (price - fair[:, None]) / fair[:, None] * 10000.0
        u4c = self.__dict__.get("_u4_cdf9") if U4_E11A else None
        if u4c is not None:
            pub_o = self.pub[ii_a]
            pub_o = np.where(np.isfinite(pub_o) & (pub_o > 0.0), pub_o, fair)[:, None]
            conc_s = -a2 * (price - pub_o) / pub_o * 10000.0
            ed = U4_E
            cr = np.clip(conc_s / self.__dict__["_u4_scale"], ed[0], ed[-1])
            kb = np.searchsorted(ed, cr, side="right") - 1
            np.clip(kb, 0, len(ed) - 2, out=kb)
            cdf_s = u4c
            fl = cdf_s.ravel()
            base = (cells // 3 * cdf_s.shape[1])[:, None] + kb
        else:
            ed = self.s7_edges
            cr = np.clip(conc_r, ed[0], ed[-1])
            kb = np.searchsorted(ed, cr, side="right") - 1
            np.clip(kb, 0, len(ed) - 2, out=kb)
            cdf_s = self.s7_cdf
            fl = cdf_s.ravel()
            base = (cells * cdf_s.shape[1])[:, None] + kb
        c_lo = fl[base]
        c_hi = fl[base + 1]
        P_r = c_lo + (cr - ed[kb]) / (ed[kb + 1] - ed[kb]) * (c_hi - c_lo)
        if u4c is not None:
            self.__dict__["_u4_last"] = (conc_s, P_r, cells)
        value = a[:, None] * (price - res[:, None]) * qty_a[:, None] + bonus[:, None]
        obj = value * P_r
        ng = obj.shape[1]
        j = ng - 1 - np.argmax(obj[:, ::-1], axis=1)
        best = obj[np.arange(len(ii)), j]
        px = price[np.arange(len(ii)), j]
        fin_l = None
        if SAFE_ROW_ISOLATE and (
            not (np.isfinite(best).all() and np.isfinite(px).all())
        ):
            fin = np.isfinite(best) & np.isfinite(px)
            best = np.where(fin, best, -1.0)
            px = np.where(fin, px, 0.0)
            fin_l = fin.tolist()
            _safe_count(self, "rows_isolated", int((~fin).sum()))
        cells_l = cells.tolist()
        nt_l = nt.tolist()
        B_l = B.tolist()
        er_l = conc_r[np.arange(len(ii)), j].tolist()
        cur_sample = self.s7_cur_sample
        for k, o in enumerate(oid):
            if fin_l is None or fin_l[k]:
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
        if SAFE_QUOTE_EXC_SCRUB:
            s7_q_live, qmap_live = (s7_q, qmap)
            s7_q, qmap = ({}, {})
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
                hi_l[i] + up_l[i] + d <= cap_l_l[i]
                if d > 0.0
                else lo_l[i] - dn_l[i] + d >= -cap_s_l[i]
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
                    (abs(gq_l[gi] + w * d) < abs(gq_l[gi]) for gi, w in gp_i)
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
                floor(px_l[k] / t + 1e-09) * t
                if d > 0.0
                else ceil(px_l[k] / t - 1e-09) * t
            )
            if p <= 0.0:
                out[o] = None
                continue
            out[o] = round(p, 10)
            jk = j_l[k]
            e = er_l[k]
            legs = 0.0 if bonus_l[k] <= 0.0 else 1.0
            s7_q[o] = (cells_l[k], e, B_l[k], nt_l[k], legs, int(qty_l[k]))
            jj = jk - eg_off
            jj = 0 if jj < 0 else 65 if jj > 65 else jj
            lq.append((i, d, jj, cl[k]))
            if c_live:
                qmap[o] = (jj, cl[k])
        if SAFE_QUOTE_EXC_SCRUB:
            s7_q_live.update(s7_q)
            if qmap:
                qmap_live.update(qmap)
        self.pend_up = np.array(up_l)
        self.pend_dn = np.array(dn_l)
        self.lq = lq
        return out

    def _u4_core(self):
        c = self.__dict__.get("_u4")
        if c is None:
            c = self.__dict__["_u4"] = _U4E11a(self.s7c["w_pool"], self.s7c["w_prior"])
        return c

    def _u4_fail(self, where):
        n = self.__dict__.setdefault("_u4_err", {})
        n[where] = n.get(where, 0) + 1

    def u4_state(self):
        c = self.__dict__.get("_u4")
        return dict(
            U4_E11A=bool(U4_E11A),
            n=dict(c.n) if c else {},
            T=c.T if c else None,
            m=c.m if c else None,
            scale=c.scale if c else None,
            err=dict(self.__dict__.get("_u4_err") or {}),
        )

    def _u4_publish(self):
        c = self._u4_core()
        if c.T is None:
            c.advance(int(self.iv or 0) or 1)
        cdf, sc = c.ensure()
        cdf27 = cdf[U4_C27]
        edges = U4_E * sc
        conc = -self.s7_EG
        s7_P = np.stack([np.interp(conc, edges, cdf27[k]) for k in range(27)])
        gr27 = np.array([float(np.interp(0.5, cdf27[k], edges)) for k in range(27)])
        self.s7_cdf = cdf27
        self.s7_edges = edges
        self.s7_P = s7_P
        self.s7_gr27 = gr27
        self._s7_eg_l = self.s7_EG.tolist()
        self.__dict__["_u4_cdf9"] = cdf
        self.__dict__["_u4_scale"] = sc

    def _s7_curves(self):
        if not U4_E11A:
            return super()._s7_curves()
        try:
            self._u4_publish()
        except Exception:
            self._u4_fail("curves")
            if self.__dict__.get("_u4_cdf9") is None:
                return super()._s7_curves()

    def _s7_interval(self):
        if U4_E11A:
            try:
                self._u4_core().advance(int(self.iv or 0))
            except Exception:
                self._u4_fail("interval")
        return super()._s7_interval()

    def _s7_quote(self, orders, market, portfolio):
        if not U4_E11A:
            return super()._s7_quote(orders, market, portfolio)
        c = self.__dict__.get("_u4")
        if c is not None and (c.dirty or c.kf_from is not None):
            try:
                self._u4_publish()
            except Exception:
                self._u4_fail("publish")
        if self.pt_need_plan:
            self.pt_need_plan = False
            try:
                self._pts_plan()
            except Exception:
                pass
        return self._u4_body(orders, market, portfolio)

    def _s7_result(self, r):
        if not U4_E11A:
            return super()._s7_result(r)
        o = r.get("order_id")
        mine = self.s7_q.get(o)
        meta = self.s7_meta.get(o)
        out = super()._s7_result(r)
        try:
            self._u4_result(r, mine, meta)
        except Exception:
            self._u4_fail("result")
        return out

    def _u4_result(self, r, mine, meta):
        i = self.idx.get(r.get("product_id"))
        px = r.get("price")
        if i is None or px is None or (not r.get("winner")):
            return
        side = r.get("side")
        if side is None and self.s7c["meta_fix"] and meta:
            side = meta[0]
        c = self._u4_core()
        if side not in ("BUY", "SELL"):
            c.n["bad"] += 1
            return
        j = r.get("interval_id")
        j = int(j) if j is not None else int(self.iv or 0)
        pub = self.__dict__.get("_u4_pub", {}).get(j)
        if pub is None:
            pub = self.pub
        p = float(pub[i])
        px = float(px)
        if not (math.isfinite(p) and p > 0.0 and math.isfinite(px)):
            c.n["bad"] += 1
            return
        conc = (p - px if side == "BUY" else px - p) / p * 10000.0
        if r.get("traded"):
            if mine is None:
                return
            c.add(j, int(mine[0]) // 3, conc, True)
        else:
            snap = self.__dict__.get("_fair_q", {}).get(j)
            fair = (
                snap if snap is not None and len(snap) == len(self.fair) else self.fair
            )
            if self.s7_terc is None:
                self._s7_cell(i, 1.0, 0)
            fi = float(fair[i])
            qty = float(r.get("quantity") or 0.0)
            t = 0 if fi < self._s7_t0 else 1 if fi < self._s7_t1 else 2
            qi = 0 if qty <= 2 else 1 if qty <= 4 else 2
            c.add(j, qi * 3 + t, conc, False)


SLICE_FULL = True
ACTION_CAP_OFF = True
W6_CUSTFILL_FIX = True


def _cfc(self, k, v=1):
    c = self.__dict__.get("_cfn")
    if c is None:
        c = self.__dict__["_cfn"] = {}
    c[k] = c.get(k, 0) + v


class _CFBase(Dealer):
    pass


class Dealer(_CFBase):
    def cf_state(self):
        return dict(
            W6_CUSTFILL_FIX=bool(W6_CUSTFILL_FIX),
            n=dict(self.__dict__.get("_cfn") or {}),
            last=self.__dict__.get("_cf_last"),
        )

    def quote(self, orders, market, portfolio):
        if not W6_CUSTFILL_FIX:
            return super().quote(orders, market, portfolio)
        try:
            res = self._cf_reserve(market, portfolio)
        except Exception:
            res = None
            _cfc(self, "reserve_fail")
        self.__dict__["_cf_res"] = res
        try:
            out = super().quote(orders, market, portfolio)
        finally:
            self.__dict__["_cf_res"] = None
        try:
            self._cf_record(orders, market, out)
        except Exception:
            _cfc(self, "record_fail")
        return out

    def _bounds(self, q):
        hi, lo = super()._bounds(q)
        r = self.__dict__.get("_cf_res")
        if r is not None and W6_CUSTFILL_FIX:
            _cfc(self, "bounds_widened")
            return (hi + r[0], lo - r[1])
        return (hi, lo)

    def _cf_reserve(self, market, portfolio):
        pi, mi = (portfolio.get("interval_id"), market.get("interval_id"))
        if pi is None or mi is None or market.get("closing"):
            return None
        pi, mi = (int(pi), int(mi))
        book = self.__dict__.setdefault("_cf_book", {})
        for k in [k for k in book if k < min(pi, mi)]:
            del book[k]
        if pi >= mi:
            return None
        _cfc(self, "stale_calls")
        rows = [x for k in range(pi, mi) for x in (book.get(k) or {}).values()]
        if not rows:
            return None
        n = len(self.pub)
        up = np.zeros(n)
        dn = np.zeros(n)
        for i, d in rows:
            if d > 0.0:
                up[i] += d
            else:
                dn[i] -= d
        _cfc(self, "reserved_calls")
        self.__dict__["_cf_last"] = dict(
            market_iv=mi,
            portfolio_iv=pi,
            rfqs=len(rows),
            buy_units=float(up.sum()),
            sell_units=float(dn.sum()),
        )
        return (up, dn)

    def _cf_record(self, orders, market, out):
        mi = market.get("interval_id")
        if mi is None or not isinstance(out, dict) or (not out) or (not self.ready):
            return
        book = self.__dict__.setdefault("_cf_book", {})
        cur = book.setdefault(int(mi), {})
        idx = self.idx
        for o in orders:
            oid = o.get("order_id")
            if oid is None or out.get(oid) is None or oid in cur:
                continue
            i = idx.get(o.get("product_id"))
            qty = float(o.get("quantity") or 0.0)
            if i is None or not qty > 0.0:
                continue
            cur[oid] = (int(i), -qty if o.get("side") == "BUY" else qty)


SP_LADDER_CAP = True
SP_ROOM_EXIT = True


def _spc(self, k):
    c = self.__dict__.get("_spn")
    if c is None:
        c = self.__dict__["_spn"] = {}
    c[k] = c.get(k, 0) + 1


def _sp_cuts(cnt, over):
    tot = sum(cnt.values())
    if over >= tot:
        return {p: c for p, c in cnt.items() if c > 0}
    lo, hi = (0, max(cnt.values()))
    while lo < hi:
        mid = (lo + hi) // 2
        if sum((c - mid for c in cnt.values() if c > mid)) <= over:
            hi = mid
        else:
            lo = mid + 1
    lev = lo
    cut = {p: c - lev for p, c in cnt.items() if c > lev}
    r = over - sum(cut.values())
    if r > 0:
        at = sorted((p for p, c in cnt.items() if c >= lev))
        for p in at[len(at) - r :]:
            cut[p] = cut.get(p, 0) + 1
    return cut


class _SPBase(Dealer):
    pass


class Dealer(_SPBase):
    def sp_state(self):
        return dict(
            SP_LADDER_CAP=bool(SP_LADDER_CAP),
            SP_ROOM_EXIT=bool(SP_ROOM_EXIT),
            n=dict(self.__dict__.get("_spn") or {}),
        )

    def _p73_split(self, triples):
        if not SP_LADDER_CAP:
            return super()._p73_split(triples)
        try:
            return self._sp_split(triples)
        except Exception:
            _spc(self, "ladder_fallback")
            return super()._p73_split(triples)

    def _sp_split(self, triples):
        up, dn = self._p73_edges()
        rows = []
        cnt = {}
        n_tot = 0
        for p, sd, x, lp in triples:
            xf = float(x)
            if lp is None or xf < 1.0:
                rows.append((p, sd, xf, lp, -1))
                n_tot += 1
                continue
            lpx = self._p73_lp(p, sd, up, dn)
            k = int(round(xf))
            rows.append((p, sd, 1.0, lpx, k))
            if k > 0:
                n_tot += k
                cnt[p] = cnt.get(p, 0) + k
        keep = None
        if n_tot > P73_ITEM_CAP:
            cut = _sp_cuts(cnt, n_tot - P73_ITEM_CAP)
            keep = {p: c - cut.get(p, 0) for p, c in cnt.items()}
            ncut = sum(cut.values())
        res = []
        for p, sd, xf, lp, k in rows:
            if k < 0:
                res.append((p, sd, xf, lp))
                continue
            if keep is not None:
                kp = keep.get(p, 0)
                if k > kp:
                    k = kp
                keep[p] = kp - k
            if k > 0:
                t = (p, sd, 1.0, lp)
                res.extend((t for _ in range(k)))
        if keep is not None:
            self.capst["p73_cut"] = self.capst.get("p73_cut", 0) + ncut
        return res

    def _w6_group_room(self, q, sl):
        if not SP_ROOM_EXIT:
            return super()._w6_group_room(q, sl)
        return self._sp_group_room(q, sl)

    def _sp_group_room(self, q, sl):
        G = self.G
        cap_l, cap_s, gcap = self._caps(bool(getattr(self, "closing_now", False)))
        fix = self.__dict__.get("_w6_fix")
        fix = (
            np.zeros(len(q))
            if fix is None or np.shape(fix) != np.shape(q)
            else np.asarray(fix, float)
        )
        q0 = q - fix
        hi, lo = self._bounds(q0)
        hiB = hi + np.maximum(fix, 0.0)
        loB = lo + np.minimum(fix, 0.0)
        pu = self.pend_up if self.pend_up is not None else np.zeros(len(q))
        pdn = self.pend_dn if self.pend_dn is not None else np.zeros(len(q))
        rb = np.maximum(np.floor(cap_l - hiB - pu + 1e-09), 0.0)
        rs = np.maximum(np.floor(cap_s + loB - pdn + 1e-09), 0.0)
        cut_p = (sl > rb) | (sl < -rs)
        if cut_p.any():
            sl = np.where(sl > 0, np.minimum(sl, rb), np.maximum(sl, -rs))
            self.__dict__["_w6n"]["rc_pcut"] = self.__dict__["_w6n"].get(
                "rc_pcut", 0
            ) + int(cut_p.sum())
        base_up = G @ hiB + G @ pu
        base_dn = G @ loB - G @ pdn
        for _ in range(int(np.count_nonzero(sl)) + 1):
            up = base_up + G @ np.maximum(sl, 0.0)
            dn = base_dn + G @ np.minimum(sl, 0.0)
            over_up = up - gcap
            over_dn = -gcap - dn
            bad = np.nonzero((over_up > 1e-09) | (over_dn > 1e-09))[0]
            if not len(bad):
                return sl
            _n0 = self.__dict__["_w6n"]["rc_cut"]
            for gi in bad:
                for sgn, excess in ((1.0, over_up[gi]), (-1.0, over_dn[gi])):
                    if excess <= 1e-09:
                        continue
                    for i in sorted(
                        np.nonzero((np.sign(sl) == sgn) & (G[gi] > 0))[0],
                        key=lambda i: -abs(G[gi, i] * sl[i]),
                    ):
                        if excess <= 1e-09:
                            break
                        w = G[gi, i]
                        cut = min(abs(sl[i]), math.ceil(excess / w))
                        sl[i] -= sgn * cut
                        excess -= cut * w
                        self.__dict__["_w6n"]["rc_cut"] += 1
            if self.__dict__["_w6n"]["rc_cut"] == _n0:
                break
        up = base_up + G @ np.maximum(sl, 0.0)
        dn = base_dn + G @ np.minimum(sl, 0.0)
        for sgn, viol in ((1.0, up - gcap > 1e-09), (-1.0, -gcap - dn > 1e-09)):
            for gi in np.nonzero(viol)[0]:
                m = (np.sign(sl) == sgn) & (G[gi] > 0)
                if m.any():
                    sl[m] = 0.0
                    self.__dict__["_w6n"]["rc_final"] += 1
        return sl


DLK_KEEP_PEND = True


def _dlkc(self, k):
    c = self.__dict__.get("_dlkn")
    if c is None:
        c = self.__dict__["_dlkn"] = {}
    c[k] = c.get(k, 0) + 1


class _DLKBase(Dealer):
    pass


class Dealer(_DLKBase):
    def dlk_state(self):
        f = self.__dict__.get("_dlk_floor")
        return dict(
            DLK_KEEP_PEND=bool(DLK_KEEP_PEND),
            n=dict(self.__dict__.get("_dlkn") or {}),
            floor=None
            if f is None
            else dict(interval=f[0], up=float(f[1].sum()), dn=float(f[2].sum())),
        )

    def _dlk_release(self, portfolio):
        f = self.__dict__.get("_dlk_floor")
        if f is None:
            return
        pi = (portfolio or {}).get("interval_id")
        if f[0] is not None and pi is not None and (int(pi) > f[0]):
            self.__dict__["_dlk_floor"] = None
            _dlkc(self, "released")

    def quote(self, orders, market, portfolio):
        if not DLK_KEEP_PEND or PEND_MAX_SINCE_MATCH:
            return super().quote(orders, market, portfolio)
        if market.get("closing"):
            self.__dict__["_dlk_floor"] = None
            return super().quote(orders, market, portfolio)
        try:
            self._dlk_release(portfolio)
            dl = self.__dict__.get("dl_st")
            n0 = dl.get("quotes_cut", 0) if isinstance(dl, dict) else None
            pu0, pd0 = (self.pend_up, self.pend_dn)
            pu0 = None if pu0 is None else np.array(pu0, dtype=float)
            pd0 = None if pd0 is None else np.array(pd0, dtype=float)
        except Exception:
            n0 = pu0 = pd0 = None
            _dlkc(self, "pre_fail")
        out = super().quote(orders, market, portfolio)
        if n0 is None:
            return out
        try:
            if self.dl_st.get("quotes_cut", 0) > n0:
                _dlkc(self, "cuts")
                if pu0 is not None and pd0 is not None and (len(pu0) == len(pd0)):
                    f = self.__dict__.get("_dlk_floor")
                    if f is not None and len(f[1]) == len(pu0):
                        pu0 = np.maximum(pu0, f[1])
                        pd0 = np.maximum(pd0, f[2])
                    iv = market.get("interval_id")
                    self.__dict__["_dlk_floor"] = (
                        None if iv is None else int(iv),
                        pu0,
                        pd0,
                    )
            f = self.__dict__.get("_dlk_floor")
            if f is not None:
                pu, pd = (self.pend_up, self.pend_dn)
                if (
                    pu is None
                    or pd is None
                    or len(pu) != len(f[1])
                    or (len(pd) != len(f[2]))
                ):
                    self.pend_up, self.pend_dn = (f[1].copy(), f[2].copy())
                else:
                    self.pend_up = np.maximum(np.asarray(pu, dtype=float), f[1])
                    self.pend_dn = np.maximum(np.asarray(pd, dtype=float), f[2])
                _dlkc(self, "kept")
                if f[0] is None:
                    self.__dict__["_dlk_floor"] = None
        except Exception:
            _dlkc(self, "post_fail")
        return out


PEND_MAX_SINCE_MATCH = True


def _pmsc(self, k):
    c = self.__dict__.get("_pmsn")
    if c is None:
        c = self.__dict__["_pmsn"] = {}
    c[k] = c.get(k, 0) + 1


class _PMSBase(Dealer):
    pass


class Dealer(_PMSBase):
    def pms_state(self):
        return dict(
            PEND_MAX_SINCE_MATCH=bool(PEND_MAX_SINCE_MATCH),
            n=dict(self.__dict__.get("_pmsn") or {}),
            held=sorted((self.__dict__.get("_pms_book") or {}).keys()),
        )

    def quote(self, orders, market, portfolio):
        if not PEND_MAX_SINCE_MATCH:
            return super().quote(orders, market, portfolio)
        mi, pi = (market.get("interval_id"), (portfolio or {}).get("interval_id"))
        if market.get("closing") or mi is None or pi is None:
            self.__dict__["_pms_book"] = {}
            return super().quote(orders, market, portfolio)
        out = super().quote(orders, market, portfolio)
        try:
            mi, pi = (int(mi), int(pi))
            book = self.__dict__.get("_pms_book")
            if book is None:
                book = self.__dict__["_pms_book"] = {}
            for k in [k for k in book if k < pi]:
                del book[k]
                _pmsc(self, "released")
            pu, pd = (self.pend_up, self.pend_dn)
            if pu is None or pd is None:
                return out
            pu = np.asarray(pu, dtype=float)
            pd = np.asarray(pd, dtype=float)
            if len(pu) != len(pd):
                return out
            cur = book.get(mi)
            if cur is not None and len(cur[0]) == len(pu):
                book[mi] = (np.maximum(cur[0], pu), np.maximum(cur[1], pd))
            else:
                book[mi] = (pu.copy(), pd.copy())
            up, dn = (pu.copy(), pd.copy())
            for k, (bu, bd) in book.items():
                if len(bu) == len(up):
                    up = np.maximum(up, bu)
                    dn = np.maximum(dn, bd)
            if (up > pu).any() or (dn > pd).any():
                _pmsc(self, "raised")
            self.pend_up, self.pend_dn = (up, dn)
            _pmsc(self, "calls")
        except Exception:
            _pmsc(self, "fail")
        return out


CLOSING_FIX = True


def _clc(self, k, v=1):
    c = self.__dict__.get("_cln")
    if c is None:
        c = self.__dict__["_cln"] = {}
    c[k] = c.get(k, 0) + v


def _cl_step(k, fee, span):
    try:
        k = float(k)
        fee = float(fee)
        span = int(span)
        if not (math.isfinite(k) and k > 0.0 and math.isfinite(fee) and (fee >= 0.0)):
            return 1
        s = 1
        while s < span:
            m = s + 1
            mean = (
                math.exp(1.0 / k) * math.expm1(m / k) / (m * math.expm1(1.0 / k)) - 1.0
            )
            if mean > fee:
                break
            s = m
        return s
    except Exception:
        return 1


class _CLBase(Dealer):
    pass


class Dealer(_CLBase):
    def cl_state(self):
        return dict(
            CLOSING_FIX=bool(CLOSING_FIX),
            n=dict(self.__dict__.get("_cln") or {}),
            last=self.__dict__.get("_cl_last"),
        )

    def _setup(self, market):
        super()._setup(market)
        if CLOSING_FIX:
            try:
                self._cl_prep(market)
            except Exception:
                self.__dict__["_cl_s"] = None
                _clc(self, "prep_fail")

    def _cl_prep(self, market):
        span = np.maximum(self.imax_l - self.smax_l, self.imax_s - self.smax_s)
        s = np.array(
            [_cl_step(self.k[i], self.fee[i], span[i]) for i in range(len(self.k))],
            float,
        )
        sg = np.abs(self.G) @ s if len(self.g_int) else np.zeros(0)
        gp = [
            float(g.get("breach_penalty_per_unit") or 0.0)
            for g in market.get("groups") or []
        ]
        self.__dict__["_cl_gpen"] = (
            np.array(gp, float) if len(gp) == len(self.g_int) else None
        )
        self.__dict__["_cl_sg"] = sg
        self.__dict__["_cl_s"] = s
        nG, nP = self.G.shape
        pg = [[] for _ in range(nP)]
        gm = [[] for _ in range(nG)]
        mw = [0.0] * nG
        if nG:
            nz_g, nz_p = np.nonzero(self.G)
            for gi, pi_ in zip(nz_g.tolist(), nz_p.tolist()):
                w = float(self.G[gi, pi_])
                pg[pi_].append((gi, w))
                gm[gi].append(pi_)
                aw = abs(w)
                if aw > mw[gi]:
                    mw[gi] = aw
        self.__dict__["_cl_adj"] = ([tuple(x) for x in pg], [tuple(x) for x in gm], mw)

    def cl_hard_caps(self):
        e = QM0_LIMIT_EPS
        return (
            np.minimum(self.imax_l, self.mrisk) + e,
            np.minimum(self.imax_s, self.mrisk) + e,
            np.minimum(self.g_int, self.g_risk) + e,
        )

    def _caps(self, closing):
        if not CLOSING_FIX:
            return super()._caps(closing)
        try:
            s = self.__dict__.get("_cl_s")
            if s is None:
                raise ValueError("no steps")
            if closing:
                _clc(self, "caps_closing")
                return super()._caps(closing)
            left = max(self.n_intervals - self.iv, 0)
            lo = self.smax_l + 1.0 * (self.imax_l - self.smax_l)
            so = self.smax_s + 1.0 * (self.imax_s - self.smax_s)
            go = self.g_ses + 1.0 * (self.g_int - self.g_ses)
            lo = np.minimum(lo, self.smax_l + s * left)
            so = np.minimum(so, self.smax_s + s * left)
            go = np.minimum(go, self.g_ses + self.__dict__["_cl_sg"] * left)
            cap_l = np.minimum(lo, self.mrisk) - self.margin
            cap_s = np.minimum(so, self.mrisk) - self.margin
            gcap = np.minimum(go, self.g_risk) - self.margin
            if QM0_ON and U3_QM0 and self.__dict__.get("_qm0_q"):
                _u3c(self, "qm0_caps")
                e = self.margin + QM0_LIMIT_EPS
                return (cap_l + e, cap_s + e, gcap + e)
            return (cap_l, cap_s, gcap)
        except Exception:
            _clc(self, "caps_fail")
            return super()._caps(closing)

    def hedge(self, market, portfolio):
        if CLOSING_FIX:
            try:
                if market.get("closing"):
                    self.pend_up = self.pend_dn = None
                self.__dict__["_cl_guard"] = (
                    self._breaches(portfolio) >= self.breach_guard
                )
            except Exception:
                self.__dict__["_cl_guard"] = True
        return super().hedge(market, portfolio)

    def _limit_trades(self, q, cap_l, cap_s, gcap, closing):
        if not CLOSING_FIX or not closing:
            return super()._limit_trades(q, cap_l, cap_s, gcap, closing)
        try:
            if self.gross or self.__dict__.get("_cl_gpen") is None:
                raise ValueError("solver inputs missing")
            out = self._cl_solve(np.asarray(q, float))
            if self.__dict__.get("_w6_in_hedge"):
                self.__dict__["_w6_fix"] = np.array(out, float)
            return out
        except Exception:
            _clc(self, "solve_fail")
            return super()._limit_trades(q, cap_l, cap_s, gcap, closing)

    def _cl_penalty(self, x):
        pe = np.maximum(x - self.smax_l, 0.0) + np.maximum(-self.smax_s - x, 0.0)
        tot = float(np.nansum(self.pen * pe))
        if len(self.g_int):
            tot += float(
                np.nansum(
                    self.__dict__["_cl_gpen"]
                    * np.maximum(np.abs(self.G @ x) - self.g_ses, 0.0)
                )
            )
        return tot

    def _cl_solve(self, q):
        n = len(q)
        Gm = self.G
        nG = len(self.g_ses)
        neg_e = -QM0_LIMIT_EPS
        inf = math.inf
        El, Es, L = (self.smax_l, self.smax_s, self.g_ses)
        pen = np.where(np.isfinite(self.pen), self.pen, 0.0)
        gpen = np.where(
            np.isfinite(self.__dict__["_cl_gpen"]), self.__dict__["_cl_gpen"], 0.0
        )
        Hl, Hs, Hg = self.cl_hard_caps()
        pub = np.asarray(self.pub, float)
        k = np.asarray(self.k, float)
        fee = np.asarray(self.fee, float)
        gq = Gm @ q if nG else np.zeros(0)
        v = gq.tolist()
        up = gq.tolist()
        dn = gq.tolist()
        lim_up = np.maximum(Hg, gq).tolist() if nG else []
        lim_dn = np.minimum(-Hg, gq).tolist() if nG else []
        lim_hi_a = np.maximum(Hl, q)
        lim_lo_a = np.minimum(-Hs, q)
        if self.__dict__.get("_cl_guard", True):
            lim_hi_a = np.minimum(lim_hi_a, np.abs(q))
            lim_lo_a = np.maximum(lim_lo_a, -np.abs(q))
        lim_hi = lim_hi_a.tolist()
        lim_lo = lim_lo_a.tolist()
        q_l = q.tolist()
        d_l = [0.0] * n
        El_l = El.tolist()
        Es_l = Es.tolist()
        pen_l = pen.tolist()
        L_l = L.tolist()
        gpen_l = gpen.tolist()
        pub_l = pub.tolist()
        k_l = k.tolist()
        fee_l = fee.tolist()
        inv_k_l = np.where(k != 0.0, 1.0 / np.where(k != 0.0, k, 1.0), inf).tolist()
        fp_l = (1.0 + fee).tolist()
        fm_l = (1.0 - fee).tolist()
        exp_ = math.exp
        isfin = math.isfinite
        fabs = abs
        nn_dc = [
            bool(
                pub_l[i] >= 0.0
                and fee_l[i] >= 0.0
                and (k_l[i] > 0.0)
                and isfin(pub_l[i])
                and isfin(fee_l[i])
                and isfin(k_l[i])
            )
            for i in range(n)
        ]
        gex = [max(fabs(v[gi]) - L_l[gi], 0.0) for gi in range(nG)]
        adj = self.__dict__.get("_cl_adj")
        if adj is None or len(adj[0]) != n or len(adj[1]) != nG:
            pg = [[] for _ in range(n)]
            gm = [[] for _ in range(nG)]
            mw = [0.0] * nG
            if nG:
                nz_g, nz_p = np.nonzero(Gm)
                for gi, pi_ in zip(nz_g.tolist(), nz_p.tolist()):
                    w = float(Gm[gi, pi_])
                    pg[pi_].append((gi, w))
                    gm[gi].append(pi_)
                    aw = fabs(w)
                    if aw > mw[gi]:
                        mw[gi] = aw
            p_grps, g_mems, max_w = ([tuple(x) for x in pg], [tuple(x) for x in gm], mw)
        else:
            p_grps, g_mems, max_w = adj
        dp_l = [inf] * n
        dm_l = [inf] * n
        dcp = [0.0] * n
        dcm = [0.0] * n
        heap = []
        heappush = heapq.heappush
        heappop = heapq.heappop

        def eval_prod(i):
            di = d_l[i]
            xi = q_l[i] + di
            el = El_l[i]
            es = Es_l[i]
            pe0 = (xi - el if xi > el else 0.0) + (-es - xi if -es > xi else 0.0)
            grps = p_grps[i]
            if pe0 <= 0.0 and di == 0.0:
                is_c = False
                for gi, _ in grps:
                    if gex[gi] > 0.0:
                        is_c = True
                        break
                if not is_c:
                    dp_l[i] = inf
                    dm_l[i] = inf
                    return
            pe_i = pen_l[i]
            lhi = lim_hi[i]
            llo = lim_lo[i]
            pi_ = pub_l[i]
            ik = inv_k_l[i]
            nni = nn_dc[i]
            xp = xi + 1.0
            valp = inf
            if llo <= xp <= lhi:
                pe1 = (xp - el if xp > el else 0.0) + (-es - xp if -es > xp else 0.0)
                dP = pe_i * (pe1 - pe0)
                if grps:
                    ok = True
                    dG = 0.0
                    for gi, w in grps:
                        co = w * di
                        cn = co + w
                        if (
                            up[gi]
                            + (cn if cn > 0.0 else 0.0)
                            - (co if co > 0.0 else 0.0)
                            > lim_up[gi]
                        ):
                            ok = False
                            break
                        if (
                            dn[gi]
                            + (cn if cn < 0.0 else 0.0)
                            - (co if co < 0.0 else 0.0)
                            < lim_dn[gi]
                        ):
                            ok = False
                            break
                        vg = fabs(v[gi] + w) - L_l[gi]
                        dG += gpen_l[gi] * ((vg if vg > 0.0 else 0.0) - gex[gi])
                else:
                    ok = True
                    dG = 0.0
                if ok and (not nni or di < 0.0 or dP + dG < neg_e):
                    try:
                        dc = (
                            pi_ * (exp_((di + 1.0) * ik) * fp_l[i] - 1.0)
                            if di >= 0.0
                            else -pi_ * (1.0 - exp_(di * ik) * fm_l[i])
                        )
                    except OverflowError:
                        dc = inf
                    vv = dP + dG + dc
                    if vv < neg_e and isfin(vv):
                        valp = vv
                        dcp[i] = dc
            dp_l[i] = valp
            if valp < neg_e:
                heappush(heap, (valp, 0, i))
            xm = xi - 1.0
            valm = inf
            if llo <= xm <= lhi:
                pe1 = (xm - el if xm > el else 0.0) + (-es - xm if -es > xm else 0.0)
                dP = pe_i * (pe1 - pe0)
                if grps:
                    ok = True
                    dG = 0.0
                    for gi, w in grps:
                        co = w * di
                        cn = co - w
                        if (
                            up[gi]
                            + (cn if cn > 0.0 else 0.0)
                            - (co if co > 0.0 else 0.0)
                            > lim_up[gi]
                        ):
                            ok = False
                            break
                        if (
                            dn[gi]
                            + (cn if cn < 0.0 else 0.0)
                            - (co if co < 0.0 else 0.0)
                            < lim_dn[gi]
                        ):
                            ok = False
                            break
                        vg = fabs(v[gi] - w) - L_l[gi]
                        dG += gpen_l[gi] * ((vg if vg > 0.0 else 0.0) - gex[gi])
                else:
                    ok = True
                    dG = 0.0
                if ok and (not nni or di > 0.0 or dP + dG < neg_e):
                    try:
                        dc = (
                            pi_ * (1.0 - exp_((di - 1.0) * ik) * fm_l[i])
                            if di <= 0.0
                            else -pi_ * (exp_(di * ik) * fp_l[i] - 1.0)
                        )
                    except OverflowError:
                        dc = inf
                    vv = dP + dG + dc
                    if vv < neg_e and isfin(vv):
                        valm = vv
                        dcm[i] = dc
            dm_l[i] = valm
            if valm < neg_e:
                heappush(heap, (valm, 1, i))

        pen0 = self._cl_penalty(q)
        for i in range(n):
            eval_prod(i)
        cost = 0.0
        it = 0
        while heap:
            val, sbit, j = heappop(heap)
            if sbit == 0:
                if dp_l[j] != val:
                    continue
                sg = 1.0
                dcj = dcp[j]
            else:
                if dm_l[j] != val:
                    continue
                sg = -1.0
                dcj = dcm[j]
            dj = d_l[j]
            djn = dj + sg
            d_l[j] = djn
            cost += dcj
            it += 1
            dirty = None
            for gi, w in p_grps[j]:
                co = w * dj
                cn = w * djn
                u0 = up[gi]
                d0 = dn[gi]
                v0 = v[gi]
                u1 = u0 + (cn if cn > 0.0 else 0.0) - (co if co > 0.0 else 0.0)
                d1 = d0 + (cn if cn < 0.0 else 0.0) - (co if co < 0.0 else 0.0)
                v1 = v0 + sg * w
                up[gi] = u1
                dn[gi] = d1
                v[gi] = v1
                Li = L_l[gi]
                vg = fabs(v1) - Li
                gex[gi] = vg if vg > 0.0 else 0.0
                mw = max_w[gi] + 1e-09
                av0 = fabs(v0)
                av1 = fabs(v1)
                slope_same = (
                    av0 > Li + mw
                    and av1 > Li + mw
                    and (v0 * v1 > 0.0)
                    or (av0 < Li - mw and av1 < Li - mw)
                )
                lu = lim_up[gi]
                ld = lim_dn[gi]
                hard_same = (
                    u0 < lu - mw and u1 < lu - mw or (u0 > lu + mw and u1 > lu + mw)
                ) and (d0 > ld + mw and d1 > ld + mw or (d0 < ld - mw and d1 < ld - mw))
                if not (slope_same and hard_same):
                    if dirty is None:
                        dirty = {j}
                    dirty.update(g_mems[gi])
            if dirty is None:
                eval_prod(j)
            else:
                for i in dirty:
                    eval_prod(i)
        d = np.array(d_l, dtype=float)
        pen1 = self._cl_penalty(q + d)
        self.__dict__["_cl_last"] = dict(
            iv=int(self.iv or 0),
            pen_before=pen0,
            pen_after=pen1,
            cost=cost,
            lots=float(np.abs(d).sum()),
            items=int(np.count_nonzero(d)),
            steps=it,
        )
        _clc(self, "solve")
        _clc(self, "solve_lots", float(np.abs(d).sum()))
        return d


LAGLOG = True


def _llg_d(self):
    d = self.__dict__.get("_llg")
    if d is None:
        d = self.__dict__["_llg"] = dict(
            cur=None,
            rows=[],
            acc=[0, 0, 0.0, 0.0, 0],
            tot=dict(
                ivs=0,
                lag_ivs=0,
                sends=0,
                lag_sends=0,
                full=0,
                sliced=0,
                lag_full=0,
                lag_sliced=0,
            ),
        )
    return d


def _llg_lots(out):
    lots = 0.0
    if isinstance(out, dict):
        out = [out]
    if not isinstance(out, (list, tuple)):
        return lots
    for a in out:
        if isinstance(a, dict):
            if a.get("type") == "trades":
                for t in a.get("trades") or ():
                    lots += abs(float(t.get("quantity") or 0.0))
            elif "quantity" in a:
                lots += abs(float(a.get("quantity") or 0.0))
        elif isinstance(a, (list, tuple)) and len(a) >= 3:
            lots += abs(float(a[2]))
    return lots


def _llg_emit(d, r):
    t = d["tot"]
    if not r["c"]:
        t["ivs"] += 1
        t["lag_ivs"] += int(r["lag"])
    t["sends"] += r["sends"]
    t["full"] += r["full"]
    t["sliced"] += r["sliced"]
    if r["lag"]:
        t["lag_sends"] += r["sends"]
        t["lag_full"] += r["full"]
        t["lag_sliced"] += r["sliced"]
    d["rows"].append(dict(r))
    print("LAGLOG " + json.dumps(dict(r, tot=t), separators=(",", ":")), flush=True)
    if r["c"]:
        for k in ("sends", "full", "sliced"):
            t[k] -= r[k]
            if r["lag"]:
                t["lag_" + k] -= r[k]


class _LLGBase(Dealer):
    pass


class Dealer(_LLGBase):
    def llg_state(self):
        d = self.__dict__.get("_llg") or {}
        return dict(
            LAGLOG=bool(LAGLOG),
            rows=list(d.get("rows") or []),
            cur=d.get("cur"),
            tot=dict(d.get("tot") or {}),
        )

    def _llg_after(self, market, out, hedge):
        try:
            d = _llg_d(self)
            c = bool((market or {}).get("closing"))
            iv = int(self.iv or 0)
            r = d["cur"]
            if r is None or r["iv"] != iv or r["c"] != c:
                if r is not None and (not r["c"]):
                    _llg_emit(d, r)
                r = d["cur"] = dict(
                    iv=iv,
                    c=int(c),
                    lag=int(bool(self.lagging)),
                    hr=float(self.hedge_rate),
                    hs=0,
                    h=0,
                    om=0,
                    sends=0,
                    lots=0.0,
                    full=0,
                    sliced=0,
                    slots=0.0,
                    want=0.0,
                    zero=0,
                )
            a = d["acc"]
            r["full"] += a[0]
            r["sliced"] += a[1]
            r["slots"] += a[2]
            r["want"] += a[3]
            r["zero"] += a[4]
            d["acc"] = [0, 0, 0.0, 0.0, 0]
            r["hs"] = int(self.hedges_seen)
            if hedge:
                r["h"] += 1
            else:
                r["om"] += 1
            x = _llg_lots(out)
            if x > 0.0:
                r["sends"] += 1
                r["lots"] += x
            if c:
                _llg_emit(d, r)
        except Exception:
            pass

    def on_market(self, market, portfolio, exchange=None):
        out = super().on_market(market, portfolio, exchange)
        if LAGLOG:
            self._llg_after(market, out, False)
        return out

    def hedge(self, market, portfolio):
        out = super().hedge(market, portfolio)
        if LAGLOG:
            self._llg_after(market, out, True)
        return out

    def _slices(self, q, cap_l, cap_s, guard):
        out = super()._slices(q, cap_l, cap_s, guard)
        if LAGLOG:
            try:
                w = float(np.abs(self.T - q).sum()) if self.T is not None else 0.0
                s = float(np.abs(out).sum())
                a = _llg_d(self)["acc"]
                if s > 0.0:
                    if s >= w - 1e-09:
                        a[0] += 1
                    else:
                        a[1] += 1
                    a[2] += s
                    a[3] += w
                elif w > 0.0:
                    a[4] += 1
            except Exception:
                pass
        return out


def _hs_on(self, v):
    return v and (not (HOST_SWITCH and self.__dict__.get("_hs_slow") is True))


def _hs_start(self):
    self.__dict__["_hs_slow"] = False
    self.__dict__["_hs"] = dict(iv=0, pv={}, rows=[])


def _hs_pv(x):
    if x is None or isinstance(x, bool):
        return None
    v = float(x)
    if not math.isfinite(v) or v != int(v):
        return None
    return int(v)


def _hs_obs(self, market):
    if not HOST_SWITCH:
        return
    try:
        if not isinstance(market, dict) or market.get("closing"):
            return
        iv = int(market.get("interval_id"))
        if iv < 1:
            return
        d = self.__dict__.get("_hs")
        if d is None or iv < d["iv"]:
            _hs_start(self)
            d = self.__dict__["_hs"]
        if iv <= d["iv"]:
            return
        d["iv"] = iv
        try:
            d["pv"][iv] = _hs_pv(market.get("price_version"))
        except Exception:
            d["pv"][iv] = None
        last = iv - 1
        if last == HOST_FIRST:
            lo = 1
        elif last > HOST_FIRST and HOST_EVERY > 0 and (last % HOST_EVERY == 0):
            lo = last - HOST_EVERY + 1
        else:
            return
        pv = d["pv"]
        s = []
        for k in range(lo, last + 1):
            a, b = (pv.get(k), pv.get(k + 1))
            if a is not None and b is not None and (b >= a):
                s.append(b - a)
        for k in [k for k in pv if k < lo]:
            del pv[k]
        was = self.__dict__.get("_hs_slow") is True
        mean = sum(s) / len(s) if s else None
        now = was
        if mean is not None:
            if was and mean > HOST_CUT_FAST:
                now = False
            elif not was and mean < HOST_CUT_SLOW:
                now = True
        self.__dict__["_hs_slow"] = now
        r = dict(
            iv=iv,
            win=[lo, last],
            n=len(s),
            rate=None if mean is None else round(mean, 3),
            was="SLOW" if was else "FAST",
            mode="SLOW" if now else "FAST",
        )
        d["rows"].append(r)
        if globals().get("LAGLOG"):
            print("HOSTLOG " + json.dumps(r, separators=(",", ":")), flush=True)
    except Exception:
        pass


class _HSBase(Dealer):
    pass


class Dealer(_HSBase):
    def __init__(self, **kw):
        _hs_start(self)
        super().__init__(**kw)

    def hs_state(self):
        d = self.__dict__.get("_hs") or {}
        return dict(
            HOST_SWITCH=bool(HOST_SWITCH),
            mode="SLOW" if self.__dict__.get("_hs_slow") is True else "FAST",
            rows=list(d.get("rows") or []),
        )

    def on_market(self, market, portfolio, exchange=None):
        _hs_obs(self, market)
        return super().on_market(market, portfolio, exchange)

    def hedge(self, market, portfolio):
        _hs_obs(self, market)
        return super().hedge(market, portfolio)


_SAFE_INF = float("inf")


def _safe_item_ok(pid, side, qty, lp):
    try:
        if side not in ("BUY", "SELL") or not isinstance(pid, str):
            return False
        q = float(qty)
        if not 1.0 <= q < _SAFE_INF:
            return False
        if lp is not None:
            v = float(lp)
            if not 0.0 < v < _SAFE_INF:
                return False
        return True
    except Exception:
        return False


class _SafeBase(Dealer):
    pass


class Dealer(_SafeBase):
    def __init__(self, **kw):
        self.__dict__["safe"] = {}
        self.__dict__["safe_acts"] = {}
        self.__dict__["_safe_t0"] = None
        super().__init__(**kw)

    def safe_state(self):
        return dict(
            faults=dict(self.__dict__.get("safe") or {}),
            acts=dict(self.__dict__.get("safe_acts") or {}),
        )

    def _safe_acts(self, market, out):
        try:
            if out:
                a = self.__dict__["safe_acts"]
                if market.get("closing"):
                    a["closing"] = a.get("closing", 0) + 1
                elif int(market.get("interval_id") or 0) == int(
                    getattr(self, "n_intervals", 0) or 0
                ):
                    a["last_interval"] = a.get("last_interval", 0) + 1
        except Exception:
            pass

    def _safe_dropped(self, mask, kept):
        try:
            self.dec = None
            if not kept:
                self.inflight = None
                self.awaiting = None
            cs = getattr(self, "capst", None)
            if isinstance(cs, dict):
                ls, dt = (cs.get("last_sent"), cs.get("last_det"))
                if mask is not None and isinstance(ls, list) and (len(ls) == len(mask)):
                    cs["last_sent"] = [x for x, k in zip(ls, mask) if k]
                else:
                    cs["last_sent"] = [
                        float(t[2] if not isinstance(t, dict) else t.get("quantity"))
                        for t in kept
                    ]
                if mask is not None and isinstance(dt, list) and (len(dt) == len(mask)):
                    cs["last_det"] = [x for x, k in zip(dt, mask) if k]
                else:
                    cs["last_det"] = []
        except Exception:
            pass

    def _alpha(self, exclude_from=None):
        res = super()._alpha(exclude_from)
        if SAFE_INSTALL_CHECK and (not np.isfinite(res).all()):
            _safe_count(self, "inst_alpha")
            res = np.where(np.isfinite(res), res, 0.0)
            try:
                self._alpha_cache[self.iv, self.u, exclude_from] = res
            except Exception:
                pass
        return res

    def quote(self, orders, market, portfolio):
        try:
            out = super().quote(orders, market, portfolio)
        except Exception:
            _safe_count(self, "exc_quote")
            return {}
        if not SAFE_SANITISE or not out:
            return out
        try:
            if not isinstance(out, dict):
                _safe_count(self, "act_invalid")
                return {}
            bad = [
                o for o, p in out.items() if p is not None and (not 0.0 < p < _SAFE_INF)
            ]
            if bad:
                q7 = getattr(self, "s7_q", None)
                qm = getattr(self, "qmap", None)
                for o in bad:
                    out[o] = None
                    if isinstance(q7, dict):
                        q7.pop(o, None)
                    if isinstance(qm, dict):
                        qm.pop(o, None)
                _safe_count(self, "q_bad", len(bad))
            return out
        except Exception:
            _safe_count(self, "exc_quote_out")
            return {}

    def hedge(self, market, portfolio):
        self.__dict__["_safe_t0"] = time.perf_counter()
        try:
            out = super().hedge(market, portfolio)
        except Exception:
            _safe_count(self, "exc_hedge")
            return []
        finally:
            self.__dict__["_safe_t0"] = None
        self._safe_acts(market, out)
        if not SAFE_SANITISE or not out:
            return out
        try:
            if not isinstance(out, (list, tuple)):
                _safe_count(self, "act_invalid")
                self._safe_dropped(None, [])
                return []
            mask = []
            for t in out:
                if isinstance(t, dict):
                    ok = _safe_item_ok(
                        t.get("product_id"),
                        t.get("side"),
                        t.get("quantity"),
                        t.get("limit_price"),
                    )
                elif isinstance(t, (tuple, list)) and len(t) >= 3:
                    ok = _safe_item_ok(t[0], t[1], t[2], t[3] if len(t) > 3 else None)
                else:
                    ok = False
                mask.append(ok)
            if all(mask):
                return out
            keep = [t for t, k in zip(out, mask) if k]
            _safe_count(self, "t_bad", len(out) - len(keep))
            self._safe_dropped(mask, keep)
            return keep
        except Exception:
            _safe_count(self, "exc_hedge_out")
            return []

    def on_market(self, market, portfolio, exchange=None):
        try:
            out = super().on_market(market, portfolio, exchange)
        except Exception:
            _safe_count(self, "exc_market")
            return None
        self._safe_acts(market, out)
        if not SAFE_SANITISE or not out:
            return out
        try:
            if (
                not isinstance(out, list)
                or len(out) > 200
                or (
                    not all(
                        (
                            isinstance(a, dict)
                            and a.get("type") == "trades"
                            and isinstance(a.get("trades"), list)
                            for a in out
                        )
                    )
                )
            ):
                _safe_count(self, "act_invalid")
                self._safe_dropped(None, [])
                return None
            mask, new, n_keep = ([], [], 0)
            for a in out:
                items = []
                for it in a["trades"]:
                    ok = isinstance(it, dict) and _safe_item_ok(
                        it.get("product_id"),
                        it.get("side"),
                        it.get("quantity"),
                        it.get("limit_price"),
                    )
                    mask.append(ok)
                    if ok:
                        items.append(it)
                n_keep += len(items)
                if items:
                    new.append(
                        a if len(items) == len(a["trades"]) else dict(a, trades=items)
                    )
            if all(mask):
                return out
            _safe_count(self, "t_bad", len(mask) - n_keep)
            kept = [it for a in new for it in a["trades"]]
            self._safe_dropped(mask, kept)
            return new if new else None
        except Exception:
            _safe_count(self, "exc_market_out")
            return None

    def on_customer_result(self, result):
        try:
            return super().on_customer_result(result)
        except Exception:
            _safe_count(self, "exc_result")
            return None

    def on_ack(self, ack):
        try:
            return super().on_ack(ack)
        except Exception:
            _safe_count(self, "exc_ack")
            return None


S2_REBUILD = True
S2_WHOLE_LOTS = True
_S2_PREV_ITEM_OK = _safe_item_ok
_S2_FRAC = [0]


def _safe_item_ok(pid, side, qty, lp):
    ok = _S2_PREV_ITEM_OK(pid, side, qty, lp)
    if not ok or not S2_WHOLE_LOTS:
        return ok
    try:
        q = float(qty)
        if q != math.floor(q):
            _S2_FRAC[0] += 1
            return False
        return True
    except Exception:
        return False


class _S2Base(Dealer):
    pass


class Dealer(_S2Base):
    def _observe(self, market, boundary):
        if S2_REBUILD:
            d = self.__dict__
            if (
                (d.get("E") is None or d.get("sdY") is None)
                and d.get("r") is not None
                and (d.get("V") is not None)
            ):
                try:
                    self._exposures()
                    _safe_count(self, "exposures_rebuilt")
                except Exception:
                    _safe_count(self, "exposures_rebuild_fault")
        try:
            return super()._observe(market, boundary)
        except Exception:
            _safe_count(self, "exc_observe")
            raise

    def _s2_frac(self, n0):
        n = _S2_FRAC[0] - n0
        if n:
            _safe_count(self, "t_frac", n)

    def hedge(self, market, portfolio):
        n0 = _S2_FRAC[0]
        try:
            return super().hedge(market, portfolio)
        finally:
            self._s2_frac(n0)

    def on_market(self, market, portfolio, exchange=None):
        n0 = _S2_FRAC[0]
        try:
            return super().on_market(market, portfolio, exchange)
        finally:
            self._s2_frac(n0)


_PR_KEYS = ("exc_quote", "exc_quote_out", "act_invalid")


class _PRBase(Dealer):
    pass


class Dealer(_PRBase):
    def quote(self, orders, market, portfolio):
        if not (QM0_ON and U3_W6 and QM0_PEND_GUARD):
            return super().quote(orders, market, portfolio)
        pu, pd = (self.pend_up, self.pend_dn)
        snap = (
            None if pu is None else np.array(pu, float),
            None if pd is None else np.array(pd, float),
            list(self.lq),
        )
        s = self.__dict__.get("safe") or {}
        n0 = sum((s.get(k, 0) for k in _PR_KEYS))
        out = super().quote(orders, market, portfolio)
        s = self.__dict__.get("safe") or {}
        if (
            isinstance(out, dict)
            and (not out)
            and orders
            and (sum((s.get(k, 0) for k in _PR_KEYS)) > n0)
        ):
            self.pend_up, self.pend_dn, self.lq = snap
            _safe_count(self, "pend_restored")
        return out


FIRST_STRIKE = True
OPEN_INFLIGHT_SIZE = True


def _ofc(self, k, n=1):
    try:
        c = self.__dict__.get("_ofn")
        if c is None:
            c = self.__dict__["_ofn"] = {}
        c[k] = c.get(k, 0) + n
    except Exception:
        pass


def _of_list(self):
    if not (QM0_ON and U3_W6 and QM0_INF_ACK):
        return None
    return self.__dict__.get("_w6inf") or None


def _of_open(self, portfolio, q, sent, cap_l, cap_s, gcap, guard):
    w = _of_list(self)
    if not w:
        _ofc(self, "wait_no_list")
        return None
    _ofc(self, "calls")
    n = len(q)
    b = np.zeros(n)
    s = np.zeros(n)
    for x in w:
        b = b + np.asarray(x["b"], float)
        s = s + np.asarray(x["s"], float)
    hi = q + b
    lo = q + s
    if self.inflight is not None:
        v = q + np.asarray(self.inflight[0], float)
        hi = np.maximum(hi, v)
        lo = np.minimum(lo, v)
    else:
        _ofc(self, "list_only")
        self._learn_delay(portfolio)
    m = self._alpha()
    t0, inf0 = (self.T, self.inflight)
    try:
        self.inflight = None
        self.__dict__["_w6inf"] = None
        tn = self._target(q + b + s, m, cap_l, cap_s, gcap, guard)
    finally:
        self.inflight = inf0
        self.__dict__["_w6inf"] = w
    d = np.where(tn > hi, tn - hi, np.where(tn < lo, tn - lo, 0.0))
    d = np.sign(d) * np.floor(np.abs(d) + 1e-09)
    try:
        self.T = q + d
        trades = self._slices(q, cap_l, cap_s, guard)
    finally:
        self.T = t0
    sent += trades
    orders = self._orders(trades)
    if not orders:
        _ofc(self, "no_send")
        return None
    self._track(portfolio, trades)
    self._sent(portfolio, trades)
    _ofc(self, "sends")
    return [
        {
            "type": "trades",
            "trades": [
                {"product_id": p, "side": s, "quantity": x} for p, s, x in orders
            ],
        }
    ]


P73_CHUNKED = True
P73_CHUNK = 4


class _CHBase(Dealer):
    pass


class Dealer(_CHBase):
    def _p73_split(self, triples):
        res = super()._p73_split(triples)
        if not P73_CHUNKED or not res:
            return res
        c = max(int(P73_CHUNK), 1)
        out = []
        for p, sd, x, lp in res:
            if (
                lp is not None
                and float(x) == 1.0
                and out
                and (out[-1][3] is not None)
                and (out[-1][0] == p)
                and (out[-1][1] == sd)
                and (out[-1][3] == lp)
                and (out[-1][2] < c)
                and out[-1][4]
            ):
                q = out[-1]
                out[-1] = (p, sd, q[2] + 1.0, lp, True)
            else:
                out.append((p, sd, float(x), lp, lp is not None and float(x) == 1.0))
        return [(p, sd, x, lp) for p, sd, x, lp, _ in out]

    def _learn_delay(self, portfolio):
        d = self.dec
        if (
            P73_CHUNKED
            and d is not None
            and np.any(np.abs(np.asarray(d["n"], float)) > 1.0)
        ):
            self.dec = None
            self.st["dec_skipped"] += 1
            return
        return super()._learn_delay(portfolio)


O1_LOT_CAP_OFF = True
O1_ITEMS_PER_CALL = 500


class _O1Base(Dealer):
    pass


class Dealer(_O1Base):
    def _p73_split(self, triples):
        global P73_ITEM_CAP
        if not O1_LOT_CAP_OFF:
            return super()._p73_split(triples)
        if P73_CHUNKED and SP_LADDER_CAP:
            try:
                up, dn = self._p73_edges()
                c = max(int(P73_CHUNK), 1)
                cf = float(c)
                runs = []
                lots = 0.0
                for p, sd, x, lp in triples:
                    xf = float(x)
                    if lp is None or xf < 1.0:
                        runs.append((p, sd, xf, lp, False))
                        if lp is not None:
                            lots += xf
                    else:
                        lpx = self._p73_lp(p, sd, up, dn)
                        k = int(round(xf))
                        if k > 0:
                            lots += float(k)
                            if (
                                runs
                                and runs[-1][4]
                                and (runs[-1][0] == p)
                                and (runs[-1][1] == sd)
                                and (runs[-1][3] == lpx)
                            ):
                                prev = runs[-1]
                                runs[-1] = (p, sd, prev[2] + k, lpx, True)
                            else:
                                runs.append((p, sd, k, lpx, True))
                st = self.__dict__.setdefault(
                    "o1st", dict(calls=0, max_lots=0.0, item_cut=0)
                )
                st["calls"] += 1
                st["max_lots"] = max(st["max_lots"], lots)
                n_tot = 0
                cnt = {}
                for p, sd, val, lp, is_lim in runs:
                    if is_lim:
                        nc = (val + c - 1) // c
                        n_tot += nc
                        cnt[p] = cnt.get(p, 0) + nc
                    else:
                        n_tot += 1
                        if lp is not None:
                            cnt[p] = cnt.get(p, 0) + 1
                cap = max(int(O1_ITEMS_PER_CALL), 1)
                keep = None
                if n_tot > cap:
                    cut = _sp_cuts(cnt, n_tot - cap)
                    st["item_cut"] += sum(cut.values())
                    keep = {p: cn - cut.get(p, 0) for p, cn in cnt.items()}
                res = []
                for p, sd, val, lp, is_lim in runs:
                    if not is_lim:
                        if lp is not None and keep is not None:
                            kp = keep.get(p, 0)
                            if kp <= 0:
                                continue
                            keep[p] = kp - 1
                        res.append((p, sd, val, lp))
                        continue
                    q_full, rem = divmod(val, c)
                    if keep is not None:
                        kp = keep.get(p, 0)
                        nc = q_full + (1 if rem else 0)
                        if nc > kp:
                            if kp <= q_full:
                                q_full = kp
                                rem = 0
                            nc = kp
                        keep[p] = kp - nc
                    if q_full:
                        res.extend([(p, sd, cf, lp)] * q_full)
                    if rem:
                        res.append((p, sd, float(rem), lp))
                return res
            except Exception:
                pass
        old = P73_ITEM_CAP
        try:
            P73_ITEM_CAP = 10**9
            res = super()._p73_split(triples)
        except Exception:
            P73_ITEM_CAP = old
            return super()._p73_split(triples)
        finally:
            P73_ITEM_CAP = old
        lots = sum((float(t[2]) for t in res if t[3] is not None))
        st = self.__dict__.setdefault("o1st", dict(calls=0, max_lots=0.0, item_cut=0))
        st["calls"] += 1
        st["max_lots"] = max(st["max_lots"], lots)
        cap = max(int(O1_ITEMS_PER_CALL), 1)
        if len(res) <= cap:
            return res
        cnt = {}
        for t in res:
            if t[3] is not None:
                cnt[t[0]] = cnt.get(t[0], 0) + 1
        cut = _sp_cuts(cnt, len(res) - cap)
        st["item_cut"] += sum(cut.values())
        out = []
        for t in res[::-1]:
            if t[3] is not None and cut.get(t[0], 0) > 0:
                cut[t[0]] -= 1
                continue
            out.append(t)
        return out[::-1]


TIP_FULLCOV = True
EP_MAX_IT = 40
EP_TOL = 1e-07


def _cal2_count(self, key, n=1):
    c = self.__dict__.get("_cal2_n")
    if c is None:
        c = self.__dict__["_cal2_n"] = dict(
            calls=0, sweeps=0, maxit=0, fb_blk=0, fb_err=0
        )
    c[key] = c.get(key, 0) + n


def _cal2_fullcov(self, exclude_from):
    NB = EPN_NB
    nr = len(self.ridx)
    m = np.zeros(nr)
    p, sgn, x, v0, t0 = self.active
    if exclude_from is not None:
        k = t0 < exclude_from
        p, sgn, x, v0, t0 = (p[k], sgn[k], x[k], v0[k], t0[k])
    now = self.clock + self.u
    tau = HORIZON - (now - t0)
    k = tau > 0
    if not k.any():
        return m
    p, sgn, x, v0, tau = (p[k], sgn[k], x[k], v0[k], tau[k])
    h0 = float(max(TICKS - self.u, 1))
    h = np.full(NB, float(TICKS))
    h[0] = h0
    starts = np.concatenate([[0.0], h0 + TICKS * np.arange(NB - 1, dtype=float)])
    dtau = tau - h0
    blk = np.rint(dtau * (1.0 / TICKS)).astype(int)
    if not bool(
        np.all((blk >= 0) & (blk <= NB - 1) & (np.abs(dtau - blk * TICKS) < 1e-09))
    ):
        return None
    settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - now
    sw = np.clip((settle - starts) / h, 0.0, 1.0)
    y0 = np.log(self.Vef[p] / v0)
    d = 2.0 * x - 1.0
    sd_num = sgn * d * 0.3989422804014327
    one_mx = 1.0 - x
    up, pi = np.unique(p, return_inverse=True)
    nu = len(up)
    Eu = self.E[up]
    kb = blk * nu + pi
    dp = (1.0 / h)[:, None] * self._inv_s2[None, :]
    dpn = np.vstack([dp[1:], np.zeros((1, nr))])
    dg = np.arange(nr)
    EuT = Eu.T
    n_t = len(p)
    tau_s = np.zeros(n_t)
    nu_s = np.zeros(n_t)
    c_erf = 0.3275911 * SQRT_HALF
    Ji = [None] * NB
    hh = [None] * NB
    mu = np.zeros((NB, nr))
    m_prev = None
    it = 0
    while True:
        st = np.bincount(kb, weights=tau_s, minlength=NB * nu).reshape(NB, nu)
        sn = np.bincount(kb, weights=nu_s, minlength=NB * nu).reshape(NB, nu)
        K = EuT[None, :, :] * st[:, None, :] @ Eu
        hv = sn @ Eu
        for b in range(NB):
            A = K[b]
            A[dg, dg] += dp[b] + dpn[b]
            hb = hv[b]
            if b > 0:
                A -= dp[b][:, None] * Ji[b - 1] * dp[b][None, :]
                hb = hb + dp[b] * (Ji[b - 1] @ hh[b - 1])
            Ji[b] = np.linalg.inv(A)
            hh[b] = hb
        Cb = [None] * NB
        Cb[NB - 1] = Ji[NB - 1]
        mu[NB - 1] = Ji[NB - 1] @ hh[NB - 1]
        for b in range(NB - 2, -1, -1):
            G = Ji[b] * dpn[b][None, :]
            Cb[b] = Ji[b] + G @ Cb[b + 1] @ G.T
            mu[b] = Ji[b] @ (hh[b] + dpn[b] * mu[b + 1])
        m = sw @ np.diff(mu, axis=0, prepend=0.0)
        if it >= 2 and float(np.max(np.abs(m - m_prev))) <= EP_TOL:
            break
        if it >= EP_MAX_IT:
            _cal2_count(self, "maxit")
            break
        m_prev = m
        Vp = (Eu[None, :, :] @ np.stack(Cb) * Eu[None, :, :]).sum(2)
        v_post = np.maximum(Vp.ravel()[kb], 1e-12)
        if it == 0:
            prec_cav = 1.0 / v_post
            v_cav = v_post
            m_cav = 0.0
        else:
            mu_proj = (mu @ EuT).ravel()[kb]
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
                (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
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
        tau_s = np.maximum(inv_vn - prec_cav, 0.0)
        nu_s = (m_cav + alpha * sd) * inv_vn - m_cav * prec_cav
        it += 1
    _cal2_count(self, "sweeps", it)
    return m


class _CAL2Base(Dealer):
    pass


class Dealer(_CAL2Base):
    def _alpha(self, exclude_from=None):
        if not TIP_FULLCOV:
            return super()._alpha(exclude_from)
        if self.active is None:
            return np.zeros(len(self.ridx))
        ck = (self.iv, self.u, exclude_from)
        cached = self._alpha_cache.get(ck)
        if cached is not None:
            return cached
        _cal2_count(self, "calls")
        try:
            res = _cal2_fullcov(self, exclude_from)
            if res is None:
                _cal2_count(self, "fb_blk")
            elif not bool(np.all(np.isfinite(res))):
                _cal2_count(self, "fb_err")
                res = None
        except Exception:
            _cal2_count(self, "fb_err")
            res = None
        if res is None:
            return super()._alpha(exclude_from)
        self._alpha_cache[ck] = res
        return res

    def cal2_state(self):
        return dict(TIP_FULLCOV=TIP_FULLCOV, n=dict(self.__dict__.get("_cal2_n") or {}))


TIP_EXACTMM = True
EP_WARM = True
FREEZE_ACC = False


class _CAL2bNotPD(Exception):
    pass


def _cal2b_solve(K, hv, dp, dpn, dg, NB):
    Ji = [None] * NB
    hh = [None] * NB
    for b in range(NB):
        A = K[b]
        A[dg, dg] += dp[b] + dpn[b]
        hb = hv[b]
        if b > 0:
            A -= dp[b][:, None] * Ji[b - 1] * dp[b][None, :]
            hb = hb + dp[b] * (Ji[b - 1] @ hh[b - 1])
        try:
            np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            raise _CAL2bNotPD()
        Ji[b] = np.linalg.inv(A)
        hh[b] = hb
    Cb = [None] * NB
    mu = np.zeros((NB, len(dg)))
    Cb[NB - 1] = Ji[NB - 1]
    mu[NB - 1] = Ji[NB - 1] @ hh[NB - 1]
    for b in range(NB - 2, -1, -1):
        G = Ji[b] * dpn[b][None, :]
        Cb[b] = Ji[b] + G @ Cb[b + 1] @ G.T
        mu[b] = Ji[b] @ (hh[b] + dpn[b] * mu[b + 1])
    if not (np.all(np.isfinite(mu)) and all((np.all(np.isfinite(c)) for c in Cb))):
        raise _CAL2bNotPD()
    return (Cb, mu)


def _cal2b_fullcov(self, exclude_from, exact=True, warm=True):
    NB = EPN_NB
    nr = len(self.ridx)
    m = np.zeros(nr)
    p, sgn, x, v0, t0 = self.active
    d_ = self.__dict__
    keys = d_.get("_cal_keys") if warm else None
    if keys is not None and len(keys[0]) != len(p):
        keys = None
    if exclude_from is not None:
        k = t0 < exclude_from
        p, sgn, x, v0, t0 = (p[k], sgn[k], x[k], v0[k], t0[k])
        if keys is not None:
            keys = (keys[0][k], keys[1][k])
    now = self.clock + self.u
    tau = HORIZON - (now - t0)
    k = tau > 0
    if not k.any():
        return m
    p, sgn, x, v0, tau = (p[k], sgn[k], x[k], v0[k], tau[k])
    if keys is not None:
        keys = (keys[0][k], keys[1][k])
    h0 = float(max(TICKS - self.u, 1))
    h = np.full(NB, float(TICKS))
    h[0] = h0
    starts = np.concatenate([[0.0], h0 + TICKS * np.arange(NB - 1, dtype=float)])
    dtau = tau - h0
    blk = np.rint(dtau * (1.0 / TICKS)).astype(int)
    if not bool(
        np.all((blk >= 0) & (blk <= NB - 1) & (np.abs(dtau - blk * TICKS) < 1e-09))
    ):
        return None
    settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - now
    sw = np.clip((settle - starts) / h, 0.0, 1.0)
    y0 = np.log(self.Vef[p] / v0)
    d = 2.0 * x - 1.0
    sd_num = sgn * d * 0.3989422804014327
    one_mx = 1.0 - x
    up, pi = np.unique(p, return_inverse=True)
    nu = len(up)
    Eu = self.E[up]
    EuT = Eu.T
    kb = blk * nu + pi
    dp = (1.0 / h)[:, None] * self._inv_s2[None, :]
    dpn = np.vstack([dp[1:], np.zeros((1, nr))])
    dg = np.arange(nr)
    n_t = len(p)
    c_erf = 0.3275911 * SQRT_HALF

    def post(ts, ns):
        st = np.bincount(kb, weights=ts, minlength=NB * nu).reshape(NB, nu)
        sn = np.bincount(kb, weights=ns, minlength=NB * nu).reshape(NB, nu)
        return _cal2b_solve(
            EuT[None, :, :] * st[:, None, :] @ Eu, sn @ Eu, dp, dpn, dg, NB
        )

    tau_s = np.zeros(n_t)
    nu_s = np.zeros(n_t)
    it_min = 2
    if keys is not None:
        ws = d_.get("_cal_warm")
        if ws:
            pairs = [ws.get(kk) for kk in zip(keys[0].tolist(), keys[1].tolist())]
            if any((q is not None for q in pairs)):
                tau_s = np.array([q[0] if q is not None else 0.0 for q in pairs])
                nu_s = np.array([q[1] if q is not None else 0.0 for q in pairs])
                it_min = 1
    try:
        Cb, mu = post(tau_s, nu_s)
        if it_min == 1:
            _cal2_count(self, "warm_used")
    except _CAL2bNotPD:
        if it_min == 2:
            raise
        _cal2_count(self, "warm_reset")
        tau_s = np.zeros(n_t)
        nu_s = np.zeros(n_t)
        it_min = 2
        Cb, mu = post(tau_s, nu_s)
    m_prev = None
    it = 0
    first = it_min == 2
    while True:
        m = sw @ np.diff(mu, axis=0, prepend=0.0)
        if it >= it_min and float(np.max(np.abs(m - m_prev))) <= EP_TOL:
            break
        if it >= EP_MAX_IT:
            _cal2_count(self, "maxit")
            break
        m_prev = m
        Vp = (Eu[None, :, :] @ np.stack(Cb) * Eu[None, :, :]).sum(2)
        v_post = np.maximum(Vp.ravel()[kb], 1e-12)
        if first and it == 0:
            prec_cav = 1.0 / v_post
            v_cav = v_post
            m_cav = 0.0
        else:
            mu_proj = (mu @ EuT).ravel()[kb]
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
                (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
                * t
                + 0.254829592
            )
            * t
            * ex
        )
        cdf = 0.5 * (1.0 + np.sign(sgn * z) * erf)
        alpha = sd_num * ex / np.maximum(one_mx + d * cdf, 1e-12)
        fac = 1.0 - alpha * (z + alpha)
        if exact:
            v_new = v_cav * np.maximum(fac, 0.1)
        else:
            v_new = v_cav * np.clip(fac, 0.1, 1.0)
        inv_vn = 1.0 / v_new
        tau_n = inv_vn - prec_cav if exact else np.maximum(inv_vn - prec_cav, 0.0)
        nu_n = (m_cav + alpha * sd) * inv_vn - m_cav * prec_cav
        try:
            Cb, mu = post(tau_n, nu_n)
        except _CAL2bNotPD:
            _cal2_count(self, "pd_stop")
            break
        tau_s, nu_s = (tau_n, nu_n)
        it += 1
    _cal2_count(self, "sweeps", it)
    if keys is not None and exclude_from is None:
        d_["_cal_warm"] = dict(
            zip(
                zip(keys[0].tolist(), keys[1].tolist()),
                zip(tau_s.tolist(), nu_s.tolist()),
            )
        )
    return m


class _CAL2bBase(Dealer):
    pass


class Dealer(_CAL2bBase):
    def _accuracy(self):
        if FREEZE_ACC:
            return np.array(self.x0, float)
        return super()._accuracy()

    def _activate(self):
        super()._activate()
        if not (TIP_FULLCOV and EP_WARM):
            return
        try:
            self.__dict__["_cal_keys"] = None
            if self.active is None:
                return
            x = self._accuracy()
            parts = [t for t in self.tips.values() if len(t[0])]
            kc = np.concatenate(
                [np.full(len(t[0]), int(t[4]), dtype=np.int64) for t in parts]
            )
            kj = np.concatenate([np.arange(len(t[0]), dtype=np.int64) for t in parts])
            c = np.concatenate([t[2] for t in parts])
            keep = np.abs(2 * x[c] - 1) >= self.min_dev
            if int(keep.sum()) == len(self.active[0]):
                self.__dict__["_cal_keys"] = (kc[keep], kj[keep])
        except Exception:
            self.__dict__["_cal_keys"] = None

    def _alpha(self, exclude_from=None):
        if not (TIP_FULLCOV and (TIP_EXACTMM or EP_WARM)):
            return super()._alpha(exclude_from)
        if self.active is None:
            return np.zeros(len(self.ridx))
        ck = (self.iv, self.u, exclude_from)
        cached = self._alpha_cache.get(ck)
        if cached is not None:
            return cached
        _cal2_count(self, "calls")
        try:
            res = _cal2b_fullcov(self, exclude_from, exact=TIP_EXACTMM, warm=EP_WARM)
            if res is None:
                _cal2_count(self, "fb_blk")
            elif not bool(np.all(np.isfinite(res))):
                _cal2_count(self, "fb_err")
                res = None
        except Exception:
            _cal2_count(self, "fb_err")
            res = None
        if res is None:
            return super()._alpha(exclude_from)
        self._alpha_cache[ck] = res
        return res

    def cal2_state(self):
        return dict(
            TIP_FULLCOV=TIP_FULLCOV,
            TIP_EXACTMM=TIP_EXACTMM,
            EP_WARM=EP_WARM,
            FREEZE_ACC=FREEZE_ACC,
            n=dict(self.__dict__.get("_cal2_n") or {}),
        )


CAL2B_R1 = True
FREEZE_ACC_TIPS = False


def _cal2b_fullcov_r1(self, exclude_from, exact=True, warm=True):
    NB = EPN_NB
    nr = len(self.ridx)
    m = np.zeros(nr)
    p, sgn, x, v0, t0 = self.active
    d_ = self.__dict__
    keys = d_.get("_cal_keys") if warm else None
    if keys is not None and len(keys[0]) != len(p):
        keys = None
    if exclude_from is not None:
        k = t0 < exclude_from
        p, sgn, x, v0, t0 = (p[k], sgn[k], x[k], v0[k], t0[k])
        if keys is not None:
            keys = (keys[0][k], keys[1][k])
    now = self.clock + self.u
    tau = HORIZON - (now - t0)
    k = tau > 0
    if not k.any():
        return m
    p, sgn, x, v0, tau = (p[k], sgn[k], x[k], v0[k], tau[k])
    if keys is not None:
        keys = (keys[0][k], keys[1][k])
    h0 = float(max(TICKS - self.u, 1))
    h = np.full(NB, float(TICKS))
    h[0] = h0
    starts = np.concatenate([[0.0], h0 + TICKS * np.arange(NB - 1, dtype=float)])
    dtau = tau - h0
    blk = np.rint(dtau * (1.0 / TICKS)).astype(int)
    if not bool(
        np.all((blk >= 0) & (blk <= NB - 1) & (np.abs(dtau - blk * TICKS) < 1e-09))
    ):
        return None
    settle = self.n_intervals * TICKS + 3 + self.settle_delay * TICKS - now
    sw = np.clip((settle - starts) / h, 0.0, 1.0)
    y0 = np.log(self.Vef[p] / v0)
    d = 2.0 * x - 1.0
    sd_num = sgn * d * 0.3989422804014327
    one_mx = 1.0 - x
    up, pi = np.unique(p, return_inverse=True)
    nu = len(up)
    Eu = self.E[up]
    EuT = Eu.T
    kb = blk * nu + pi
    dp = (1.0 / h)[:, None] * self._inv_s2[None, :]
    dpn = np.vstack([dp[1:], np.zeros((1, nr))])
    dg = np.arange(nr)
    n_t = len(p)
    c_erf = 0.3275911 * SQRT_HALF

    def post(ts, ns):
        st = np.bincount(kb, weights=ts, minlength=NB * nu).reshape(NB, nu)
        sn = np.bincount(kb, weights=ns, minlength=NB * nu).reshape(NB, nu)
        return _cal2b_solve(
            EuT[None, :, :] * st[:, None, :] @ Eu, sn @ Eu, dp, dpn, dg, NB
        )

    tau_s = np.zeros(n_t)
    nu_s = np.zeros(n_t)
    it_min = 2
    if keys is not None:
        ws = d_.get("_cal_warm")
        if ws:
            pairs = [ws.get(kk) for kk in zip(keys[0].tolist(), keys[1].tolist())]
            if any((q is not None for q in pairs)):
                tau_s = np.array([q[0] if q is not None else 0.0 for q in pairs])
                nu_s = np.array([q[1] if q is not None else 0.0 for q in pairs])
                it_min = 1
    try:
        Cb, mu = post(tau_s, nu_s)
        if it_min == 1:
            _cal2_count(self, "warm_used")
    except _CAL2bNotPD:
        if it_min == 2:
            raise
        _cal2_count(self, "warm_reset")
        tau_s = np.zeros(n_t)
        nu_s = np.zeros(n_t)
        it_min = 2
        Cb, mu = post(tau_s, nu_s)
    m_prev = None
    it = 0
    first = it_min == 2
    started_warm = not first
    retried = False
    while True:
        m = sw @ np.diff(mu, axis=0, prepend=0.0)
        if it >= it_min and float(np.max(np.abs(m - m_prev))) <= EP_TOL:
            break
        if it >= EP_MAX_IT:
            _cal2_count(self, "maxit")
            break
        m_prev = m
        Vp = (Eu[None, :, :] @ np.stack(Cb) * Eu[None, :, :]).sum(2)
        v_post = np.maximum(Vp.ravel()[kb], 1e-12)
        if first and it == 0:
            prec_cav = 1.0 / v_post
            v_cav = v_post
            m_cav = 0.0
        else:
            mu_proj = (mu @ EuT).ravel()[kb]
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
                (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
                * t
                + 0.254829592
            )
            * t
            * ex
        )
        cdf = 0.5 * (1.0 + np.sign(sgn * z) * erf)
        alpha = sd_num * ex / np.maximum(one_mx + d * cdf, 1e-12)
        fac = 1.0 - alpha * (z + alpha)
        if exact:
            v_new = v_cav * np.maximum(fac, 0.1)
        else:
            v_new = v_cav * np.clip(fac, 0.1, 1.0)
        inv_vn = 1.0 / v_new
        tau_n = inv_vn - prec_cav if exact else np.maximum(inv_vn - prec_cav, 0.0)
        nu_n = (m_cav + alpha * sd) * inv_vn - m_cav * prec_cav
        try:
            Cb, mu = post(tau_n, nu_n)
        except _CAL2bNotPD:
            _cal2_count(self, "pd_stop")
            if started_warm and (not retried):
                _cal2_count(self, "cold_retry")
                retried = True
                tau_s = np.zeros(n_t)
                nu_s = np.zeros(n_t)
                it_min = 2
                first = True
                m_prev = None
                it = 0
                Cb, mu = post(tau_s, nu_s)
                continue
            break
        tau_s, nu_s = (tau_n, nu_n)
        it += 1
    _cal2_count(self, "sweeps", it)
    if keys is not None and exclude_from is None:
        d_["_cal_warm"] = dict(
            zip(
                zip(keys[0].tolist(), keys[1].tolist()),
                zip(tau_s.tolist(), nu_s.tolist()),
            )
        )
    return m


class _CAL2bR1Base(Dealer):
    pass


class Dealer(_CAL2bR1Base):
    def _accuracy(self):
        if FREEZE_ACC_TIPS and self.__dict__.get("_r1_tipbook"):
            return np.array(self.x0, float)
        return super()._accuracy()

    def _activate(self):
        if not FREEZE_ACC_TIPS:
            return super()._activate()
        self.__dict__["_r1_tipbook"] = True
        try:
            return super()._activate()
        finally:
            self.__dict__["_r1_tipbook"] = False

    def _alpha(self, exclude_from=None):
        if not (CAL2B_R1 and TIP_FULLCOV and (TIP_EXACTMM or EP_WARM)):
            return super()._alpha(exclude_from)
        if self.active is None:
            return np.zeros(len(self.ridx))
        ck = (self.iv, self.u, exclude_from)
        cached = self._alpha_cache.get(ck)
        if cached is not None:
            return cached
        _cal2_count(self, "calls")
        try:
            res = _cal2b_fullcov_r1(self, exclude_from, exact=TIP_EXACTMM, warm=EP_WARM)
            if res is None:
                _cal2_count(self, "fb_blk")
            elif not bool(np.all(np.isfinite(res))):
                _cal2_count(self, "fb_err")
                res = None
        except Exception:
            _cal2_count(self, "fb_err")
            res = None
        if res is None:
            return super()._alpha(exclude_from)
        self._alpha_cache[ck] = res
        return res

    def cal2_state(self):
        n = dict(self.__dict__.get("_cal2_n") or {})
        for k in ("pd_stop", "warm_reset", "cold_retry"):
            n.setdefault(k, 0)
        return dict(
            TIP_FULLCOV=TIP_FULLCOV,
            TIP_EXACTMM=TIP_EXACTMM,
            EP_WARM=EP_WARM,
            FREEZE_ACC=FREEZE_ACC,
            CAL2B_R1=CAL2B_R1,
            FREEZE_ACC_TIPS=FREEZE_ACC_TIPS,
            n=n,
        )


P5_ACC_SHRINK = False
P5_S_ACC = 0.84
P5_BRAKE_COUPLE = False
P5_T1_RESCALE = False
P5_R_LO = 0.5
P5_LOG = True
P5_LOG_EVERY = 50
_P5_EPN = None
for _c in Dealer.__mro__:
    if (
        _c.__name__ == "Dealer"
        and _c.__bases__
        and (_c.__bases__[0].__name__ == "_EPNBase")
    ):
        _P5_EPN = _c
        break


class _P5Base(Dealer):
    pass


class Dealer(_P5Base):
    def _p5(self):
        st = self.__dict__.get("_p5st")
        if st is None:
            st = self.__dict__["_p5st"] = dict(
                sa=0.0,
                sb=0.0,
                nr=0,
                num=0.0,
                den=0.0,
                n=0,
                book={},
                err={},
                shr=0,
                last_log=-1,
                seen=-1,
            )
        return st

    def _p5_err(self, key):
        e = self._p5()["err"]
        e[key] = e.get(key, 0) + 1

    def _reset(self):
        self.__dict__.pop("_p5st", None)
        return super()._reset()

    def _cust(self, cid):
        n0 = len(self.x0) if getattr(self, "x0", None) is not None else -1
        c = super()._cust(cid)
        if P5_ACC_SHRINK and n0 >= 0 and (c == n0) and (len(self.x0) == n0 + 1):
            try:
                x = float(self.x0[c])
                self.x0[c] = 0.5 + P5_S_ACC * (x - 0.5)
                self._p5()["shr"] += 1
            except Exception:
                self._p5_err("shrink")
        return c

    def _p5_r(self):
        st = self._p5()
        if st["nr"] < EPN_NB or st["sb"] <= 0.0 or st["sa"] <= 0.0:
            return 1.0
        r = (st["sa"] / st["sb"]) ** 0.5
        if not np.isfinite(r):
            return 1.0
        return min(max(r, P5_R_LO), 1.0)

    def _alpha(self, exclude_from=None):
        m = super()._alpha(exclude_from)
        if exclude_from is None and (
            (P5_BRAKE_COUPLE or P5_T1_RESCALE) and TIP_FULLCOV or P5_LOG
        ):
            try:
                if int(self.u) == 0 and self.active is not None:
                    st = self._p5()
                    iv = int(self.iv)
                    if iv != st["seen"]:
                        st["seen"] = iv
                        self._p5_first(np.array(m, dtype=float), iv)
            except Exception:
                self._p5_err("first")
        if not (P5_T1_RESCALE and TIP_FULLCOV):
            return m
        r = self._p5_r()
        if r == 1.0:
            return m
        return m * (1.0 / r)

    def _p5_first(self, mraw, iv):
        st = self._p5()
        if (P5_BRAKE_COUPLE or P5_T1_RESCALE) and TIP_FULLCOV and (_P5_EPN is not None):
            saved = self._alpha_cache
            self._alpha_cache = {}
            try:
                md = np.array(_P5_EPN._alpha(self, None), dtype=float)
            finally:
                self._alpha_cache = saved
            a, bb = (float((mraw * mraw).sum()), float((md * md).sum()))
            if np.isfinite(a) and np.isfinite(bb) and (bb > 0.0):
                st["sa"] += a
                st["sb"] += bb
                st["nr"] += 1
        if not P5_LOG:
            return
        m = mraw * (1.0 / self._p5_r()) if P5_T1_RESCALE and TIP_FULLCOV else mraw
        v_now = np.array(self.Vef[self.ridx], dtype=float)
        old = st["book"].pop(iv - EPN_NB, None)
        if old is not None:
            m0, v0 = old
            ok = np.isfinite(m0) & (np.abs(m0) > 1e-09) & (v0 > 0) & (v_now > 0)
            if ok.any():
                y = np.log(v_now[ok] / v0[ok])
                w = 1.0 / np.maximum(HORIZON * self.s2[ok], 1e-12)
                st["num"] += float((w * m0[ok] * y).sum())
                st["den"] += float((w * m0[ok] ** 2).sum())
                st["n"] += int(ok.sum())
        st["book"][iv] = (m, v_now)
        for kk in [kk for kk in st["book"] if kk <= iv - EPN_NB]:
            st["book"].pop(kk, None)

    def _new_interval(self, market):
        res = super()._new_interval(market)
        if P5_LOG:
            try:
                st = self._p5()
                iv = int(getattr(self, "iv", 0) or 0)
                closing = bool(market.get("closing"))
                key = (iv, closing)
                if (iv % max(int(P5_LOG_EVERY), 1) == 0 or closing) and key != st[
                    "last_log"
                ]:
                    st["last_log"] = key
                    print(
                        "P5LOG " + json.dumps(self.p5_state(), separators=(",", ":")),
                        flush=True,
                    )
            except Exception:
                self._p5_err("log")
        return res

    def p5_state(self):
        st = self._p5()
        den = st["den"]
        x0 = np.array(getattr(self, "x0", []) or [], float)
        xh = np.array(self._accuracy(), float) if len(x0) else x0
        e0 = np.abs(x0 - 0.5)
        keep = e0 > 1e-09
        lr = (
            float(np.sum(np.abs(xh[keep] - 0.5)) / np.sum(e0[keep]))
            if keep.any()
            else None
        )
        t1 = dict(self.__dict__.get("_cal2_n") or {})
        return dict(
            iv=int(getattr(self, "iv", 0) or 0),
            closing=bool(getattr(self, "closing_now", False)),
            sw=[
                int(bool(P5_ACC_SHRINK)),
                int(bool(P5_BRAKE_COUPLE)),
                int(bool(P5_T1_RESCALE)),
                int(bool(TIP_FULLCOV)),
            ],
            beta=st["num"] / den if den > 0 else None,
            beta_sd=(EPN_NB / den) ** 0.5 if den > 0 else None,
            n=st["n"],
            r=round(self._p5_r(), 4),
            r_n=st["nr"],
            acc_edge_ratio=lr,
            shrunk=st["shr"],
            t1=t1,
            err=dict(st["err"]),
        )


P4F_A = True
P4F_B = False
P4F_AN_OPEN = 0.981
P4F_AO_OPEN = 0.705
P4F_AN_LATE = 0.547
P4F_AO_LATE = 0.663
P4F_BETA = 0.602


class _P4FBase(Dealer):
    pass


class Dealer(_P4FBase):
    def _p4f_err(self, k):
        e = self.__dict__.setdefault(
            "p4fst", dict(a_calls=0, a_split=0, b_calls=0, err={})
        )["err"]
        e[k] = e.get(k, 0) + 1

    def _alpha(self, exclude_from=None):
        if not P4F_A or exclude_from is not None:
            return super()._alpha(exclude_from)
        if int(self.u) == 0:
            aN, aO = (float(P4F_AN_OPEN), float(P4F_AO_OPEN))
        else:
            aN, aO = (float(P4F_AN_LATE), float(P4F_AO_LATE))
        ck = (self.iv, self.u, "_p4f", aN, aO)
        cached = self._alpha_cache.get(ck)
        if cached is not None:
            st = self.__dict__.setdefault(
                "p4fst", dict(a_calls=0, a_split=0, b_calls=0, err={})
            )
            st["a_calls"] += 1
            return cached
        m = super()._alpha(None)
        try:
            st = self.__dict__.setdefault(
                "p4fst", dict(a_calls=0, a_split=0, b_calls=0, err={})
            )
            st["a_calls"] += 1
            m = np.asarray(m, dtype=float)
            if aN == aO:
                out = aN * m
            else:
                start = (int(self.iv) - 1) * TICKS
                mo = np.asarray(super()._alpha(start), dtype=float)
                st["a_split"] += 1
                out = aN * (m - mo) + aO * mo
            if not np.isfinite(out).all():
                self._p4f_err("a_nonfinite")
                return m
            self._alpha_cache[ck] = out
            return out
        except Exception:
            self._p4f_err("a")
            return m

    def _p4f_scaled(self, fn, m):
        if not P4F_B:
            return fn()
        I0 = self.I
        try:
            I = np.asarray(I0, dtype=float)
            S = np.log(
                np.maximum(self.C @ self.pub[self.ridx], 1e-12)
                / np.maximum(self.C @ self.fair[self.ridx], 1e-12)
            )
            fdir = self.E @ np.asarray(m, dtype=float)
            Inew = I - (1.0 - float(P4F_BETA)) * S * (S * fdir > 0.0)
            if not np.isfinite(Inew).all():
                raise ValueError("p4f_b")
            self.I = Inew
            self._i_arb_cache = None
            st = self.__dict__.setdefault(
                "p4fst", dict(a_calls=0, a_split=0, b_calls=0, err={})
            )
            st["b_calls"] += 1
        except Exception:
            self.I = I0
            self._p4f_err("b")
            return fn()
        try:
            return fn()
        finally:
            self.I = I0
            self._i_arb_cache = None

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        sup = super()
        return self._p4f_scaled(lambda: sup._target(q, m, cap_l, cap_s, gcap, guard), m)

    def _edges_now(self, m):
        sup = super()
        return self._p4f_scaled(lambda: sup._edges_now(m), m)


P4G_ON = False
P4G_BP = 15.0


def _p4g_c(obj, key=None):
    st = obj.__dict__.get("p4gst")
    if st is None:
        st = obj.__dict__["p4gst"] = dict(
            calls=0, gated_calls=0, sell_cells=0, buy_cells=0, faults=0
        )
    if key is not None:
        st[key] += 1
    return st


class _P4GBase(Dealer):
    pass


class Dealer(_P4GBase):
    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        if not P4G_ON:
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        try:
            st = _p4g_c(self, "calls")
            if self.closing_now or guard:
                return super()._target(q, m, cap_l, cap_s, gcap, guard)
            f = self.is_formula
            vp = self.C @ self.pub[self.ridx]
            z = np.zeros(len(self.pub))
            z[f] = np.log(np.maximum(self.pub[f], 1e-09) / np.maximum(vp[f], 1e-09))
            th = float(P4G_BP) * 0.0001
            gs = f & (q > 0) & (z < -th)
            gb = f & (q < 0) & (z > th)
            if not (gs.any() or gb.any()):
                return super()._target(q, m, cap_l, cap_s, gcap, guard)
            hi, lo = self._bounds(q)
            pu = self.pend_up if self.pend_up is not None else 0.0
            pd = self.pend_dn if self.pend_dn is not None else 0.0
            cl = np.where(gb, np.minimum(cap_l, hi + pu), cap_l)
            cs = np.where(gs, np.minimum(cap_s, pd - lo), cap_s)
            st["gated_calls"] += 1
            st["sell_cells"] += int(gs.sum())
            st["buy_cells"] += int(gb.sum())
        except Exception:
            _p4g_c(self, "faults")
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        return super()._target(q, m, cl, cs, gcap, guard)


P4S_ON = False
P4S_KAPPA = 0.366


class _P4SBase(Dealer):
    pass


class Dealer(_P4SBase):
    def _p4s_pen(self, q):
        n = len(q)
        if self.closing_now:
            return None
        f = self.is_formula
        vp = self.C @ self.pub[self.ridx]
        z = np.zeros(n)
        z[f] = np.log(np.maximum(self.pub[f], 1e-09) / np.maximum(vp[f], 1e-09))
        q = np.asarray(q, dtype=float)
        k = float(P4S_KAPPA)
        pb = np.where(f & (q < 0), k * np.maximum(z, 0.0), 0.0)
        ps = np.where(f & (q > 0), k * np.maximum(-z, 0.0), 0.0)
        if not (pb.any() or ps.any()) or not (
            np.isfinite(pb).all() and np.isfinite(ps).all()
        ):
            return None
        if bool(getattr(self, "_SIDE_COMP", False)):
            mb = ms = np.ones(n)
        else:
            ef = 0.0 if self.closing_now else np.asarray(self.exit_frac, dtype=float)
            mb = np.where(q < 0, 1.0, 1.0 + ef)
            ms = np.where(q > 0, 1.0, 1.0 + ef)
        a = (pb + ps) / (mb + ms)
        return (a, pb - mb * a)

    def _p4s_shifted(self, fn, q):
        if not P4S_ON:
            return fn()
        st = self.__dict__.setdefault("p4sst", dict(calls=0, charged=0, faults=0))
        try:
            st["calls"] += 1
            ab = self._p4s_pen(q)
        except Exception:
            st["faults"] += 1
            ab = None
        if ab is None:
            return fn()
        st["charged"] += 1
        fee0, gap0 = (self.fee, self.gap)
        d = self.__dict__
        had = "_side_shift" in d
        ss0 = d.get("_side_shift")
        try:
            self.fee = fee0 + ab[0]
            self.gap = gap0 + ab[1]
            d["_side_shift"] = (ss0 if ss0 is not None else 0.0) + ab[0]
            return fn()
        finally:
            self.fee, self.gap = (fee0, gap0)
            if had:
                d["_side_shift"] = ss0
            else:
                d.pop("_side_shift", None)

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        sup = super()
        return self._p4s_shifted(
            lambda: sup._target(q, m, cap_l, cap_s, gcap, guard), q
        )

    def _edges_now(self, m):
        sup = super()
        return self._p4s_shifted(
            lambda: sup._edges_now(m), getattr(self, "_q_last", np.zeros(len(self.pub)))
        )


P13_DLY = True
P13_FC = False
P13_PRIOR = True
P13_OPEN_CELLS = False
P13_SIDE_PROTO = True
P13_CAPWALK = True
P13_CAP_RANGE = (0.0025, 0.01)
P13_PRIOR_TAB = {
    (1, 0): (0.000744, 126.0),
    (1, 1): (0.001249, 82.0),
    (2, 0): (0.001694, 108.0),
    (2, 1): (0.002064, 57.0),
}


class _P13Base(Dealer):
    pass


class Dealer(_P13Base):
    def _p13_prep(self):
        st = self.__dict__.get("_p13")
        if st is not None and st["n"] == self._n_prod:
            return st
        n = self._n_prod
        rows = {}
        for p, terms in self.rules.items():
            i = self.idx.get(p)
            if i is not None:
                rows[i] = [self.idx[r] for r, _ in terms if r in self.idx]
        dep = {}

        def depth(i, k=0):
            if i not in rows:
                return 0
            if i not in dep:
                dep[i] = (
                    1 + max([depth(j, k + 1) for j in rows[i]] + [0]) if k < 50 else 1
                )
            return dep[i]

        cls = np.array(
            [min(depth(i), 2) if self.is_formula[i] else 0 for i in range(n)], dtype=int
        )
        st = dict(
            n=n,
            cls=cls,
            num=np.zeros((3, 2, 2)),
            den=np.zeros((3, 2, 2)),
            cnt=np.zeros((3, 2, 2), dtype=int),
            cens=np.zeros((3, 2, 2), dtype=int),
            pend=collections.deque(),
            drop=0,
            faults=0,
        )
        self._p13 = st
        return st

    def _cdelay(self):
        if not P13_DLY or (not P13_OPEN_CELLS and self.__dict__.get("_p13_in_open")):
            return super()._cdelay()
        return 0.0

    def _p13_cell_cost(self):
        st = self._p13_prep()
        cc = st.get("cc")
        if cc is not None and st.get("cc_prior") == P13_PRIOR:
            return cc
        num = st["num"].copy()
        den = st["den"].copy()
        if P13_PRIOR:
            for (c, r), (m0, n0) in P13_PRIOR_TAB.items():
                wbar = (
                    den[c, r, 0] / st["cnt"][c, r, 0] if st["cnt"][c, r, 0] > 0 else 1.0
                )
                num[c, r, 0] += m0 * n0 * wbar
                den[c, r, 0] += n0 * wbar
        cc = np.maximum(np.where(den > 0, num / np.maximum(den, 1e-300), 0.0), 0.0)
        st["cc"] = cc
        st["cc_prior"] = P13_PRIOR
        return cc

    def _p13_pen(self, q):
        pb = np.zeros(self._n_prod)
        ps = np.zeros(self._n_prod)
        path0 = bool(self.__dict__.get("_p13_in_open"))
        if P13_DLY and (not (path0 and (not P13_OPEN_CELLS))):
            st = self._p13_prep()
            path = 0 if path0 else 1
            cc = self._p13_cell_cost()[:, :, path]
            cls = st["cls"]
            c_open, c_red = (cc[cls, 0], cc[cls, 1])
            q = np.asarray(q, dtype=float)
            pb = pb + np.where(q < 0, c_red, c_open)
            ps = ps + np.where(q > 0, c_red, c_open)
        if P13_FC:
            fc = self._p13_fc()
            if fc is not None:
                pb = pb + fc[0]
                ps = ps + fc[1]
        return (pb, ps)

    def _p13_fc(self):
        return None

    def _p13_ab(self, q):
        pb, ps = self._p13_pen(q)
        if not (pb.any() or ps.any()):
            return None
        q = np.asarray(q, dtype=float)
        if P13_SIDE_PROTO and bool(getattr(self, "_SIDE_COMP", False)):
            mb = ms = np.ones(len(q))
        else:
            ef = 0.0 if self.closing_now else np.asarray(self.exit_frac, dtype=float)
            mb = np.where(q < 0, 1.0, 1.0 + ef)
            ms = np.where(q > 0, 1.0, 1.0 + ef)
        a = (pb + ps) / (mb + ms)
        return (a, pb - mb * a)

    def _p13_shifted(self, fn, q):
        if not (P13_DLY or P13_FC):
            return fn()
        try:
            ab = self._p13_ab(q)
        except Exception:
            self.__dict__.setdefault("_p13_faults", [0])[0] += 1
            ab = None
        if ab is None:
            return fn()
        fee0, gap0 = (self.fee, self.gap)
        d = self.__dict__
        had = "_side_shift" in d
        ss0 = d.get("_side_shift")
        try:
            self.fee = fee0 + ab[0]
            self.gap = gap0 + ab[1]
            if P13_SIDE_PROTO:
                d["_side_shift"] = (ss0 if ss0 is not None else 0.0) + ab[0]
            return fn()
        finally:
            self.fee, self.gap = (fee0, gap0)
            if P13_SIDE_PROTO:
                if had:
                    d["_side_shift"] = ss0
                else:
                    d.pop("_side_shift", None)

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        sup = super()
        return self._p13_shifted(
            lambda: sup._target(q, m, cap_l, cap_s, gcap, guard), q
        )

    def _edges_now(self, m):
        sup = super()
        return self._p13_shifted(
            lambda: sup._edges_now(m), getattr(self, "_q_last", np.zeros(len(self.pub)))
        )

    def _p13_note(self, items, path):
        if not P13_DLY:
            return
        try:
            st = self._p13_prep()
            if not items or self.pub is None:
                return
            seen = {}
            rec = []
            q0 = getattr(self, "_q_last", None)
            for p, sd, x, lp in items:
                i = self.idx[p]
                x = float(x)
                lb = seen.get((i, sd), 0.0)
                sg = 1.0 if sd == "BUY" else -1.0
                red = 1 if q0 is not None and float(q0[i]) * sg < 0.0 else 0
                rec.append(
                    (i, sg, x, lp, float(self.pub[i]), lb, red, path, float(self.I[i]))
                )
                seen[i, sd] = lb + x
            st["pend"].append(rec)
            while len(st["pend"]) > 4:
                st["pend"].popleft()
                st["drop"] += 1
        except Exception:
            self.__dict__.setdefault("_p13_faults", [0])[0] += 1

    def _p13_caps(self):
        c = self.__dict__.get("_p13_capv")
        if c is not None and len(c) == self._n_prod:
            return c
        lg = np.log(np.maximum(np.asarray(self.k, float), 1e-09))
        lo, hi = (float(lg.min()), float(lg.max()))
        c_lo, c_hi = P13_CAP_RANGE
        frac = np.zeros_like(lg) if hi == lo else (lg - lo) / (hi - lo)
        c = c_hi * (c_lo / c_hi) ** frac
        self._p13_capv = c
        return c

    def _p13_walk(self, i, sg, x, p0, lb, x0):
        k = max(float(self.k[i]), 1e-09)
        if not P13_CAPWALK:
            return p0 * (lb + 0.5 * (x + 1.0)) / k
        head = max(float(self._p13_caps()[i]) - sg * x0, 0.0)
        room = math.floor(head * k + 1e-09)
        n_in = max(0.0, min(lb + x, room) - lb)
        s_in = (n_in * lb + 0.5 * n_in * (n_in + 1.0)) / k
        return p0 * (s_in + (x - n_in) * head) / max(x, 1e-09)

    def _p13_learn(self, ack):
        st = self._p13_prep()
        exs = ack.get("executions") or (
            [ack["execution"]] if ack.get("execution") else []
        )
        is_trade = (
            "executions" in ack
            or "execution" in ack
            or (
                ack.get("status") == "rejected"
                and ack.get("code") in ("STALE_PRICE", "TRADING_HALTED", "ENDED")
            )
        )
        if not is_trade or not st["pend"]:
            return
        rec = st["pend"].popleft()
        if ack.get("status") == "rejected" and (not exs):
            return
        errs = ack.get("errors") or {}
        ok = [k for k in range(len(rec)) if str(k) not in errs]
        if len(ok) != len(exs):
            st["drop"] += 1
            st["pend"].clear()
            return
        samples = []
        for k, ex in zip(ok, exs):
            i, sg, x, lp, p0, lb, red, path, x0 = rec[k]
            if ex.get("product_id") != self.ids[i] or float(ex.get("quantity", x)) != x:
                st["drop"] += 1
                st["pend"].clear()
                return
            samples.append(
                (i, sg, x, float(ex.get("price", p0)), p0, lb, red, path, x0, False)
            )
        for k, c in errs.items():
            k = int(k)
            if c == "LIMIT" and k < len(rec) and (rec[k][3] is not None):
                i, sg, x, lp, p0, lb, red, path, x0 = rec[k]
                samples.append((i, sg, x, float(lp), p0, lb, red, path, x0, True))
        for i, sg, x, px, p0, lb, red, path, x0, cens in samples:
            walk = self._p13_walk(i, sg, x, p0, lb, x0)
            d = (sg * (px - p0) - walk) / max(p0, 1e-09)
            c = int(st["cls"][i])
            w = x * p0
            if math.isfinite(d) and w > 0:
                st["num"][c, red, path] += d * w
                st["den"][c, red, path] += w
                st["cnt"][c, red, path] += 1
                st["cc"] = None
                if cens:
                    st["cens"][c, red, path] += 1

    def on_market(self, market, portfolio, exchange=None):
        self._p13_in_open = True
        try:
            out = super().on_market(market, portfolio, exchange)
        finally:
            self._p13_in_open = False
        if P13_DLY and out:
            try:
                its = []
                for a in out:
                    for it in a.get("trades", []) or []:
                        its.append(
                            (
                                it["product_id"],
                                it["side"],
                                float(it["quantity"]),
                                it.get("limit_price"),
                            )
                        )
                if len(out) == 1:
                    self._p13_note(its, 0)
            except Exception:
                self.__dict__.setdefault("_p13_faults", [0])[0] += 1
        return out

    def hedge(self, market, portfolio):
        out = super().hedge(market, portfolio)
        if P13_DLY and out:
            try:
                self._p13_note(
                    [
                        (t[0], t[1], float(t[2]), t[3] if len(t) > 3 else None)
                        for t in out
                    ],
                    1,
                )
            except Exception:
                self.__dict__.setdefault("_p13_faults", [0])[0] += 1
        return out

    def on_ack(self, ack):
        res = super().on_ack(ack)
        if P13_DLY:
            try:
                if isinstance(ack, dict):
                    self._p13_learn(ack)
            except Exception:
                self.__dict__.setdefault("_p13_faults", [0])[0] += 1
        return res


BND_EXIT = True
BND_NU_QUOTE = True
T6_KEEP_BASE = True
EXIT_BASE_ON = True
EXIT_BASE = 1.794
EXIT_BASE_BEYOND = 1.846


def _bnd_count(self, key):
    n = self.__dict__.setdefault("_bnd_n", {})
    n[key] = n.get(key, 0) + 1


def _bnd_nu(self, q):
    F = np.maximum(np.asarray(self.fair, float), 1e-09)
    pen = np.where(np.isfinite(self.pen), np.asarray(self.pen, float), np.inf) / F
    ex = np.where(
        q >= 0.0, np.maximum(q - self.smax_l, 0.0), np.maximum(-q - self.smax_s, 0.0)
    )
    nu = np.minimum(
        pen, np.asarray(self.fee, float) + (0.5 * ex + 0.5) / np.maximum(self.k, 1.0)
    )
    return np.where(np.isfinite(nu), nu, 0.0)


def _bnd_nu_rows(self, ii, dq):
    q = getattr(self, "_q_last", None)
    q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
    qi = q[ii]
    after = qi + dq
    L_l = np.asarray(self.smax_l, float)[ii]
    L_s = np.asarray(self.smax_s, float)[ii]
    beyond = (dq > 0) & (after > L_l) | (dq < 0) & (-after > L_s)
    ex = np.where(dq > 0, np.maximum(after - L_l, 0.0), np.maximum(-after - L_s, 0.0))
    F = np.maximum(np.asarray(self.fair, float)[ii], 1e-09)
    pen = np.where(np.isfinite(self.pen), np.asarray(self.pen, float), np.inf)[ii] / F
    nu = np.minimum(
        pen,
        np.asarray(self.fee, float)[ii]
        + (0.5 * ex + 0.5) / np.maximum(np.asarray(self.k, float)[ii], 1.0),
    )
    return np.where(beyond & np.isfinite(nu), nu, 0.0)


class _BNDBase(Dealer):
    pass


class Dealer(_BNDBase):
    @property
    def exit_frac(self):
        base = (
            float(EXIT_BASE) if EXIT_BASE_ON else self.__dict__.get("_bnd_ef_base", 0.5)
        )
        if (
            not BND_EXIT
            or getattr(self, "fair", None) is None
            or getattr(self, "k", None) is None
        ):
            return base
        try:
            mode = self.__dict__.get("_bnd_mode")
            if mode == "inside":
                return base if T6_KEEP_BASE else 0.0
            q = getattr(self, "_q_last", None)
            q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
            fc = np.maximum(np.asarray(self.fee, float), 1e-12)
            if T6_KEEP_BASE:
                ex = np.where(
                    q >= 0.0,
                    np.maximum(q - self.smax_l, 0.0),
                    np.maximum(-q - self.smax_s, 0.0),
                )
                pf = (
                    np.asarray(_t6b_prob(self, ex, _t6b_steps(self, len(q))), float)
                    if T6_HOLD_PROB
                    else 1.0
                )
                nu_v = _t6b_nu_base(self, q) * pf
                vol = float(EXIT_BASE_BEYOND if EXIT_BASE_ON else base) * (1.0 - pf)
                if mode == "beyond":
                    return vol + nu_v / fc
                at = (q >= self.smax_l) | (-q >= self.smax_s)
                return np.where(at, vol + nu_v / fc, base)
            if mode == "beyond":
                return _bnd_nu(self, q) / fc
            at = (q >= self.smax_l) | (-q >= self.smax_s)
            return np.where(at, _bnd_nu(self, q) / fc, 0.0)
        except Exception:
            _bnd_count(self, "ef_fault")
            return base

    @exit_frac.setter
    def exit_frac(self, v):
        self.__dict__["_bnd_ef_base"] = v

    def _alpha_trades(self, q, m, cap_l, cap_s, gcap, guard, dm=None):
        if not BND_EXIT:
            return (
                super()._alpha_trades(q, m, cap_l, cap_s, gcap, guard, dm)
                if dm is not None
                else super()._alpha_trades(q, m, cap_l, cap_s, gcap, guard)
            )
        d = self.__dict__
        prev = d.get("_bnd_mode")
        kw = {} if dm is None else {"dm": dm}
        try:
            d["_bnd_mode"] = "inside"
            nA = super()._alpha_trades(
                q,
                m,
                np.minimum(cap_l, self.smax_l),
                np.minimum(cap_s, self.smax_s),
                gcap,
                guard,
                **kw,
            )
            d["_bnd_mode"] = "beyond"
            nB = super()._alpha_trades(q, m, cap_l, cap_s, gcap, guard, **kw)
        except Exception:
            _bnd_count(self, "two_pass_fault")
            d["_bnd_mode"] = prev
            return super()._alpha_trades(q, m, cap_l, cap_s, gcap, guard, **kw)
        finally:
            d["_bnd_mode"] = prev
        tB = q + nB
        use_b = (tB > self.smax_l) | (tB < -self.smax_s)
        _bnd_count(self, "two_pass")
        d.setdefault("_bnd_beyond", [0, 0])
        d["_bnd_beyond"][0] += int(use_b.sum())
        d["_bnd_beyond"][1] += len(q)
        return np.where(use_b, nB, nA)

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        if not BND_EXIT:
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        d = self.__dict__
        prev = d.get("_bnd_mode")
        try:
            d["_bnd_mode"] = "inside"
            tA = super()._target(
                q,
                m,
                np.minimum(cap_l, self.smax_l),
                np.minimum(cap_s, self.smax_s),
                gcap,
                guard,
            )
            d["_bnd_mode"] = "beyond"
            tB = super()._target(q, m, cap_l, cap_s, gcap, guard)
        except Exception:
            _bnd_count(self, "target_fault")
            d["_bnd_mode"] = prev
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        finally:
            d["_bnd_mode"] = prev
        use_b = (tB > self.smax_l) | (tB < -self.smax_s)
        _bnd_count(self, "target_two_pass")
        d.setdefault("_bnd_beyond_t", [0, 0])
        d["_bnd_beyond_t"][0] += int(use_b.sum())
        d["_bnd_beyond_t"][1] += len(q)
        return np.where(use_b, tB, tA)

    def bnd_state(self):
        return dict(
            BND_EXIT=BND_EXIT,
            BND_NU_QUOTE=BND_NU_QUOTE,
            n=dict(self.__dict__.get("_bnd_n") or {}),
            beyond=list(self.__dict__.get("_bnd_beyond") or [0, 0]),
            beyond_target=list(self.__dict__.get("_bnd_beyond_t") or [0, 0]),
        )


BND_NU_GROUP = True
T4_EDGE_GROUP = True
T4_QUOTE_GROUP = True
SIZE_AT_Q = True
GCAP_GUARD = True


def _t348_count(self, key, n=1):
    d = self.__dict__.setdefault("_t348_n", {})
    d[key] = d.get(key, 0) + n


def _t348_nu_group(self):
    F = np.maximum(np.asarray(self.fair, float), 1e-09)
    nu_m = (
        np.asarray(self.fee, float) + 1.0 / np.maximum(np.asarray(self.k, float), 1.0)
    ) * F
    ng = len(self.g_ses)
    out = np.zeros(ng)
    gpen = self.__dict__.get("_w6_gpen") or {}
    for gi in range(ng):
        mem = np.nonzero(self.G[gi] > 0)[0]
        if not len(mem):
            continue
        v = float(np.min(nu_m[mem] / self.G[gi, mem]))
        pg = gpen.get(gi)
        if pg is not None and math.isfinite(float(pg)):
            v = min(v, float(pg))
        out[gi] = v
    return out


def _t4q_group_rows(self, ii, dq):
    out = np.zeros(len(ii))
    try:
        if not len(self.g_ses):
            return out
        q = getattr(self, "_q_last", None)
        q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
        gq = self.G @ q
        nu_g = _t348_nu_group(self)
        F = np.maximum(np.asarray(self.fair, float), 1e-09)
        for r in range(len(ii)):
            i = int(ii[r])
            d = float(dq[r])
            if d == 0.0:
                continue
            for gi in np.nonzero(self.G[:, i])[0]:
                L = float(self.g_ses[gi])
                b = float(gq[gi])
                a = b + float(self.G[gi, i]) * d
                add = max(abs(a) - L, 0.0) - (
                    max(abs(b) - L, 0.0) if a * b > 0.0 else 0.0
                )
                if add > 0.0 and math.isfinite(float(nu_g[gi])):
                    out[r] += float(nu_g[gi]) * add / (abs(d) * F[i])
    except Exception:
        _bnd_count(self, "t4q_fault")
        return np.zeros(len(ii))
    return out


def _t4_sided(self, q):
    q = np.asarray(q, float)
    G = np.asarray(self.G, float)
    gq = G @ q
    nu_g = np.asarray(_t348_nu_group(self), float)
    nu_g = np.where(np.isfinite(nu_g), nu_g, 0.0)
    F = np.maximum(np.asarray(self.fair, float), 1e-09)
    s = G * gq[:, None]
    aw = np.abs(G)
    pb = np.where(s >= 0.0, aw, 0.0).T @ nu_g / F
    ps = np.where(s <= 0.0, aw, 0.0).T @ nu_g / F
    return (np.where(np.isfinite(pb), pb, 0.0), np.where(np.isfinite(ps), ps, 0.0))


class _T4Base(Dealer):
    pass


class Dealer(_T4Base):
    @property
    def _SIDE_COMP(self):
        return bool(BND_EXIT or BND_NU_GROUP)

    @property
    def exit_frac(self):
        d = self.__dict__
        a = d.get("_side_shift")
        if a is None or not (BND_EXIT or BND_NU_GROUP):
            return super().exit_frac
        fee_s = self.fee
        try:
            fee_u = np.asarray(fee_s, float) - a
            self.fee = fee_u
            try:
                ef = np.asarray(super().exit_frac, float)
            finally:
                self.fee = fee_s
            return fee_u * ef / np.maximum(fee_u + a, 1e-12)
        except Exception:
            _t348_count(self, "ef_shift_fault")
            return super().exit_frac

    @exit_frac.setter
    def exit_frac(self, v):
        self.__dict__["_bnd_ef_base"] = v

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        grp = bool(BND_NU_GROUP)
        ex = bool(BND_EXIT)
        if not (grp or (ex and (SIZE_AT_Q or GCAP_GUARD))):
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        d = self.__dict__
        keep = {k: d.get(k, None) for k in ("_bnd_mode", "_t4_mode")}
        had_ss = "_side_shift" in d
        ss0 = d.get("_side_shift")
        had_q = "_q_last" in d
        q_prev = d.get("_q_last")
        fee0, gap0 = (self.fee, self.gap)
        base = _BNDBase._target
        failed = False
        try:
            if SIZE_AT_Q:
                d["_q_last"] = np.asarray(q, float)
            gA = np.minimum(gcap, self.g_ses) if grp else gcap
            if ex:
                d["_bnd_mode"] = "inside"
                tA = base(
                    self,
                    q,
                    m,
                    np.minimum(cap_l, self.smax_l),
                    np.minimum(cap_s, self.smax_s),
                    gA,
                    guard,
                )
                d["_bnd_mode"] = "beyond"
            else:
                tA = base(self, q, m, cap_l, cap_s, gA, guard)
                d["_t4_mode"] = "beyond"
            if grp:
                pb, ps = _t4_sided(self, q)
                a = 0.5 * (pb + ps)
                b = 0.5 * (pb - ps)
                self.fee = fee0 + a
                self.gap = gap0 + b
                d["_side_shift"] = (ss0 if ss0 is not None else 0.0) + a
            tB = base(self, q, m, cap_l, cap_s, gcap, guard)
        except Exception:
            failed = True
            _t348_count(self, "target_fault")
        finally:
            self.fee, self.gap = (fee0, gap0)
            for k, v in keep.items():
                d[k] = v
            if had_ss:
                d["_side_shift"] = ss0
            else:
                d.pop("_side_shift", None)
            if SIZE_AT_Q:
                if had_q:
                    d["_q_last"] = q_prev
                else:
                    d.pop("_q_last", None)
        if failed:
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        use_b = np.zeros(len(q), dtype=bool)
        if grp and len(self.g_ses):
            g_beyond = np.abs(self.G @ tB) > self.g_ses
            if g_beyond.any():
                use_b = use_b | (np.abs(self.G[g_beyond]).sum(axis=0) > 0)
        if ex:
            use_b = use_b | (tB > self.smax_l) | (tB < -self.smax_s)
        res = np.where(use_b, tB, tA)
        if GCAP_GUARD and len(self.g_ses):
            lim = (
                np.maximum(
                    np.asarray(gcap, float), np.abs(self.G @ np.asarray(q, float))
                )
                + 1e-06
            )
            if (np.abs(self.G @ res) > lim).any():
                _t348_count(self, "gcap_guard")
                res = tB
        _t348_count(self, "target_two_pass")
        _t348_count(self, "use_b", int(np.sum(use_b)))
        _t348_count(self, "decisions", len(q))
        return res

    def _edges_now(self, m):
        up, dn, slope = super()._edges_now(m)
        if (
            not (BND_NU_GROUP and T4_EDGE_GROUP)
            or self.closing_now
            or (not len(self.g_ses))
        ):
            return (up, dn, slope)
        try:
            q = getattr(self, "_q_last", None)
            q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
            G = np.asarray(self.G, float)
            gq = G @ q
            nu_g = np.asarray(_t348_nu_group(self), float)
            at = np.abs(gq) >= np.asarray(self.g_ses, float)
            nu_at = np.where(at & np.isfinite(nu_g), nu_g, 0.0)
            F = np.maximum(np.asarray(self.fair, float), 1e-09)
            s = G * gq[:, None]
            aw = np.abs(G)
            add_up = np.where(s > 0.0, aw, 0.0).T @ nu_at / F
            add_dn = np.where(s < 0.0, aw, 0.0).T @ nu_at / F
            add_up = np.where(np.isfinite(add_up), add_up, 0.0)
            add_dn = np.where(np.isfinite(add_dn), add_dn, 0.0)
            _t348_count(
                self,
                "edge_group",
                int(np.count_nonzero(add_up) + np.count_nonzero(add_dn)),
            )
            return (up - add_up, dn - add_dn, slope)
        except Exception:
            _t348_count(self, "edge_fault")
            return (up, dn, slope)

    def t4_state(self):
        return dict(
            BND_NU_GROUP=BND_NU_GROUP,
            T4_EDGE_GROUP=T4_EDGE_GROUP,
            T4_QUOTE_GROUP=T4_QUOTE_GROUP,
            SIZE_AT_Q=SIZE_AT_Q,
            GCAP_GUARD=GCAP_GUARD,
            n=dict(self.__dict__.get("_t348_n") or {}),
        )


T6_HOLD_PROB = True
T6_HOLD_MED_IV = 4.0
_t6b_nu_base = _bnd_nu
_t6b_rows_base = _bnd_nu_rows
_t6b_group_base = _t348_nu_group


def _t6b_prob(self, excess, step):
    try:
        left = max(float(self.n_intervals) - 1.0 - float(self.iv or 0), 0.0)
        ex = np.maximum(np.asarray(excess, float), 0.0)
        st = np.maximum(np.asarray(step, float), 1.0)
        tau = np.maximum(left - (ex + 1.0) / st, 0.0)
        p = np.exp(-math.log(2.0) * tau / max(float(T6_HOLD_MED_IV), 1e-09))
        return np.where(np.isfinite(p), p, 1.0)
    except Exception:
        _bnd_count(self, "t6b_fault")
        return 1.0


def _t6b_steps(self, n):
    s = self.__dict__.get("_cl_s")
    return np.ones(n) if s is None or len(s) != n else np.asarray(s, float)


def _bnd_nu(self, q):
    nu = _t6b_nu_base(self, q)
    if not T6_HOLD_PROB:
        return nu
    q = np.asarray(q, float)
    ex = np.where(
        q >= 0.0, np.maximum(q - self.smax_l, 0.0), np.maximum(-q - self.smax_s, 0.0)
    )
    return nu * _t6b_prob(self, ex, _t6b_steps(self, len(q)))


def _bnd_nu_rows(self, ii, dq):
    nu = _t6b_rows_base(self, ii, dq)
    if not T6_HOLD_PROB:
        return nu
    q = getattr(self, "_q_last", None)
    q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
    after = q[ii] + dq
    L_l = np.asarray(self.smax_l, float)[ii]
    L_s = np.asarray(self.smax_s, float)[ii]
    ex = np.where(dq > 0, np.maximum(after - L_l, 0.0), np.maximum(-after - L_s, 0.0))
    return nu * _t6b_prob(self, ex, _t6b_steps(self, len(self.pub))[ii])


def _t348_nu_group(self):
    out = _t6b_group_base(self)
    if not T6_HOLD_PROB or not len(out):
        return out
    q = getattr(self, "_q_last", None)
    q = np.zeros(len(self.pub)) if q is None else np.asarray(q, float)
    exg = np.maximum(np.abs(self.G @ q) - np.asarray(self.g_ses, float), 0.0)
    sg = self.__dict__.get("_cl_sg")
    sg = (
        np.ones(len(out))
        if sg is None or len(sg) != len(out)
        else np.asarray(sg, float)
    )
    return out * _t6b_prob(self, exg, sg)


class _NQBase(Dealer):
    pass


class Dealer(_NQBase):
    def _u4_body(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
            self._new_interval(market)
        self._observe(market, boundary=False)
        if U4_E11A:
            _u4_pub_snap(self)
        if self.s7_P is None:
            self._s7_curves()
        q = self._positions(portfolio)
        self._settle_inflight(portfolio)
        hi, lo = self._bounds(q)
        m = self._alpha()
        X = q * self.V @ self.E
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
        oid, ii, dq, cl = ([], [], [], [])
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
        if BND_NU_QUOTE:
            res = res - np.sign(dq_a) * val * _bnd_nu_rows(self, ii_a, dq_a)
        if T4_QUOTE_GROUP:
            res = res - np.sign(dq_a) * val * _t4q_group_rows(self, ii_a, dq_a)
        res = np.where(cap_l[ii_a] - hi[ii_a] >= qty_a, np.minimum(res, pa), res)
        res = np.where(cap_s[ii_a] + lo[ii_a] >= qty_a, np.maximum(res, pb), res)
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
        B = a * (fair - res) / fair * 10000.0
        bonus = self._s7_bonus(cells, qty_a, nt)
        EG = self.s7_EG
        price = fair[:, None] * (1.0 + a[:, None] * EG[None, :] * 0.0001)
        tk = self.tick[ii_a][:, None]
        a2 = a[:, None]
        price = a2 * np.ceil(a2 * (price / tk) - 1e-09) * tk
        conc_r = -a2 * (price - fair[:, None]) / fair[:, None] * 10000.0
        u4c = self.__dict__.get("_u4_cdf9") if U4_E11A else None
        if u4c is not None:
            pub_o = self.pub[ii_a]
            pub_o = np.where(np.isfinite(pub_o) & (pub_o > 0.0), pub_o, fair)[:, None]
            conc_s = -a2 * (price - pub_o) / pub_o * 10000.0
            ed = U4_E
            cr = np.clip(conc_s / self.__dict__["_u4_scale"], ed[0], ed[-1])
            kb = np.searchsorted(ed, cr, side="right") - 1
            np.clip(kb, 0, len(ed) - 2, out=kb)
            cdf_s = u4c
            fl = cdf_s.ravel()
            base = (cells // 3 * cdf_s.shape[1])[:, None] + kb
        else:
            ed = self.s7_edges
            cr = np.clip(conc_r, ed[0], ed[-1])
            kb = np.searchsorted(ed, cr, side="right") - 1
            np.clip(kb, 0, len(ed) - 2, out=kb)
            cdf_s = self.s7_cdf
            fl = cdf_s.ravel()
            base = (cells * cdf_s.shape[1])[:, None] + kb
        c_lo = fl[base]
        c_hi = fl[base + 1]
        P_r = c_lo + (cr - ed[kb]) / (ed[kb + 1] - ed[kb]) * (c_hi - c_lo)
        if u4c is not None:
            self.__dict__["_u4_last"] = (conc_s, P_r, cells)
        value = a[:, None] * (price - res[:, None]) * qty_a[:, None] + bonus[:, None]
        obj = value * P_r
        ng = obj.shape[1]
        j = ng - 1 - np.argmax(obj[:, ::-1], axis=1)
        best = obj[np.arange(len(ii)), j]
        px = price[np.arange(len(ii)), j]
        fin_l = None
        if SAFE_ROW_ISOLATE and (
            not (np.isfinite(best).all() and np.isfinite(px).all())
        ):
            fin = np.isfinite(best) & np.isfinite(px)
            best = np.where(fin, best, -1.0)
            px = np.where(fin, px, 0.0)
            fin_l = fin.tolist()
            _safe_count(self, "rows_isolated", int((~fin).sum()))
        cells_l = cells.tolist()
        nt_l = nt.tolist()
        B_l = B.tolist()
        er_l = conc_r[np.arange(len(ii)), j].tolist()
        cur_sample = self.s7_cur_sample
        for k, o in enumerate(oid):
            if fin_l is None or fin_l[k]:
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
        if SAFE_QUOTE_EXC_SCRUB:
            s7_q_live, qmap_live = (s7_q, qmap)
            s7_q, qmap = ({}, {})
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
                hi_l[i] + up_l[i] + d <= cap_l_l[i]
                if d > 0.0
                else lo_l[i] - dn_l[i] + d >= -cap_s_l[i]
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
                    (abs(gq_l[gi] + w * d) < abs(gq_l[gi]) for gi, w in gp_i)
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
                floor(px_l[k] / t + 1e-09) * t
                if d > 0.0
                else ceil(px_l[k] / t - 1e-09) * t
            )
            if p <= 0.0:
                out[o] = None
                continue
            out[o] = round(p, 10)
            jk = j_l[k]
            e = er_l[k]
            legs = 0.0 if bonus_l[k] <= 0.0 else 1.0
            s7_q[o] = (cells_l[k], e, B_l[k], nt_l[k], legs, int(qty_l[k]))
            jj = jk - eg_off
            jj = 0 if jj < 0 else 65 if jj > 65 else jj
            lq.append((i, d, jj, cl[k]))
            if c_live:
                qmap[o] = (jj, cl[k])
        if SAFE_QUOTE_EXC_SCRUB:
            s7_q_live.update(s7_q)
            if qmap:
                qmap_live.update(qmap)
        self.pend_up = np.array(up_l)
        self.pend_dn = np.array(dn_l)
        self.lq = lq
        return out


P6_RES_MARG = False
P6_CALL_ROOM = False
P6_LAG_MEAS = False
P6_FILL_PRIOR = 0.103
P6_FILL_PRIOR_N = 150.0


def _p6c(self, k, v=1):
    c = self.__dict__.get("_p6n")
    if c is None:
        c = self.__dict__["_p6n"] = {}
    c[k] = c.get(k, 0) + v


def _p6_tail(sizes, p, top):
    dist = [1.0] + [0.0] * top
    for s in sizes:
        s = int(s)
        if s <= 0:
            continue
        new = [x * (1.0 - p) for x in dist]
        for k in range(top + 1):
            if dist[k]:
                j = k + s if k + s <= top else top
                new[j] += dist[k] * p
        dist = new
    tail = [0.0] * (top + 2)
    acc = 0.0
    for k in range(top, -1, -1):
        acc += dist[k]
        tail[k] = acc
    return tail


class _P6Base(Dealer):
    pass


class Dealer(_P6Base):
    def p6_state(self):
        f = self.__dict__.get("_p6f") or [0.0, 0.0]
        return dict(
            RES=bool(P6_RES_MARG),
            CALL=bool(P6_CALL_ROOM),
            LAG=bool(P6_LAG_MEAS),
            fills=f[0],
            quotes=f[1],
            p=self._p6_p(),
            n=dict(self.__dict__.get("_p6n") or {}),
        )

    def _p6_p(self):
        f = self.__dict__.get("_p6f") or [0.0, 0.0]
        return (P6_FILL_PRIOR * P6_FILL_PRIOR_N + f[0]) / (P6_FILL_PRIOR_N + f[1])

    def _p6_learn(self, portfolio):
        try:
            pi = (portfolio or {}).get("interval_id")
            ct = (portfolio or {}).get("customer_trades")
            if pi is None or ct is None:
                return
            pi, ct = (int(pi), int(ct))
            last = self.__dict__.get("_p6_last")
            self.__dict__["_p6_last"] = (pi, ct)
            if last is None or pi <= last[0]:
                return
            nq = self.__dict__.get("_p6_lqn") or {}
            quotes = float(sum((v for k, v in nq.items() if last[0] <= k < pi)))
            for k in [k for k in nq if k < pi]:
                del nq[k]
            fills = float(max(ct - last[1], 0))
            if quotes > 0:
                f = self.__dict__.setdefault("_p6f", [0.0, 0.0])
                f[0] += min(fills, quotes)
                f[1] += quotes
        except Exception:
            _p6c(self, "learn_fail")

    def quote(self, orders, market, portfolio):
        out = super().quote(orders, market, portfolio)
        if P6_RES_MARG:
            try:
                iv = market.get("interval_id")
                if iv is not None and (not market.get("closing")):
                    self.__dict__.setdefault("_p6_lqn", {})[int(iv)] = len(
                        self.lq or ()
                    )
            except Exception:
                _p6c(self, "lqn_fail")
        return out

    def on_market(self, market, portfolio, exchange=None):
        if P6_RES_MARG:
            self._p6_learn(portfolio)
        return super().on_market(market, portfolio, exchange)

    def hedge(self, market, portfolio):
        if P6_RES_MARG:
            self._p6_learn(portfolio)
        return super().hedge(market, portfolio)

    def _p6_pend(self, q, cap_l, cap_s, m):
        if self.closing_now or self.pend_up is None or self.pend_dn is None:
            return None
        if self.n_intervals - self.iv < self.ramp:
            return None
        pu0 = np.asarray(self.pend_up, float)
        pd0 = np.asarray(self.pend_dn, float)
        if not ((pu0 > 0).any() or (pd0 > 0).any()):
            return None
        hi, lo = self._bounds(q)
        up, dn, slope = self._edges_now(m)
        p = self._p6_p()
        pfrac = self.pen / np.maximum(self.pub, 1e-09)
        rcap = self.mrisk - self.margin
        sizes = {}
        for i, d, _j, _c in self.lq or ():
            sizes.setdefault((int(i), 1 if d > 0 else -1), []).append(abs(float(d)))
        pu, pd = (pu0.copy(), pd0.copy())
        for side, res, room, rroom, edge in (
            (1, pu0, cap_l - hi, rcap - hi, up),
            (-1, pd0, cap_s + lo, rcap + lo, dn),
        ):
            out = pu if side > 0 else pd
            for i in np.nonzero(res > 0)[0].tolist():
                if self.in_group[i] or edge[i] <= 0:
                    continue
                R = int(round(res[i]))
                A = int(np.floor(room[i] + 1e-09))
                if R <= 0 or A <= 0:
                    continue
                umax_risk = int(np.floor(rroom[i] - res[i] + 1e-09))
                u0 = max(A - R, 0)
                hi_u = min(A, umax_risk)
                if hi_u <= u0:
                    continue
                sz = sizes.get((i, side), [])
                tot = sum(sz)
                if tot < R:
                    sz = sz + [R - tot]
                tail = _p6_tail(sz, p, R)
                u = u0
                while u < hi_u:
                    k = A - u
                    risk = tail[k] if 0 <= k <= R else 0.0 if k > R else 1.0
                    if edge[i] - slope[i] * u <= pfrac[i] * risk:
                        break
                    u += 1
                if u > u0:
                    out[i] = float(A - u)
                    _p6c(self, "res_lots", u - u0)
                    _p6c(self, "res_cells")
        return (pu, pd)

    def _p6_swap(self, q, cap_l, cap_s, m):
        if not P6_RES_MARG:
            return None
        try:
            eff = self._p6_pend(q, cap_l, cap_s, m)
        except Exception:
            _p6c(self, "pend_fail")
            return None
        if eff is None:
            return None
        old = (self.pend_up, self.pend_dn)
        self.pend_up, self.pend_dn = eff
        return old

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        if not (P6_RES_MARG or P6_CALL_ROOM or P6_LAG_MEAS):
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        old_p = self._p6_swap(q, cap_l, cap_s, m)
        ml0, rb0 = (self.max_lots, self.race_bp)
        try:
            if P6_CALL_ROOM:
                try:
                    self.max_lots = np.maximum(
                        float(ml0), np.floor(np.maximum(cap_l, cap_s))
                    )
                except Exception:
                    self.max_lots = ml0
            if P6_LAG_MEAS and self.lagging:
                self.race_bp = 0.0
                _p6c(self, "lag_calls")
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        finally:
            self.max_lots, self.race_bp = (ml0, rb0)
            if old_p is not None:
                self.pend_up, self.pend_dn = old_p

    def _slices(self, q, cap_l, cap_s, guard):
        if not P6_RES_MARG:
            return super()._slices(q, cap_l, cap_s, guard)
        try:
            m = self._alpha()
        except Exception:
            return super()._slices(q, cap_l, cap_s, guard)
        old_p = self._p6_swap(q, cap_l, cap_s, m)
        try:
            return super()._slices(q, cap_l, cap_s, guard)
        finally:
            if old_p is not None:
                self.pend_up, self.pend_dn = old_p


P2_RACE_OPEN = True
P2_OPEN_REMAINDER = True
P2_VER_CADENCE = True
P2_LIMIT_NOHOLD = True
P2_OPEN_NOGUARD = True
P2_VC_CLOCKS = 10
P2_LOG = True


def _p2d(self):
    d = self.__dict__.get("_p2")
    if d is None:
        d = self.__dict__["_p2"] = dict(
            cur=None, iv=None, clk0=None, pv0=None, t0=None, om=False, or_armed=False
        )
    return d


def _p2_new_rec(iv, lag):
    return dict(
        iv=iv,
        lag=int(lag),
        om_path="none",
        om_lots=0.0,
        om_items=0,
        om_want=0.0,
        om_maxlot=0,
        om_lagcap=0,
        h=[0] * 11,
        s=[0] * 11,
        lots=[0.0] * 11,
        blk_ver=0,
        blk_rej=0,
        blk_cad=0,
        idle_want=0,
        or_fired=0,
        vc_open=0,
        ln_kept=0,
        ng_kept=0,
        t_ms=[],
        lim_err=0,
        oth_err=0,
        om_recv_ms=None,
        om_dur_ms=None,
        om_gdrop=0,
        om_dlcut=0,
        h_gdrop=0,
        h_dlcut=0,
        h_dur_max01=0.0,
    )


def _p2_items(out):
    n, lots = (0, 0.0)
    try:
        if isinstance(out, list):
            for a in out:
                if isinstance(a, dict) and a.get("type") == "trades":
                    for t in a.get("trades") or ():
                        n += 1
                        lots += abs(float(t.get("quantity") or 0.0))
                elif isinstance(a, (list, tuple)) and len(a) >= 3:
                    n += 1
                    lots += abs(float(a[2]))
    except Exception:
        pass
    return (n, lots)


def _p2_emit(r):
    try:
        print("P2LOG " + json.dumps(r, separators=(",", ":")), flush=True)
    except Exception:
        pass


class _P2Base(Dealer):
    pass


class Dealer(_P2Base):
    def p2_state(self):
        d = self.__dict__.get("_p2") or {}
        return dict(
            switches=dict(
                RACE_OPEN=P2_RACE_OPEN,
                OPEN_REMAINDER=P2_OPEN_REMAINDER,
                VER_CADENCE=P2_VER_CADENCE,
                LIMIT_NOHOLD=P2_LIMIT_NOHOLD,
                OPEN_NOGUARD=P2_OPEN_NOGUARD,
                VC_CLOCKS=P2_VC_CLOCKS,
            ),
            cur=d.get("cur"),
        )

    def _g_filter(self, res, portfolio, elapsed):
        d = self.__dict__.get("_p2")
        if (
            P2_OPEN_NOGUARD
            and d is not None
            and d.get("om")
            and res
            and (elapsed > self.t_guard)
        ):
            d["ng_n"] = d.get("ng_n", 0) + 1
            return res
        return super()._g_filter(res, portfolio, elapsed)

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        d = self.__dict__.get("_p2")
        if not (P2_RACE_OPEN and d is not None and d.get("om")):
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        lag = self.lagging
        try:
            self.lagging = False
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        finally:
            self.lagging = lag

    def _edges_now(self, m):
        d = self.__dict__.get("_p2")
        if not (P2_RACE_OPEN and d is not None and d.get("om")):
            return super()._edges_now(m)
        lag = self.lagging
        try:
            self.lagging = False
            return super()._edges_now(m)
        finally:
            self.lagging = lag

    def on_market(self, market, portfolio, exchange=None):
        d = _p2d(self)
        t0 = time.perf_counter()
        try:
            recv = None
            if market.get("closes_at") is not None and (not market.get("closing")):
                recv = (
                    time.time()
                    - (
                        float(market["closes_at"])
                        - float(market.get("interval_seconds") or 5.0)
                    )
                ) * 1000.0
        except Exception:
            recv = None
        g0 = (getattr(self, "g_st", None) or {}).get("dropped", 0)
        c0 = (getattr(self, "dl_st", None) or {}).get("slices_cut", 0)
        ng0 = d.get("ng_n", 0)
        d["om"] = True
        try:
            out = super().on_market(market, portfolio, exchange)
        finally:
            d["om"] = False
        try:
            iv = int(market.get("interval_id") or 0)
            closing = bool(market.get("closing"))
            if not closing and d.get("iv") != iv:
                if P2_LOG and d.get("cur") is not None:
                    _p2_emit(d["cur"])
                d["iv"], d["clk0"], d["pv0"], d["t0"] = (
                    iv,
                    int(self.clk_seq),
                    market.get("price_version"),
                    t0,
                )
                d["cur"] = _p2_new_rec(iv, bool(self.lagging)) if P2_LOG else None
                r = d["cur"]
                n_it, lots = _p2_items(out)
                d["or_armed"] = bool(n_it)
                if r is not None:
                    r["om_items"], r["om_lots"] = (n_it, lots)
                    r["om_path"] = (
                        "sent"
                        if n_it
                        else "of"
                        if self.inflight is not None or _of_list(self)
                        else "none"
                    )
                    if (
                        self.T is not None
                        and getattr(self, "_q_last", None) is not None
                    ):
                        w = np.abs(self.T - getattr(self, "_q_last", None))
                        r["om_want"] = float(w.sum())
                        r["om_maxlot"] = int(
                            np.count_nonzero(w >= self.max_lots - 1e-09)
                        )
                        r["om_lagcap"] = int(
                            bool(self.lagging)
                            and float(w.sum()) >= self.call_lots - 1e-09
                        )
                    r["om_recv_ms"] = None if recv is None else round(recv, 1)
                    r["om_dur_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    r["om_gdrop"] = int(
                        (getattr(self, "g_st", None) or {}).get("dropped", 0) - g0
                    )
                    r["om_dlcut"] = int(
                        (getattr(self, "dl_st", None) or {}).get("slices_cut", 0) - c0
                    )
                    r["ng_kept"] = int(d.get("ng_n", 0) - ng0)
                    if n_it:
                        r["t_ms"].append(0.0)
                        r["h"][0] += 0
                        r["s"][0] += 1
                        r["lots"][0] += lots
            elif closing and P2_LOG and (d.get("cur") is not None):
                _p2_emit(d["cur"])
                d["cur"] = None
        except Exception:
            pass
        return out

    def hedge(self, market, portfolio):
        d = _p2d(self)
        pre = None
        try:
            iv = int(market.get("interval_id") or 0)
            closing = bool(market.get("closing"))
            pv = market.get("price_version")
            same_iv = d.get("iv") == iv and (not closing)
            ci = (
                int(self.clk_seq) - int(d["clk0"])
                if same_iv and d.get("clk0") is not None
                else 10
            )
            new_cf = int(portfolio.get("customer_trades") or 0) > int(
                getattr(self, "_last_ct", 0) or 0
            )
            pre = dict(
                ci=max(0, min(10, ci)),
                ver=not new_cf and pv is not None and (pv == self.last_send_pv),
                rej=not new_cf
                and self.reject_clk is not None
                and (self.reject_clk == self.clk_seq),
                cad=not new_cf and self.sent_seq == self.clk_seq,
            )
            if P2_OPEN_REMAINDER and same_iv and d.get("or_armed"):
                d["or_armed"] = False
                self.sent_seq = -1
                self.reject_clk = None
                self.last_send_pv = None
                self.need_T = True
                if d.get("cur") is not None:
                    d["cur"]["or_fired"] += 1
            elif (
                P2_VER_CADENCE
                and same_iv
                and (ci < P2_VC_CLOCKS)
                and (pv is not None)
                and (pv != self.last_send_pv)
            ):
                if self.sent_seq == self.clk_seq:
                    self.sent_seq = -1
                    if d.get("cur") is not None:
                        d["cur"]["vc_open"] += 1
                self.need_T = True
            elif same_iv:
                d["or_armed"] = False
        except Exception:
            pre = None
        th = time.perf_counter()
        g0 = (getattr(self, "g_st", None) or {}).get("dropped", 0)
        c0 = (getattr(self, "dl_st", None) or {}).get("slices_cut", 0)
        out = super().hedge(market, portfolio)
        if P2_LOG and pre is not None:
            try:
                r = d.get("cur")
                if r is not None and d.get("iv") == int(market.get("interval_id") or 0):
                    c = pre["ci"]
                    r["h"][c] += 1
                    r["h_gdrop"] += int(
                        (getattr(self, "g_st", None) or {}).get("dropped", 0) - g0
                    )
                    r["h_dlcut"] += int(
                        (getattr(self, "dl_st", None) or {}).get("slices_cut", 0) - c0
                    )
                    if c <= 1:
                        r["h_dur_max01"] = round(
                            max(r["h_dur_max01"], (time.perf_counter() - th) * 1000.0),
                            1,
                        )
                    n_it, lots = _p2_items(out)
                    if n_it:
                        r["s"][c] += 1
                        r["lots"][c] += lots
                        if len(r["t_ms"]) < 4 and d.get("t0") is not None:
                            r["t_ms"].append(
                                round((time.perf_counter() - d["t0"]) * 1000.0, 1)
                            )
                    else:
                        if pre["ver"]:
                            r["blk_ver"] += 1
                        elif pre["rej"]:
                            r["blk_rej"] += 1
                        elif pre["cad"]:
                            r["blk_cad"] += 1
                        if (
                            self.T is not None
                            and getattr(self, "_q_last", None) is not None
                            and (
                                float(
                                    np.abs(
                                        self.T - getattr(self, "_q_last", None)
                                    ).sum()
                                )
                                >= 1.0
                            )
                        ):
                            r["idle_want"] += 1
            except Exception:
                pass
        return out

    def on_ack(self, ack):
        r0 = self.__dict__.get("reject_clk")
        out = super().on_ack(ack)
        try:
            if isinstance(ack, dict) and (
                "executions" in ack
                or "execution" in ack
                or ack.get("status") == "rejected"
            ):
                errs = ack.get("errors") or {}
                codes = list(errs.values())
                lim_only = (
                    bool(codes)
                    and all((c == "LIMIT" for c in codes))
                    and (ack.get("status") != "rejected")
                )
                r = (self.__dict__.get("_p2") or {}).get("cur")
                if r is not None:
                    r["lim_err"] += sum((1 for c in codes if c == "LIMIT"))
                    r["oth_err"] += sum((1 for c in codes if c != "LIMIT"))
                if P2_LIMIT_NOHOLD and lim_only and (self.reject_clk != r0):
                    self.reject_clk = r0
                    if r is not None:
                        r["ln_kept"] += 1
        except Exception:
            pass
        return out


P7_FIELD = True
P7_REL = True
P7_PNL_FIELD = [
    220459.61,
    191294.37,
    181981.64,
    174062.33,
    172600.09,
    170149.98,
    135757.66,
    127946.88,
    120566.77,
    120235.83,
    117207.61,
    110760.51,
    102187.44,
    97327.22,
    88524.43,
    84455.38,
    70909.54,
    51078.78,
    44833.81,
    15075.02,
]
P7_PNL_US = 96647.81
P7_BOOK_US = 130000.0
P7_REL_SD = 0.42
P7_ABS_SD = 41455.0
P7_P_POS = 0.91
P7_PRIOR_REL = P7_BOOK_US / 400.0
P7_PRIOR_ABS = 393.6


class _P7Base(Dealer):
    pass


class Dealer(_P7Base):
    def _p7_values(self, p):
        if P7_REL:
            st = self.s7_st
            iv = int(self.iv or 0)
            left = max(self.n_intervals - iv, 0)
            book_now = float(st["eq"]) - float(st["cust_net"])
            rate = (book_now + P7_PRIOR_REL * W_P) / (iv + W_P)
            g = (book_now + rate * left) / P7_BOOK_US
            if math.isfinite(g) and g > 0.0:
                return (
                    np.array(P7_PNL_FIELD, float) * g,
                    P7_REL_SD * P7_PNL_US * g,
                    P7_PRIOR_REL,
                )
        return (np.array(P7_PNL_FIELD, float), P7_ABS_SD, P7_PRIOR_ABS)

    def _pts_plan(self):
        p = self.__dict__.get("pt")
        if not P7_FIELD or not isinstance(p, dict) or "field" not in p:
            return super()._pts_plan()
        keys = ("field", "field_fast", "field_slow", "sig", "p_pos", "prior_rate")
        keep = {k: p[k] for k in keys if k in p}
        try:
            f, sd, prior = self._p7_values(p)
            p["field"] = f
            p["field_fast"] = f
            p["field_slow"] = f
            p["sig"] = float(sd)
            p["p_pos"] = float(P7_P_POS)
            p["prior_rate"] = float(prior)
            self.__dict__["_p7_last"] = (
                int(self.iv or 0),
                float(f[0]),
                float(sd),
                float(prior),
            )
        except Exception:
            p.update(keep)
            return super()._pts_plan()
        try:
            return super()._pts_plan()
        finally:
            p.update(keep)


EST_CAP_RANGE = (0.0025, 0.01)
EST_DAMPING = 0.015
TRACKER_LR = True
TLR_PI0 = 0.5
TLR_PI0_N = 1.0
TLR_LOG_PRIOR_ODDS = 0.0
TLR_CUT = 0.0
TLR_OWN_MAX_IV = 2
TLR_LOG_FLOOR = -1000.0
_TLR_V4_OBSERVE = _BaseDealer._observe
_TLR_LOG2PI = math.log(2.0 * math.pi)


def _tlr_count(self, key):
    n = self.__dict__.setdefault("_tlr_n", {})
    n[key] = n.get(key, 0) + 1


def _tlr_lognorm(x, var):
    return -0.5 * (_TLR_LOG2PI + np.log(var)) - 0.5 * x * x / var


def _tlr_pi(self):
    ps, pn = self.__dict__.get("_tlr_pi") or [0.0, 0]
    n = len(self.ids)
    pi = (TLR_PI0 * TLR_PI0_N + ps) / (TLR_PI0_N + pn)
    return min(max(pi, 1.0 / (n + 1)), n / (n + 1.0))


def _tlr_caps(self):
    d = self.__dict__
    c = d.get("_tlr_capv")
    if c is not None and len(c) == len(self.ids):
        return c
    lg = np.log(np.maximum(self.k, 1e-09))
    lo, hi = (float(lg.min()), float(lg.max()))
    c_lo, c_hi = EST_CAP_RANGE
    frac = np.zeros_like(lg) if hi == lo else (lg - lo) / (hi - lo)
    c = c_hi * (c_lo / c_hi) ** frac
    d["_tlr_capv"] = c
    return c


def _tlr_logf_imp(self, d, w):
    b = 2.0 * _tlr_caps(self) + w
    return np.where(np.abs(d) <= b, -np.log(2.0 * b), TLR_LOG_FLOOR)


def _tlr_root_ll(self, d, k, pi, w, lf):
    r = self.ridx
    mu = self.I[r] * (self.decay[r] ** k - 1.0)
    vr = (
        k * self.s2
        + w[r] * w[r] / 6.0
        + (self.decay_sd * self.I[r]) ** 2
        + k * self.var_g[r]
    )
    return np.logaddexp(
        math.log1p(-pi) + _tlr_lognorm(d[r] - mu, vr), math.log(pi) + lf[r]
    )


def _tlr_clock_ll(self, d, k, pi, w, lf):
    r, f = (self.ridx, self.is_formula)
    I = self.I
    mu = I * (self.decay**k - 1.0) + self.gap * (PHI**k - 1.0)
    dsd2 = (self.decay_sd * I) ** 2
    rnd = w * w / 6.0
    lg = np.empty(len(d))
    vr = k * self.s2 + rnd[r] + dsd2[r] + k * self.var_g[r]
    zr = d[r] - mu[r]
    lg[r] = _tlr_lognorm(zr, vr)
    Ef = self.E[f]
    pred = mu[f] + Ef @ zr
    vf = k * self.var_g[f] + rnd[f] + dsd2[f] + Ef * Ef @ (rnd[r] + dsd2[r])
    lg[f] = _tlr_lognorm(d[f] - pred, vf)
    return np.logaddexp(math.log1p(-pi) + lg, math.log(pi) + lf) + np.log(w)


def _tlr_rival_ll(d, w, lf):
    ch = d != 0
    nc = int(ch.sum())
    nu = len(d) - nc
    lb = math.lgamma(nc + 1) + math.lgamma(nu + 1) - math.lgamma(nc + nu + 2)
    return lb + float(np.sum(np.where(ch, lf + np.log(w), 0.0)))


def _tlr_own_ll(self, d, w, lf, pi, own):
    n = len(d)
    lo_p, hi_p = (1.0 / (n + 1), n / (n + 1.0))
    ch = d != 0
    h = 0.5 * self.tick
    lw = np.log(w)
    ll = np.where(ch, math.log(pi) + lf + lw, math.log1p(-pi))
    caps = _tlr_caps(self)
    idx = np.array(sorted(own), dtype=int)
    sg = np.array([own[i][0] for i in idx], dtype=float)
    lots = np.array([own[i][1] for i in idx], dtype=float)
    x = np.minimum(lots / np.maximum(self.k[idx], 1e-09), 2.0 * caps[idx])
    po = np.clip(self.pub[idx] * np.expm1(x) / (2.0 * h[idx]), lo_p, hi_p)
    bnd = x + w[idx]
    di = d[idx]
    ok = (np.sign(di) == sg) & (np.abs(di) <= bnd)
    lown = np.where(ok, -np.log(bnd), TLR_LOG_FLOOR)
    l_ch = (
        np.logaddexp(math.log1p(-pi) + np.log(po) + lown, math.log(pi) + lf[idx])
        + lw[idx]
    )
    l_un = math.log1p(-pi) + np.log1p(-po)
    ll[idx] = np.where(ch[idx], l_ch, l_un)
    rpos = [j for j, ri in enumerate(self.ridx.tolist()) if ri in own]
    if rpos and EST_DAMPING > 0:
        rp = np.array(rpos, dtype=int)
        ri = self.ridx[rp]
        xr = np.array(
            [
                own[int(i)][0]
                * min(
                    own[int(i)][1] / max(float(self.k[int(i)]), 1e-09),
                    2.0 * float(caps[int(i)]),
                )
                for i in ri
            ]
        )
        mlog = EST_DAMPING * (self.E[:, rp] @ xr)
        child = self.is_formula & (mlog != 0.0)
        child[idx] = False
        ci = np.nonzero(child)[0]
        if len(ci):
            pc = np.clip(self.pub[ci] * np.abs(mlog[ci]) / (2.0 * h[ci]), lo_p, hi_p)
            bc = np.abs(mlog[ci]) + w[ci]
            lc = np.where(np.abs(d[ci]) <= bc, -np.log(2.0 * bc), TLR_LOG_FLOOR)
            c_ch = (
                np.logaddexp(math.log1p(-pi) + np.log(pc) + lc, math.log(pi) + lf[ci])
                + lw[ci]
            )
            c_un = math.log1p(-pi) + np.log1p(-pc)
            ll[ci] = np.where(ch[ci], c_ch, c_un)
    return float(ll.sum())


def _tlr_old_rule(self, d):
    return (
        int((d == 0).sum()) <= self.still_max
        and float(np.median(np.abs(d) / self.sdY)) >= self.clock_z
    )


def _tlr_pending(self):
    net = {}
    for b in self.__dict__.get("_tlr_batches") or ():
        for i, (s, q) in b["prods"].items():
            net[i] = net.get(i, 0.0) + s * q
    return {i: (1.0 if v > 0 else -1.0, abs(v)) for i, v in net.items() if v != 0.0}


def _tlr_classify(self, d, kmax):
    try:
        pi = _tlr_pi(self)
        w = self.tick / self.pub
        lf = _tlr_logf_imp(self, d, w)
        k = 1
        if kmax > 1:
            best = None
            for kk in range(1, int(kmax) + 1):
                s = float(np.sum(_tlr_root_ll(self, d, kk, pi, w, lf)))
                if best is None or s > best:
                    best, k = (s, kk)
        Lc = float(np.sum(_tlr_clock_ll(self, d, k, pi, w, lf)))
        llr_r = Lc - _tlr_rival_ll(d, w, lf) + TLR_LOG_PRIOR_ODDS
        own = _tlr_pending(self)
        llr_o = (
            Lc - _tlr_own_ll(self, d, w, lf, pi, own) + TLR_LOG_PRIOR_ODDS
            if own
            else None
        )
        if not math.isfinite(llr_r) or (
            llr_o is not None and (not math.isfinite(llr_o))
        ):
            raise ValueError("llr")
        clock = llr_r > TLR_CUT and (llr_o is None or llr_o > TLR_CUT)
        return (clock, k if clock else 0, llr_r, llr_o)
    except Exception:
        _tlr_count(self, "fallback")
        c = _tlr_old_rule(self, d)
        return (c, 1 if c else 0, None, None)


def _tlr_versions(self, market):
    dd = self.__dict__
    pv, v0 = (market.get("price_version"), dd.get("_tlr_v"))
    if not isinstance(pv, int) or not isinstance(v0, int) or pv <= v0:
        return (1, 0)
    own = sum(
        (
            1
            for b in dd.get("_tlr_batches") or ()
            if b.get("v_imp") is not None and v0 < b["v_imp"] <= pv
        )
    )
    return (pv - v0, own)


def _tlr_after_view(self, market):
    dd = self.__dict__
    try:
        pv = market.get("price_version")
        iv = int(market.get("interval_id") or 0)
        keep = []
        for b in dd.get("_tlr_batches") or ():
            if (
                b.get("v_imp") is not None
                and isinstance(pv, int)
                and (b["v_imp"] <= pv)
            ):
                continue
            if iv - int(b.get("iv") or iv) >= TLR_OWN_MAX_IV:
                _tlr_count(self, "batch_stale")
                continue
            keep.append(b)
        dd["_tlr_batches"] = keep
        if isinstance(pv, int):
            dd["_tlr_v"] = pv
    except Exception:
        _tlr_count(self, "batch_fault")


def _tlr_observe(self, market, boundary):
    if not TRACKER_LR:
        return _TLR_V4_OBSERVE(self, market, boundary)
    dd = self.__dict__
    prices = market["prices"]
    pub = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.ids])
    if SAFE_INSTALL_CHECK and (not np.isfinite(pub).all()):
        pub = np.where(np.isfinite(pub), pub, 0.0)
        _safe_count(self, "price_nonfinite")
    if self.pub is None:
        self.pub = np.where(pub > 0, pub, 1.0)
        self._levels()
        dd["_tlr_u"] = 0
        dd["_tlr_iv"] = int(market.get("interval_id") or 0)
        dd["_tlr_v"] = (
            market.get("price_version")
            if isinstance(market.get("price_version"), int)
            else None
        )
        dd["_tlr_pi"] = [0.0, 0]
        return
    pub = np.where(pub > 0, pub, self.pub)
    if not boundary and np.array_equal(pub, self.pub):
        return
    I_prev = self.I.copy() if SAFE_INSTALL_CHECK else None
    d = np.log(pub / self.pub)
    closing = bool(market.get("closing"))
    u0 = int(dd.get("_tlr_u") or 0)
    llr_r = llr_o = None
    if boundary:
        iv_new = int(market.get("interval_id") or 0)
        iv_old = int(dd.get("_tlr_iv") or iv_new)
        k = max(1, TICKS - 1 - u0 + 1 + TICKS * max(0, iv_new - iv_old - 1))
        clock = True
        dd["_tlr_u"] = 0
        dd["_tlr_iv"] = iv_new
        _tlr_count(self, "boundary")
    else:
        try:
            dv, own_v = _tlr_versions(self, market)
            kmax = max(1, dv - own_v)
            if not closing:
                kmax = min(kmax, max(1, TICKS - 1 - u0))
        except Exception:
            kmax = 1
            _tlr_count(self, "version_fault")
        clock, k, llr_r, llr_o = _tlr_classify(self, d, kmax)
        if clock:
            dd["_tlr_u"] = u0 + k
    if clock:
        if k > 1:
            _tlr_count(self, "k_multi")
        dI = self.I * (self.decay**k - 1.0)
        dg = self.gap * (PHI**k - 1.0)
        y = d - dI - dg
        var = (
            k * self.var_g
            + (self.tick / pub) ** 2 / 6.0
            + (self.decay_sd * self.I) ** 2
        )
        w = 1.0 / np.sqrt(var)
        keep = np.ones(len(d), dtype=bool)
        x = np.zeros(len(self.ridx))
        for _ in range(3):
            Aw = self.E[keep] * w[keep, None]
            bw = y[keep] * w[keep]
            if SAFE_INSTALL_CHECK and (
                not (np.isfinite(Aw).all() and np.isfinite(bw).all())
            ):
                x = np.zeros(len(self.ridx))
                res = y - self.E @ x
                _safe_count(self, "fit_nonfinite")
                break
            try:
                x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
            except np.linalg.LinAlgError:
                if not SAFE_INSTALL_CHECK:
                    raise
                x = np.zeros(len(self.ridx))
                res = y - self.E @ x
                _safe_count(self, "fit_linalg")
                break
            res = y - self.E @ x
            new_keep = np.abs(res) * w <= 4.0
            if np.array_equal(new_keep, keep) or new_keep.sum() < len(x):
                break
            keep = new_keep
        self.root_move = x
        gain = np.where(keep, (self.decay_sd * self.I) ** 2 / var, 1.0)
        self.I += dI + gain * res
        if not boundary:
            self.u = min(self.u + k, TICKS - 1)
            _tlr_count(self, "clock")
        self.dbg = (int(keep.sum()), k == 1)
    else:
        k = 0
        self.I += d
        self.dbg = (0, False)
        try:
            pi_s = dd.setdefault("_tlr_pi", [0.0, 0])
            pi_s[0] += float((d != 0).sum()) / len(d)
            pi_s[1] += 1
        except Exception:
            _tlr_count(self, "pi_fault")
        _tlr_count(self, "impact")
    dd["_tlr_last"] = (bool(clock), int(k), llr_r, bool(boundary), llr_o)
    _tlr_after_view(self, market)
    self.I = np.clip(self.I, -0.05, 0.05)
    if I_prev is not None and (not np.isfinite(self.I).all()):
        self.I = np.where(np.isfinite(self.I), self.I, I_prev)
        _safe_count(self, "inst_I")
    self.pub = pub
    self._levels(clock_step=clock)


_BaseDealer._observe = _tlr_observe


def _tlr_items(out):
    res = []
    stack = [out]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if "trades" in o:
                stack.append(o.get("trades"))
            elif "product_id" in o:
                res.append((o.get("product_id"), o.get("side"), o.get("quantity")))
        elif isinstance(o, (list, tuple)):
            if len(o) >= 3 and isinstance(o[0], str) and (o[1] in ("BUY", "SELL")):
                res.append((o[0], o[1], o[2]))
            else:
                stack.extend(list(o)[::-1])
    return res


class _TLRBase(Dealer):
    pass


class Dealer(_TLRBase):
    def __init__(self, **kw):
        d = self.__dict__
        d["_tlr_batches"] = []
        d["_tlr_lot"] = None
        d["_tlr_last"] = None
        d["_tlr_n"] = {}
        d["_tlr_pi"] = [0.0, 0]
        d["_tlr_u"] = 0
        d["_tlr_iv"] = None
        d["_tlr_v"] = None
        super().__init__(**kw)

    def tracker_lr_state(self):
        d = self.__dict__
        ps, pn = d.get("_tlr_pi") or [0.0, 0]
        return dict(
            on=bool(TRACKER_LR),
            last=d.get("_tlr_last"),
            pi=(TLR_PI0 * TLR_PI0_N + ps) / (TLR_PI0_N + pn),
            pi_views=int(pn),
            pending=len(d.get("_tlr_batches") or ()),
            counts=dict(d.get("_tlr_n") or {}),
            u=d.get("_tlr_u"),
            iv=d.get("_tlr_iv"),
        )

    def _tlr_note_sent(self, out, market):
        if not TRACKER_LR:
            return
        try:
            items = _tlr_items(out)
            if not items or not getattr(self, "ready", False):
                return
            d = self.__dict__
            if d.get("_tlr_lot") is None:
                pr = market.get("products") or {}
                d["_tlr_lot"] = {
                    p: float((pr.get(p) or {}).get("lot_size") or 1.0) for p in self.ids
                }
            prods = {}
            for pid, side, qty in items:
                i = self.idx.get(pid)
                if i is None or side not in ("BUY", "SELL"):
                    continue
                q = float(qty) / d["_tlr_lot"].get(pid, 1.0)
                s = 1.0 if side == "BUY" else -1.0
                prods[i] = prods.get(i, 0.0) + s * q
            prods = {
                i: (1.0 if v > 0 else -1.0, abs(v))
                for i, v in prods.items()
                if v != 0.0
            }
            if prods:
                d["_tlr_batches"].append(
                    dict(
                        prods=prods,
                        iv=int(market.get("interval_id") or 0),
                        v_imp=None,
                        acked=False,
                    )
                )
        except Exception:
            _tlr_count(self, "sent_fault")

    def _tlr_note_ack(self, ack):
        if not TRACKER_LR:
            return
        try:
            if not isinstance(ack, dict):
                return
            is_trade = (
                "executions" in ack
                or "execution" in ack
                or (
                    ack.get("status") == "rejected"
                    and ack.get("code") in ("STALE_PRICE", "TRADING_HALTED", "ENDED")
                )
            )
            if not is_trade:
                return
            d = self.__dict__
            open_ = [b for b in d.get("_tlr_batches") or () if not b["acked"]]
            if not open_:
                return
            b = open_[0]
            sent = tuple(sorted(b["prods"]))
            if ack.get("status") == "rejected":
                d["_tlr_batches"].remove(b)
                _tlr_count(self, "batch_rejected")
                self._tlr_blog_add(b, "rejected", sent, ())
                return
            exs = ack.get("executions") or (
                [ack["execution"]] if ack.get("execution") else []
            )
            exs = [e for e in exs if isinstance(e, dict)]
            if not exs:
                d["_tlr_batches"].remove(b)
                _tlr_count(self, "batch_unfilled")
                self._tlr_blog_add(b, "unfilled", sent, ())
                return
            lot = d.get("_tlr_lot") or {}
            prods, pvs = ({}, [])
            for e in exs:
                i = self.idx.get(e.get("product_id"))
                if i is None or e.get("side") not in ("BUY", "SELL"):
                    continue
                q = float(e.get("quantity") or 0.0) / lot.get(e.get("product_id"), 1.0)
                prods[i] = prods.get(i, 0.0) + (q if e.get("side") == "BUY" else -q)
                if isinstance(e.get("price_version"), int):
                    pvs.append(e["price_version"])
            b["prods"] = {
                i: (1.0 if v > 0 else -1.0, abs(v))
                for i, v in prods.items()
                if v != 0.0
            }
            b["acked"] = True
            b["v_imp"] = max(pvs) + 1 if pvs else None
            _tlr_count(self, "batch_acked")
            self._tlr_blog_add(b, "acked", sent, tuple(sorted(b["prods"])))
            if not b["prods"]:
                d["_tlr_batches"].remove(b)
        except Exception:
            _tlr_count(self, "ack_fault")

    def _tlr_blog_add(self, b, how, sent, exe):
        try:
            lg = self.__dict__.setdefault("_tlr_blog", [])
            lg.append((b.get("iv"), how, sent, exe, b.get("v_imp")))
            if len(lg) > 4000:
                del lg[:2000]
        except Exception:
            _tlr_count(self, "blog_fault")

    def tlr_batch_log(self):
        d = self.__dict__
        return dict(
            log=list(d.get("_tlr_blog") or ()),
            acked=int((d.get("_tlr_n") or {}).get("batch_acked", 0)),
        )

    def on_market(self, market, portfolio, exchange=None):
        out = super().on_market(market, portfolio, exchange)
        self._tlr_note_sent(out, market)
        return out

    def hedge(self, market, portfolio):
        out = super().hedge(market, portfolio)
        self._tlr_note_sent(out, market)
        return out

    def on_ack(self, ack):
        out = super().on_ack(ack)
        self._tlr_note_ack(ack)
        return out


FIT_FIX = True
FF_PI0 = 0.04
FF_PI0_N = 1.0
FF_I_RANGE = 0.05
FF_NIT = 20
FF_TOL = 1e-07
_FF_V4_OBSERVE = _BaseDealer._observe


def _ff_count(self, key):
    n = self.__dict__.setdefault("_ff_n", {})
    n[key] = n.get(key, 0) + 1


def _ff_logmix(r2, s2v, lc, li):
    a = lc - 0.5 * (np.log(2.0 * math.pi * s2v) + r2 / s2v)
    tot = np.logaddexp(a, li)
    return (tot, np.exp(li - tot))


def _ff_pi(self):
    s, n = self.__dict__.get("_ff_pi") or (0.0, 0)
    pi = (FF_PI0 * FF_PI0_N + s) / (FF_PI0_N + n)
    N = len(self.ids)
    return min(max(pi, 1.0 / (N + 1)), N / (N + 1.0))


def _ff_prior_var(self, market):
    vp = np.array(self.s2, dtype=float)
    try:
        iv = market.get("interval_id")
        evs = market.get("events") or ()
        if iv is not None and evs:
            iv = int(iv)
            rpos = {p: j for j, p in enumerate(self.roots)}
            for e in evs:
                j = rpos.get(e.get("product_id"))
                if j is None:
                    continue
                key = (
                    e.get("product_id"),
                    e.get("first_interval"),
                    e.get("last_interval"),
                )
                first, last = (
                    int(e.get("first_interval") or 0),
                    int(e.get("last_interval") or 0),
                )
                if key in self.ev_done or iv < first or iv > last:
                    continue
                m = max(float(e.get("mean_abs_pct") or 1.0) / 100.0, 0.0001)
                vp[j] = vp[j] + m * m
    except Exception:
        _ff_count(self, "prior_fault")
        vp = np.array(self.s2, dtype=float)
    return vp


def _ff_fit(self, y, var, vp, pi):
    E = self.E
    n, m = E.shape
    ridx = np.asarray(self.ridx)
    lc = math.log1p(-pi)
    li = math.log(pi) - math.log(2.0 * FF_I_RANGE)
    P = 1.0 / vp
    w0 = 1.0 / var
    dg = np.diag_indices(m)

    def normal(om):
        A = E.T * om @ E
        A[dg] += P
        return A

    def solve(om):
        return np.linalg.solve(normal(om), E.T @ (om * y))

    def objective(x):
        r = y - E @ x
        tot, p = _ff_logmix(r * r, var, lc, li)
        return (float(tot.sum() - 0.5 * np.sum(x * x * P)), p)

    def em(x):
        for _ in range(FF_NIT):
            r = y - E @ x
            _, p = _ff_logmix(r * r, var, lc, li)
            xn = solve((1.0 - p) * w0)
            done = float(np.max(np.abs(xn - x))) < FF_TOL
            x = xn
            if done:
                break
        obj, p = objective(x)
        return (x, obj, p)

    x_own = y[ridx].copy()
    fm = np.ones(n, dtype=bool)
    fm[ridx] = False
    x_frm = solve(np.where(fm, w0, 0.0))
    x_all = solve(w0)
    r_base = y - E @ x_own
    nz = E != 0.0
    best, bestv = (None, None)
    for cand in (x_own, x_frm, x_all):
        dlt = cand - x_own
        R = r_base[:, None] - E * dlt[None, :]
        tot, _ = _ff_logmix(R * R, var[:, None], lc, li)
        v = np.where(nz, tot, 0.0).sum(axis=0) - 0.5 * cand * cand * P
        if best is None:
            best, bestv = (cand.copy(), v)
        else:
            up = v > bestv
            best = np.where(up, cand, best)
            bestv = np.where(up, v, bestv)
    xa, oa, pa = em(best)
    xb, ob, pb = em(x_all)
    if ob > oa:
        x, p_em, start = (xb, pb, 1)
    else:
        x, p_em, start = (xa, pa, 0)
    om = (1.0 - p_em) * w0
    S = np.linalg.inv(normal(om))
    r = y - E @ x
    v = np.sum(E @ S * E, axis=1)
    h = np.minimum(np.maximum(om * v, 0.0), 1.0 - 1e-12)
    r_loo = r / (1.0 - h)
    s2b = var + v / (1.0 - h)
    _, p_b = _ff_logmix(r_loo * r_loo, s2b, lc, li)
    g = (self.decay_sd * self.I) ** 2 / s2b
    book = (p_b + (1.0 - p_b) * g) * r_loo
    if not (
        np.isfinite(x).all() and np.isfinite(book).all() and np.isfinite(p_em).all()
    ):
        raise ValueError("non-finite fit")
    return (x, book, p_b, p_em, start)


def _ff_observe(self, market, boundary):
    if not FIT_FIX:
        return _FF_V4_OBSERVE(self, market, boundary)
    prices = market["prices"]
    pub = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.ids])
    if SAFE_INSTALL_CHECK and (not np.isfinite(pub).all()):
        pub = np.where(np.isfinite(pub), pub, 0.0)
        _safe_count(self, "price_nonfinite")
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
        try:
            dI = self.I * (self.decay - 1.0)
            dgap = self.gap * (PHI - 1.0)
            y = d - dI - dgap
            var = (
                self.var_g
                + (self.tick / pub) ** 2 / 6.0
                + (self.decay_sd * self.I) ** 2
            )
            pi = _ff_pi(self)
            x, book, p_b, p_em, start = _ff_fit(
                self, y, var, _ff_prior_var(self, market), pi
            )
        except Exception:
            _ff_count(self, "fallback")
            return _FF_V4_OBSERVE(self, market, boundary)
        I_prev = self.I.copy() if SAFE_INSTALL_CHECK else None
        self.root_move = x
        self.I += dI + book
        if not boundary:
            self.u = min(self.u + 1, TICKS - 1)
        self.dbg = (int((p_b < 0.5).sum()), True)
        dd = self.__dict__
        s, nv = dd.get("_ff_pi") or (0.0, 0)
        dd["_ff_pi"] = (s + float(np.mean(p_em)), nv + 1)
        dd["_ff_p"] = p_b
        dd["_ff_last"] = (
            int(start),
            int((p_b >= 0.5).sum()),
            float(pi),
            bool(boundary),
        )
        _ff_count(self, "fit")
    else:
        I_prev = self.I.copy() if SAFE_INSTALL_CHECK else None
        self.I += d
        self.dbg = (0, False)
    self.I = np.clip(self.I, -0.05, 0.05)
    if I_prev is not None and (not np.isfinite(self.I).all()):
        self.I = np.where(np.isfinite(self.I), self.I, I_prev)
        _safe_count(self, "inst_I")
    self.pub = pub
    self._levels(clock_step=clock)


def _ff_state(self):
    d = self.__dict__
    s, nv = d.get("_ff_pi") or (0.0, 0)
    return dict(
        on=bool(FIT_FIX),
        last=d.get("_ff_last"),
        pi=(FF_PI0 * FF_PI0_N + s) / (FF_PI0_N + nv),
        pi_views=int(nv),
        counts=dict(d.get("_ff_n") or {}),
    )


_BaseDealer._observe = _ff_observe
_BaseDealer.fit_fix_state = _ff_state
_V6_PARENT_OBSERVE = _BaseDealer._observe


def _v6_count(self, key):
    n = self.__dict__.setdefault("_v6_n", {})
    n[key] = n.get(key, 0) + 1


def _v6_fit(self, market, y, var, k, boundary):
    try:
        pi = _ff_pi(self)
        vp = _ff_prior_var(self, market)
        if k > 1:
            vp = vp + (k - 1) * np.asarray(self.s2, dtype=float)
        x, book, p_b, p_em, start = _ff_fit(self, y, var, vp, pi)
    except Exception:
        _ff_count(self, "fallback")
        return None
    dd = self.__dict__
    s, nv = dd.get("_ff_pi") or (0.0, 0)
    dd["_ff_pi"] = (s + float(np.mean(p_em)), nv + 1)
    dd["_ff_p"] = p_b
    dd["_ff_last"] = (int(start), int((p_b >= 0.5).sum()), float(pi), bool(boundary))
    _ff_count(self, "fit")
    return (x, book, p_b)


def _v6_observe11(self, market, boundary):
    dd = self.__dict__
    prices = market["prices"]
    pub = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.ids])
    if SAFE_INSTALL_CHECK and (not np.isfinite(pub).all()):
        pub = np.where(np.isfinite(pub), pub, 0.0)
        _safe_count(self, "price_nonfinite")
    if self.pub is None:
        self.pub = np.where(pub > 0, pub, 1.0)
        self._levels()
        dd["_tlr_u"] = 0
        dd["_tlr_iv"] = int(market.get("interval_id") or 0)
        dd["_tlr_v"] = (
            market.get("price_version")
            if isinstance(market.get("price_version"), int)
            else None
        )
        dd["_tlr_pi"] = [0.0, 0]
        return
    pub = np.where(pub > 0, pub, self.pub)
    if not boundary and np.array_equal(pub, self.pub):
        return
    I_prev = self.I.copy() if SAFE_INSTALL_CHECK else None
    d = np.log(pub / self.pub)
    closing = bool(market.get("closing"))
    u0 = int(dd.get("_tlr_u") or 0)
    llr_r = llr_o = None
    if boundary:
        iv_new = int(market.get("interval_id") or 0)
        iv_old = int(dd.get("_tlr_iv") or iv_new)
        k = max(1, TICKS - 1 - u0 + 1 + TICKS * max(0, iv_new - iv_old - 1))
        clock = True
        dd["_tlr_u"] = 0
        dd["_tlr_iv"] = iv_new
        _tlr_count(self, "boundary")
    else:
        try:
            dv, own_v = _tlr_versions(self, market)
            kmax = max(1, dv - own_v)
            if not closing:
                kmax = min(kmax, max(1, TICKS - 1 - u0))
        except Exception:
            kmax = 1
            _tlr_count(self, "version_fault")
        clock, k, llr_r, llr_o = _tlr_classify(self, d, kmax)
        if clock:
            dd["_tlr_u"] = u0 + k
    if clock:
        if k > 1:
            _tlr_count(self, "k_multi")
        dI = self.I * (self.decay**k - 1.0)
        dg = self.gap * (PHI**k - 1.0)
        y = d - dI - dg
        var = (
            k * self.var_g
            + (self.tick / pub) ** 2 / 6.0
            + (self.decay_sd * self.I) ** 2
        )
        ff = _v6_fit(self, market, y, var, k, boundary)
        if ff is not None:
            x, book, p_b = ff
            self.root_move = x
            self.I += dI + book
            if not boundary:
                self.u = min(self.u + k, TICKS - 1)
                _tlr_count(self, "clock")
            self.dbg = (int((p_b < 0.5).sum()), k == 1)
        else:
            w = 1.0 / np.sqrt(var)
            keep = np.ones(len(d), dtype=bool)
            x = np.zeros(len(self.ridx))
            for _ in range(3):
                Aw = self.E[keep] * w[keep, None]
                bw = y[keep] * w[keep]
                if SAFE_INSTALL_CHECK and (
                    not (np.isfinite(Aw).all() and np.isfinite(bw).all())
                ):
                    x = np.zeros(len(self.ridx))
                    res = y - self.E @ x
                    _safe_count(self, "fit_nonfinite")
                    break
                try:
                    x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
                except np.linalg.LinAlgError:
                    if not SAFE_INSTALL_CHECK:
                        raise
                    x = np.zeros(len(self.ridx))
                    res = y - self.E @ x
                    _safe_count(self, "fit_linalg")
                    break
                res = y - self.E @ x
                new_keep = np.abs(res) * w <= 4.0
                if np.array_equal(new_keep, keep) or new_keep.sum() < len(x):
                    break
                keep = new_keep
            self.root_move = x
            gain = np.where(keep, (self.decay_sd * self.I) ** 2 / var, 1.0)
            self.I += dI + gain * res
            if not boundary:
                self.u = min(self.u + k, TICKS - 1)
                _tlr_count(self, "clock")
            self.dbg = (int(keep.sum()), k == 1)
    else:
        k = 0
        self.I += d
        self.dbg = (0, False)
        try:
            pi_s = dd.setdefault("_tlr_pi", [0.0, 0])
            pi_s[0] += float((d != 0).sum()) / len(d)
            pi_s[1] += 1
        except Exception:
            _tlr_count(self, "pi_fault")
        _tlr_count(self, "impact")
    dd["_tlr_last"] = (bool(clock), int(k), llr_r, bool(boundary), llr_o)
    _tlr_after_view(self, market)
    self.I = np.clip(self.I, -0.05, 0.05)
    if I_prev is not None and (not np.isfinite(self.I).all()):
        self.I = np.where(np.isfinite(self.I), self.I, I_prev)
        _safe_count(self, "inst_I")
    self.pub = pub
    self._levels(clock_step=clock)


def _v6_observe(self, market, boundary):
    if TRACKER_LR and FIT_FIX:
        return _v6_observe11(self, market, boundary)
    return _V6_PARENT_OBSERVE(self, market, boundary)


_BaseDealer._observe = _v6_observe


def _v6_state(self):
    return dict(
        tracker_lr=bool(TRACKER_LR),
        fit_fix=bool(FIT_FIX),
        cell=f"{int(bool(TRACKER_LR))}{int(bool(FIT_FIX))}",
        counts=dict(self.__dict__.get("_v6_n") or {}),
    )


_BaseDealer.v6_state = _v6_state
T1E_ON = True
T1E_TOL = 1e-05
_t1e_parent = _cal2b_fullcov_r1


def _cal2b_fullcov_r1(self, exclude_from, exact=True, warm=True):
    if not T1E_ON:
        return _t1e_parent(self, exclude_from, exact=exact, warm=warm)
    global EP_TOL
    tol0 = EP_TOL
    EP_TOL = T1E_TOL
    try:
        return _t1e_parent(self, exclude_from, exact=exact, warm=warm)
    finally:
        EP_TOL = tol0


class _T1EBase(Dealer):
    pass


class Dealer(_T1EBase):
    def t1e_state(self):
        return dict(
            T1E_ON=T1E_ON, T1E_TOL=T1E_TOL, n=dict(self.__dict__.get("_cal2_n") or {})
        )


P2_STALE_SKIP_OC = True


def _oc_d(self):
    d = self.__dict__.get("_oc")
    if d is None:
        d = self.__dict__["_oc"] = dict(off=None, n_obs=0, skipped=0, observe_fault=0)
    return d


def _oc_num(x):
    if x is None or isinstance(x, bool):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


class _OCBase(Dealer):
    pass


class Dealer(_OCBase):
    def oc_state(self):
        return dict(P2_STALE_SKIP_OC=bool(P2_STALE_SKIP_OC), **_oc_d(self))

    def _oc_obs(self, market, now):
        if not isinstance(market, dict) or market.get("closing"):
            return
        iv = market.get("interval_id")
        if iv is None or int(iv) < 2:
            return
        ca, sec = (
            _oc_num(market.get("closes_at")),
            _oc_num(market.get("interval_seconds")),
        )
        if ca is None or sec is None:
            return
        d = _oc_d(self)
        v = float(now) - (ca - sec)
        d["off"] = v if d["off"] is None else min(d["off"], v)
        d["n_obs"] += 1

    def on_market(self, market, portfolio, exchange=None):
        if P2_STALE_SKIP_OC:
            try:
                self._oc_obs(market, time.time())
            except Exception:
                pass
        return super().on_market(market, portfolio, exchange)

    def quote(self, orders, market, portfolio):
        if not P2_STALE_SKIP_OC:
            return super().quote(orders, market, portfolio)
        try:
            d = _oc_d(self)
            off = d["off"]
            ca = _oc_num(market.get("closes_at"))
            late = (
                off is not None
                and ca is not None
                and (not market.get("closing"))
                and (time.time() - off >= ca)
            )
        except Exception:
            late = False
        if not late:
            return super().quote(orders, market, portfolio)
        d["skipped"] += 1
        try:
            if self.ready:
                self._observe(market, boundary=False)
        except Exception:
            d["observe_fault"] += 1
        return {}


FX_LAG_SEEN = True
FX_OPEN_CD = True


class _FXBase(Dealer):
    pass


class Dealer(_FXBase):
    def _fxc(self, k, n=1):
        c = self.__dict__.get("_fxn")
        if c is None:
            c = self.__dict__["_fxn"] = {}
        c[k] = c.get(k, 0) + n

    def hedge(self, market, portfolio):
        if not FX_LAG_SEEN:
            return super().hedge(market, portfolio)
        hs0 = self.__dict__.get("hedges_seen", 0)
        out = super().hedge(market, portfolio)
        try:
            if self.__dict__.get("hedges_seen", 0) == hs0:
                self.hedges_seen = hs0 + 1
                self._fxc("lag_seen_added")
        except Exception:
            self._fxc("lag_fault")
        return out

    def _target(self, q, m, cap_l, cap_s, gcap, guard):
        if not (
            FX_OPEN_CD
            and self.__dict__.get("_p13_in_open")
            and P13_DLY
            and (not P13_OPEN_CELLS)
        ):
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        d = self.__dict__
        try:
            c = float(_FixDealer._cdelay(self))
        except Exception:
            self._fxc("cd_fault")
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        if not c > 0.0:
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        had = "_side_shift" in d
        ss0 = d.get("_side_shift")
        d["_side_shift"] = (ss0 if ss0 is not None else 0.0) + c
        self._fxc("open_cd_shift")
        try:
            return super()._target(q, m, cap_l, cap_s, gcap, guard)
        finally:
            if had:
                d["_side_shift"] = ss0
            else:
                d.pop("_side_shift", None)

    def fx_state(self):
        return dict(
            FX_LAG_SEEN=FX_LAG_SEEN,
            FX_OPEN_CD=FX_OPEN_CD,
            n=dict(self.__dict__.get("_fxn") or {}),
        )
