"""Certified values in ball arithmetic (Arb, through python-flint).

Every value is computed as a ball, a midpoint with a proven radius, at doubling precision until the radius is at most
5e-18 of the value. An inverse is certified by its forward function lying strictly on both sides of the target at
x(1 ± 5e-18). With each value goes its condition number s = Σ |x_i · ∂f/∂x_i / f|.

Registering a function (Fn) needs `run(method, *inputs)`, which returns a ball at the current precision, or a float for
an exact 0, 1 or ±inf.
"""
import functools
import math
import sys
import warnings
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Callable

from flint import arb, ctx, fmpq

RAD = 5e-18
PREC, PREC_MAX = 128, 8192
# exp(-X) with X near 2^b needs more than b bits before its ball closes, so such values double on up to here
EXP_PREC_MAX = 2**17
F64_MAX, F64_TINY = sys.float_info.max, 2.0**-1074
UNDERFLOW = arb(2) ** -1075
# a root outside the binary128 range is given as 0 or ±inf
F128 = arb(2) ** -16495, arb(2) ** 16384
CONT = ("pdf", "logpdf", "cdf", "sf", "logcdf", "logsf")
FUNCS = {}


class Reject(Exception):
    """No certified value for these inputs."""


@dataclass(frozen=True)
class Fn:
    name: str
    kind: str                       # continuous (inputs x, shapes, loc, scale), discrete (k, shapes) or special
    inputs: tuple | None            # None where the number of inputs depends on the dimension
    run: Callable
    real: Callable                  # method -> the inputs that have a condition number
    free: tuple = ("x", "q", "loc", "scale")  # inputs that count in s even at whole numbers; a shape does not
    kink: Callable = lambda *xs: False        # True where the function has no derivative
    support: Callable | None = None           # discrete: parameters -> (lowest, highest) atom
    scipy: str | None = None                  # name in scipy.stats, for the float start of a root search
    start: Callable | None = None             # a better start: (method, q, rest, scipy's start) -> x
    twin: Callable = lambda xs, i: None       # the index of the input that moves with input i (symmetric matrices)


def digits(s):
    """A decimal string at 20 significant digits, as '9.9900000000000000000e-1'; '0.0' for zero."""
    m, _, e = s.lower().partition("e")
    if Decimal(m) == 0:
        return "0.0"
    m, x = f"{Decimal(m):.19e}".split("e")
    return f"{m}e{int(x) + int(e or 0):+d}"


def num(v):
    """A ball of v at the current precision; exact for a float, an integer or an exact ball."""
    return arb(fmpq(v.numerator, v.denominator)) if isinstance(v, Fraction) else v if isinstance(v, arb) else arb(v)


def frac(v):
    """The exact rational value of an input."""
    if not isinstance(v, arb):
        return Fraction(v)
    if v.rad() != 0 or not v.is_finite():
        raise Reject("an input is not an exact value")
    m, e = (int(t) for t in v.mid().man_exp())
    return Fraction(m << e) if e >= 0 else Fraction(m, 1 << -e)


def tol():
    """Where a series or an integral stops, relative to its result. It follows the working precision, since root
    searches on a flat cdf and difference quotients need more digits than the value itself."""
    return arb(2) ** -(ctx.prec - 28)


def precisions(start, stop=PREC_MAX):
    while start <= stop:
        yield start
        start *= 2


_memo = {}


def memo(fn):
    """Share fn's results within one row: the cdf, the sf and their logs come from one evaluation."""
    @functools.wraps(fn)
    def g(*args):
        try:
            key = (fn, ctx.prec, *((a.mid(), a.rad()) if isinstance(a, arb) else a for a in args))
            hash(key)
        except (TypeError, ValueError):   # a NaN or infinite ball has no exact key
            return fn(*args)
        if key not in _memo:
            _memo[key] = fn(*args)
        return _memo[key]
    return g


@memo
def call(name, m, *xs):
    """The function at the current precision, as a ball."""
    return num(FUNCS[name].run(m, *map(num, xs)))


def tight(v, rad=RAD):
    return v.is_finite() and v.rad() <= abs(v.mid()) * rad


def certified(name, m, xs, prec=PREC):
    """(ball, the precision it closed at)."""
    stop = PREC_MAX
    while prec <= stop:
        with ctx.workprec(prec):
            v = call(name, m, *xs)
        if tight(v) or v.rad() == 0 and not v.is_nan():
            return v, prec
        if v.is_finite() and max(abs(e.man_exp()[1]).bit_length() for e in (v.mid(), v.rad()) if e != 0) > prec:
            stop = EXP_PREC_MAX
        prec *= 2
    raise Reject("no tight ball")


# ---------------------------------------------------------------- continuous inverses

def _ball(name, m, xs):
    """The function during a root search: a ball good to 2^-40, or None where it cannot be evaluated."""
    try:
        v = call(name, m, *xs)
        return v if tight(v, 2.0**-40) else certified(name, m, xs, 2 * ctx.prec)[0] if not v.rad() == 0 else None
    except Reject:
        return None


def _root_sign(F, p, inc):
    """The sign of the root from F(0) against p; 0 for a root at 0, None when only F(∓2^-1075) brackets p."""
    for prec in precisions(PREC):
        with ctx.workprec(prec):
            v = F(arb(0))
            if v.rad() == 0 and v == p:
                return 0
            if v < p or v > p:
                return 1 if (v < p) == inc else -1
    for prec in precisions(PREC):
        with ctx.workprec(prec):
            lo, hi = F(-UNDERFLOW), F(UNDERFLOW)
            if (lo < p < hi) if inc else (lo > p > hi):
                return None
    raise Reject("the sign of the root is not decided")


def _start(fn, m, p, rest):
    import scipy.stats as st
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = getattr(st, fn.scipy)
            x = float((d.ppf if m == "cdf" else d.isf)(p, *rest))
            return fn.start(m, p, rest, x) if fn.start else x
    except Exception:   # any failure of the float library only costs the search its start
        return math.nan


def _search(fn, m, p, rest, s, start=None):
    """The root of F = p on the side of sign s: safeguarded Newton (NR §9.4, rtsafe) in t = log|x| on log F, on
    midpoints at the current precision. (s, above) for a root outside the binary128 range. With `start`, a root found
    at a lower precision, a small step alone does not stop the search: next to a support end it can leave F far off."""
    inc, logp = m == "cdf", num(p).log()
    t_low, t_high = F128[0].log(), F128[1].log()
    up = inc == (s > 0)

    def H(t, need_d=True):
        """±(log F − log p) with the sign that makes it increase in t, and its derivative."""
        x = (s * t.exp()).mid()
        F = _ball(fn.name, m, (x, *rest))
        if F is None:
            return None, None
        if F.mid() <= 0:
            return (-math.inf if up else math.inf), None
        h = (F.mid().log() - logp).mid() * (1 if up else -1)
        d = _ball(fn.name, "pdf", (x, *rest)) if need_d else None
        d = None if d is None else abs((x * d.mid() / F.mid()).mid())
        return h, d if d is not None and d > 0 and d.is_finite() else None

    lo = hi = good = older = last = None   # h(lo) < 0 < h(hi); the last point that worked; the last two steps
    if start is not None:
        t = abs(start).log().mid()
    else:
        x0, t = _start(fn, m, p, rest), arb(0)
        if math.isfinite(x0) and x0 * s > 0:
            t = arb(abs(x0)).log().mid()
        elif x0 == 0 and (h := H(e := arb(F64_TINY).log().mid(), False)[0]) is not None and h > 0:
            hi = t = e
        elif math.isinf(x0) and x0 * s > 0 and (h := H(e := arb(F64_MAX).log().mid(), False)[0]) is not None and h < 0:
            lo = t = e
    retry = [arb(0), (abs(num(rest[-2])) + num(rest[-1])).log().mid()]   # other starts: 1 and |loc| + scale
    for _ in range(300):
        h, d = H(t)
        if h is None:
            if good is None and retry:
                t = retry.pop(0)
                continue
            if good is None or abs(t - good) < 2.0**-70:
                raise Reject("the forward function fails during the root search")
            t = ((t + good) / 2).mid()
            continue
        good = t
        if h == 0:
            return (s * t.exp()).mid()
        lo, hi = (lo, t) if h > 0 else (t, hi)
        if hi is not None and hi < t_low or lo is not None and lo > t_high:
            return s, hi is None or not hi < t_low
        new = None
        if d is not None and isinstance(h, arb):
            new = (t - h / d).mid()
            # into an open side a step of at most max(2, |t|): a full step into an exponential tail lands where the
            # forward function can take minutes
            lim = max(arb(2), abs(t))
            if new > t + lim and hi is None or new < t - lim and lo is None:
                new = (t + lim if new > t else t - lim).mid()
            if lo is not None and new <= lo or hi is not None and new >= hi or older is not None and abs(new - t) > older / 2:
                new = None
        if new is None:
            span = max(arb(1), abs(t))
            new = ((lo + hi) / 2 if lo is not None and hi is not None else t - span if h > 0 else t + span).mid()
        done = abs(new - t) < 2.0**-70 and (start is None or abs(h) < 1 or (s * new.exp()).mid() == (s * t.exp()).mid())
        older, last, t = last, abs(new - t), new
        if done:
            return (s * t.exp()).mid()
    raise Reject("the root search does not converge")


def solve(fn, method, q, rest):
    """The certified quantile or isf at q. Above ½ the root comes from the other side at the exact 1 − q, since a
    function near 1 does not resolve it."""
    m = "cdf" if method == "quantile" else "sf"
    if q > 0.5:
        q, m = 1 - q, "sf" if m == "cdf" else "cdf"
    inc, p = m == "cdf", num(q)

    def F(x):
        return call(fn.name, m, x, *rest)
    if rest[-2] != 0 and (v := F(rest[-2])).rad() == 0 and v == p:
        return num(rest[-2])
    s = _root_sign(F, p, inc)
    if not s:
        return arb(0)
    x = None
    for prec in precisions(PREC):
        with ctx.workprec(prec):
            if x is None:
                x = _search(fn, m, q, rest, s, prev if prec > PREC else None)
            if isinstance(x, tuple):
                break
            with ctx.workprec(prec + 128):
                a, b = sorted((x * (1 - arb(RAD)), x * (1 + arb(RAD))), key=lambda e: float(e > x))
            Fa, Fb = (F(a), F(b)) if inc else (-F(a), -F(b))
            pp = p if inc else -p
            if Fa < pp < Fb:
                break
            prev = x
            if Fa > pp or Fb < pp:   # certainly outside: search again at the next precision
                x = None
    else:
        raise Reject("no bracket of the root")
    if not isinstance(x, tuple) and F128[0] <= abs(x) <= F128[1]:
        return x
    above = x[1] if isinstance(x, tuple) else abs(x) > 1
    for prec in precisions(PREC):   # the range end must lie strictly on the near side of the root
        with ctx.workprec(prec):
            h = (F(s * F128[above]) - p) * (1 if inc == (s > 0) else -1)
            if (h < 0) if above else (h > 0):
                return s * arb("inf") if above else arb(0)
    raise Reject("the root beyond binary128 is not certified")


# ---------------------------------------------------------------- discrete inverses

def solve_discrete(fn, q, params):
    """The smallest k with cdf(k) ≥ q, or inf above the f64 range; above q = ½ from sf(k) ≤ 1 − q."""
    import scipy.stats as st
    lo, hi = fn.support(*params)
    upper = q > 0.5

    def ok(k):
        if k < lo or k >= hi:
            return k >= hi
        for prec in precisions(PREC):
            with ctx.workprec(prec):
                d = (1 - q) - call(fn.name, "sf", k, *params) if upper else call(fn.name, "cdf", k, *params) - q
            if d >= 0 or d < 0:
                return bool(d >= 0)
        return True   # equal to 8,192 bits: both are rationals, and this is a tie, where cdf(k) = q
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean, var, skew = (float(v) for v in getattr(st, fn.scipy).stats(*params, moments="mvs"))
        z = float(st.norm.ppf(q))
    k = mean + math.sqrt(var) * (z + skew * (z * z - 1) / 6)   # Cornish–Fisher
    k = int(min(max(round(k) if math.isfinite(k) else lo, lo), hi, F64_MAX))
    step = 1
    if ok(k):
        while ok(k - step):
            k, step = k - step, 2 * step
        a, b = k - step, k
    else:
        while not ok(k + step):
            k, step = k + step, 2 * step
            if k > F64_MAX:
                return math.inf
        a, b = k, k + step
    while b - a > 1:
        c = (a + b) // 2
        a, b = (a, c) if ok(c) else (c, b)
    return b if b <= F64_MAX else math.inf


# ---------------------------------------------------------------- condition numbers

def _diff(fn, m, xs, i, h):
    """x_i · ∂f/∂x_i as the central difference (f(x_i(1 + h)) − f(x_i(1 − h)))/(2h)."""
    if xs[i] == 0:
        return arb(0)
    with ctx.workprec(max(ctx.prec, 512, 64 - int(h.mid().man_exp()[1]))):   # exact perturbed inputs
        ends = [num(xs[i]) * (1 + h), num(xs[i]) * (1 - h)]
    both = {i, fn.twin(xs, i)}
    up, dn = (call(fn.name, m, *(e if j in both else x for j, x in enumerate(xs))) for e in ends)
    return (up - dn) / (2 * h)


def _term(fn, m, xs, i, v, h):
    """(x_i · ∂f/∂x_i / f, the relative slope of the function that was differenced, or None)."""
    if m in ("quantile", "isf"):   # G(Q) = q: s_q = q/(Q G'), s_θ = −θ ∂G/∂θ/(Q G'), and Q = loc + scale·Q_0
        g, at = "cdf" if m == "quantile" else "sf", (v, *xs[1:])
        if i >= len(xs) - 2:
            return (num(xs[i]) / v if i == len(xs) - 2 else (v - xs[-2]) / v), None
        den = v * call(fn.name, "pdf", *at) * (1 if g == "cdf" else -1)
        if i == 0:
            return num(xs[0]) / den, None
        d = _diff(fn, g, at, i, h)
        return -d / den, d / xs[0]
    if fn.kind == "continuous" and i in (0, len(xs) - 2, len(xs) - 1):
        # f depends on (x − loc)/scale: with D = f'/f, s_x = xD, s_loc = −loc·D, s_scale = −(x − loc)D and the 1/scale
        x, loc, own, extra = num(xs[0]), num(xs[-2]), None, 0
        if m in ("pdf", "logpdf"):
            j = 0 if xs[0] != 0 else len(xs) - 2
            own = _diff(fn, m, xs, j, h) / v
            D = arb(0) if xs[j] == 0 else own / xs[j] * (1 if j == 0 else -1)
            extra = -1 if m == "pdf" else -1 / v
        else:
            # for a log, pdf/e^f from logs: both can be far outside the exponent range
            log = m.startswith("log")
            D = (call(fn.name, "logpdf", *xs) - call(fn.name, m, *xs)).exp() if log else call(fn.name, "pdf", *xs) / v
            D = (D if m in ("cdf", "logcdf") else -D) / (v if m.startswith("log") else 1)
        return (x * D if i == 0 else -loc * D if i == len(xs) - 2 else -(x - loc) * D + extra), own
    s = _diff(fn, m, xs, i, h) / v
    return s, s


def condition(fn, m, xs, names, v, prec):
    """Σ |x_i · ∂f/∂x_i / f| over the real inputs, each to 1e-6; whole-number shapes count as exact inputs. None where
    it is not defined (a zero of f, a kink) or not certified. An infinite term is left out."""
    real = fn.real(m)
    if real is None:
        return None
    ids = [i for i, n in enumerate(names) if n in real and (n in fn.free or not float(xs[i]).is_integer())]
    if not ids:
        return 0.0
    if v == 0 or m not in ("quantile", "isf") and fn.kink(*xs):
        return None
    if not v.is_finite():
        return 0.0
    if m.startswith("log") and abs(v) > 1:   # a difference of such logs needs the bits of v's integer part on top
        bits = float(abs(v.mid()).log()) / math.log(2)
        if bits > EXP_PREC_MAX:
            return None
        prec += math.ceil(bits)
    total = 0.0
    for i in ids:
        for step in range(3):
            with ctx.workprec(prec << step):
                h = arb(1e-20)
                try:
                    s, own = _term(fn, m, xs, i, v, h)
                    if own is not None and abs(own) * h > 1e-6:
                        # a steep function, as next to a support end: a step that scales with the distance to it
                        lg = float(abs(own.mid()).log() / math.log(2))
                        if lg > PREC_MAX:
                            return None
                        h = arb(2) ** -(67 + math.ceil(lg))
                        s, own = _term(fn, m, xs, i, v, h)
                        if abs(own) * h > 1e-6:
                            return None
                except (Reject, ValueError, ZeroDivisionError):
                    return None
            if s.is_finite() and s.rad() <= 1e-6 * max(abs(float(s.mid())), 1.0):
                break
        else:
            return None
        s = abs(float(s.mid()))
        total += s if math.isfinite(s) else 0.0
    return total


# ---------------------------------------------------------------- one row

# the incomplete gamma and beta functions are the cdf and sf of the gamma and beta distributions
ALIAS = {"lower_incomplete_gamma_func": ("gamma_dist", {"value": "cdf", "log": "logcdf", "inv": "quantile"}),
         "upper_incomplete_gamma_func": ("gamma_dist", {"value": "sf", "log": "logsf", "inv": "isf"}),
         "incomplete_beta_func": ("beta_dist", {"value": "cdf", "log": "logcdf", "inv": "quantile"}),
         "complementary_incomplete_beta_func": ("beta_dist", {"value": "sf", "log": "logsf", "inv": "isf"})}


def text(v):
    v = v if isinstance(v, arb) else arb(v)
    return digits(v.mid().str(25, radius=False)) if v.is_finite() else "inf" if v > 0 else "-inf"


def compute(name, methods, names, xs):
    """{method: (value at 20 digits, condition number)} at the inputs xs, called `names`; (None, None) where no value is
    certified. A discrete quantile also gives quantile_below = cdf(k − 1), which shows how near q is to a step."""
    _memo.clear()
    base, alias = ALIAS.get(name, (name, {}))
    if alias:
        xs = (*xs, 0.0, 1.0)
    fn, out = FUNCS[base], {}
    for method in methods:
        m = alias.get(method, method)
        try:
            if m in ("quantile", "isf") and fn.kind == "discrete":
                k = solve_discrete(fn, xs[0], xs[1:])
                out[method] = (str(k) if k < 2**63 else text(k)), 0.0
                below = arb(0) if k <= fn.support(*xs[1:])[0] else certified(base, "cdf", (k - 1, *xs[1:]))[0]
                out["quantile_below"] = text(below), None
                continue
            v, prec = (solve(fn, m, xs[0], xs[1:]), PREC) if m in ("quantile", "isf") else certified(base, m, xs)
            out[method] = text(v), condition(fn, m, xs, names, v, prec)
        except Reject:
            out[method] = None, None
    return out
