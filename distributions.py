"""Probability distributions and special functions, registered in engine.FUNCS under their data file's name.

A continuous distribution is given in standard form z = (x − loc)/scale, with z formed as an exact rational.
"""
import math
from fractions import Fraction
from types import SimpleNamespace

from flint import arb, arb_mat

from engine import FUNCS, Fn, Reject, frac, memo, num, tol
from incomplete import beta_i, expm1, gamma_p, gamma_q, ln_beta, log_q, rest_ball

INF = math.inf
HALF = Fraction(1, 2)


def ln_2pi():
    return (2 * arb.pi()).log()


def cont(name, shapes, scipy, logpdf=None, pdf=None, cdf=None, sf=None, lcdf=None, lsf=None, lo=None, hi=None, end=None,
         centre=None, kink=None, exact=False, real=None, start=None):
    """Register a continuous distribution from its density (log or plain) and its tails, each given directly, by its
    log, or left out as the complement of the other. lo, hi: the support's ends. end(z, *shapes): the density at an end,
    0 when left out. centre(*shapes): the point with cdf = ½ exactly. exact: the functions take z as a Fraction."""
    def run(m, x, *rest):
        *s, loc, scale = rest
        Z = (frac(x) - frac(loc)) / frac(scale)
        a, b = (e(*s) if callable(e) else e for e in (lo, hi))
        below, above = a is not None and Z <= a, b is not None and Z >= b
        z = Z if exact else num(Z)
        log = m.startswith("log")
        if m in ("pdf", "logpdf"):
            if below or above:
                v = end(Z, *s) if end and Z in (a, b) else 0.0
                if isinstance(v, float):
                    return v if not log else INF if v else -INF
                return v.log() - scale.log() if log else v / scale
            if logpdf:
                v = logpdf(z, *s) - scale.log()
                return v if log else v.exp()
            v = pdf(z, *s) / scale
            return v.log() if log else v
        want = m in ("cdf", "logcdf")
        if below or above:
            v = float(above == want)
            return v if not log else 0.0 if v else -INF

        def side(c):
            f, l, g, k = (cdf, lcdf, sf, lsf) if c else (sf, lsf, cdf, lcdf)
            if centre and Z == centre(*s):
                return num(HALF)
            return f(z, *s) if f else l(z, *s).exp() if l else -expm1(k(z, *s)) if k else 1 - g(z, *s)
        if not log:
            return side(want)
        if direct := lcdf if want else lsf:
            return direct(z, *s)
        v = side(want)
        return (-side(not want)).log1p() if v > 0.5 else v.log()

    def at_kink(x, *rest):
        Z = (frac(x) - frac(rest[-2])) / frac(rest[-1])
        if kink:
            return kink(Z, *rest[:-2])
        return Z in [e(*rest[:-2]) if callable(e) else e for e in (lo, hi)]
    inputs = ("x", *shapes, "loc", "scale")
    FUNCS[name] = Fn(name, "continuous", inputs, run, real or (lambda m: ("q", *inputs)), kink=at_kink, scipy=scipy, start=start)


def smooth(*xs):
    """The kink of a distribution that is flat at its support end: every derivative there is 0."""
    return False


def disc(name, shapes, scipy, logpmf, cdf, sf, support, real=()):
    """Register a discrete distribution; its functions take k as an integer inside the support."""
    def run(m, k, *s):
        k, (lo, hi) = math.floor(frac(k)), support(*s)
        if m in ("pmf", "logpmf"):
            if not lo <= k <= hi or lo == hi:
                v = float(lo == hi == k)
                return v if m == "pmf" else 0.0 if v else -INF
            v = logpmf(k, *s)
            return v if m == "logpmf" else v.exp()
        if k < lo or k >= hi:
            return float((k >= hi) == (m == "cdf"))
        return (cdf if m == "cdf" else sf)(k, *s)
    FUNCS[name] = Fn(name, "discrete", ("k", *shapes), run, lambda m: real, support=support, scipy=scipy)


def special(name, inputs, f, free=()):
    FUNCS[name] = Fn(name, "special", inputs, lambda m, *xs: f(*xs), lambda m: inputs, free=("x", *free))


def whole(v):
    v = frac(v)
    if v.denominator != 1:
        raise Reject("an integer input is not a whole number")
    return int(v)


def power_end(e, coef):
    """coef · z^e at z = 0."""
    return INF if e < 0 else coef() if e == 0 else 0.0


# ---------------------------------------------------------------- special functions

def pole(x):
    return x <= 0 and frac(x).denominator == 1


def log_gamma(x):
    if pole(x):
        return INF
    # log|Γ(x)| = log π − log|sin πx| − log Γ(1 − x) for x < 0 (DLMF 5.5.3)
    return 0.0 if x == 1 or x == 2 else x.lgamma() if x > 0 else arb.pi().log() - abs(x.sin_pi()).log() - (1 - x).lgamma()


def off_poles(f):
    def g(x):
        if pole(x):
            raise Reject("pole")
        return f(x)
    return g


special("log_gamma_func", ("x",), log_gamma)
special("gamma_func", ("x",), off_poles(lambda x: 1.0 if x == 1 or x == 2 else x.gamma()))
special("digamma_func", ("x",), off_poles(lambda x: x.digamma()))
special("log_beta_func", ("a", "b"), lambda a, b: 0.0 if a == 1 and b == 1 else ln_beta(a, b))
special("error_func", ("x",), lambda x: x.erf())
# erfc(x) = 2 Q(√2 x), which also holds where Arb's erfc loses its ball
special("complementary_error_func", ("x",), lambda x: 1.0 if x == 0 else 2 * log_q(x * arb(2).sqrt()).exp())
special("inverse_error_func", ("p",), lambda p: float(p) * INF if abs(p) == 1 else p.erfinv(), ("p",))
special("inverse_complementary_error_func", ("p",),
        lambda p: INF if p == 0 else -INF if p == 2 else 0.0 if p == 1 else p.erfcinv(), ("p",))

# ---------------------------------------------------------------- closed forms

cont("normal_dist", (), "norm", lambda z: -z * z / 2 - ln_2pi() / 2, lcdf=lambda z: log_q(-z), lsf=log_q, centre=lambda: 0)
cont("log_normal_dist", ("s",), "lognorm", lambda z, s: -(z.log() / s) ** 2 / 2 - s.log() - z.log() - ln_2pi() / 2,
     lcdf=lambda z, s: log_q(-z.log() / s), lsf=lambda z, s: log_q(z.log() / s), lo=0, kink=smooth)


def ig_second(z, mu):
    return (2 / mu + log_q((z / mu + 1) / z.sqrt())).exp()


cont("inverse_gaussian_dist", ("mu",), "invgauss",
     lambda z, mu: -(z - mu) ** 2 / (2 * z * mu * mu) - 3 * z.log() / 2 - ln_2pi() / 2,
     cdf=lambda z, mu: log_q(-(z / mu - 1) / z.sqrt()).exp() + ig_second(z, mu),
     sf=lambda z, mu: log_q((z / mu - 1) / z.sqrt()).exp() - ig_second(z, mu), lo=0, kink=smooth)
cont("exponential_dist", (), "expon", lambda z: -z, lsf=lambda z: -z, lo=0, end=lambda z: arb(1))


def cauchy_side(up):
    def f(z):
        t = (1 / z).atan() / arb.pi()   # sf for z > 0, −cdf for z < 0
        return (t if z > 0 else 1 + t) if up else (1 - t if z > 0 else -t)
    return f


cont("cauchy_dist", (), "cauchy", lambda z: -(arb.pi() * (1 + z * z)).log(), cdf=cauchy_side(False), sf=cauchy_side(True),
     centre=lambda: 0)
cont("gumbel_max_dist", (), "gumbel_r", lambda z: -z - (-z).exp(), lcdf=lambda z: -(-z).exp())
cont("logistic_dist", (), "logistic", lambda z: -abs(z) - 2 * (-abs(z)).exp().log1p(), lcdf=lambda z: -(-z).exp().log1p(),
     lsf=lambda z: -z.exp().log1p(), centre=lambda: 0)


def laplace_tail(z):
    """The log of the sf."""
    return -z - arb(2).log() if z > 0 else (-z.exp() / 2).log1p()


cont("laplace_dist", (), "laplace", lambda z: -abs(z) - arb(2).log(), lcdf=lambda z: laplace_tail(-z), lsf=laplace_tail,
     centre=lambda: 0, kink=lambda Z: Z == 0)
cont("weibull_dist", ("c",), "weibull_min", lambda z, c: c.log() + (c - 1) * z.log() - z**c, lsf=lambda z, c: -(z**c), lo=0,
     end=lambda Z, c: power_end(c - 1, lambda: arb(1)))
cont("pareto_dist", ("b",), "pareto", lambda z, b: b.log() - (b + 1) * z.log(), lsf=lambda z, b: -b * z.log(), lo=1,
     end=lambda Z, b: b)
cont("uniform_dist", (), "uniform", lambda z: arb(0), cdf=lambda z: num(z), sf=lambda z: num(1 - z), lo=0, hi=1,
     end=lambda Z: arb(1), exact=True)

# ---------------------------------------------------------------- incomplete gamma family

cont("gamma_dist", ("a",), "gamma", lambda z, a: (a - 1) * z.log() - z - a.lgamma(), cdf=lambda z, a: gamma_p(a, z),
     sf=lambda z, a: gamma_q(a, z), lo=0, end=lambda Z, a: power_end(a - 1, lambda: (-a.lgamma()).exp()))
cont("chi_squared_dist", ("df",), "chi2",
     lambda z, v: (v / 2 - 1) * z.log() - z / 2 - (v / 2).lgamma() - v / 2 * arb(2).log(),
     cdf=lambda z, v: gamma_p(v / 2, z / 2), sf=lambda z, v: gamma_q(v / 2, z / 2), lo=0,
     end=lambda Z, v: power_end(v / 2 - 1, lambda: num(HALF)))
cont("inverse_gamma_dist", ("a",), "invgamma", lambda z, a: -(a + 1) * z.log() - a.lgamma() - 1 / z,
     cdf=lambda z, a: gamma_q(a, 1 / z), sf=lambda z, a: gamma_p(a, 1 / z), lo=0)
disc("poisson_dist", ("mu",), "poisson", lambda k, mu: k * mu.log() - mu - arb(k + 1).lgamma(),
     lambda k, mu: gamma_q(arb(k + 1), mu), lambda k, mu: gamma_p(arb(k + 1), mu), lambda mu: (0, INF), ("mu",))

# ---------------------------------------------------------------- incomplete beta family

cont("beta_dist", ("a", "b"), "beta",
     lambda Z, a, b: (a - 1) * num(Z).log() + (b - 1) * num(1 - Z).log() - ln_beta(a, b),
     cdf=lambda Z, a, b: beta_i(num(Z), num(1 - Z), a, b), sf=lambda Z, a, b: beta_i(num(1 - Z), num(Z), b, a), lo=0, hi=1,
     end=lambda Z, a, b: power_end(b - 1, lambda: a) if Z else power_end(a - 1, lambda: b),
     centre=lambda a, b: HALF if a == b else None, exact=True)


def f_uv(z, n, m):
    """u = nz/(nz + m) and 1 − u; the cdf of F(n, m) is I_u(n/2, m/2)."""
    return n * z / (n * z + m), m / (n * z + m)


def f_logpdf(z, n, m):
    u, uc = f_uv(z, n, m)
    return n / 2 * u.log() + m / 2 * uc.log() - z.log() - ln_beta(n / 2, m / 2)


cont("f_dist", ("dfn", "dfd"), "f", f_logpdf, cdf=lambda z, n, m: beta_i(*f_uv(z, n, m), n / 2, m / 2),
     sf=lambda z, n, m: beta_i(*f_uv(z, n, m)[::-1], m / 2, n / 2), lo=0,
     end=lambda Z, n, m: power_end(n / 2 - 1, lambda: arb(1)))


def t_logpdf(z, v):
    return (v + 1) / 2 * (v / (v + z * z)).log() - v.log() / 2 - ln_beta(v / 2, num(HALF))


def t_tail(z, v):
    """The sf: I_u(v/2, ½)/2 for z > 0, u = v/(v + z²), and (1 + I_{1−u}(½, v/2))/2 for z < 0."""
    u, uc, half = v / (v + z * z), z * z / (v + z * z), num(HALF)
    return beta_i(u, uc, v / 2, half) / 2 if z > 0 else (1 + beta_i(uc, u, half, v / 2)) / 2


cont("student_t_dist", ("df",), "t", t_logpdf, cdf=lambda z, v: t_tail(-z, v), sf=t_tail, centre=lambda v: 0)


def bern_q(p):
    return num(1 - frac(p))


disc("bernoulli_dist", ("p",), "bernoulli", lambda k, p: (p if k else bern_q(p)).log(), lambda k, p: bern_q(p),
     lambda k, p: p, lambda p: (0, 1), ("p",))
disc("geometric_dist", ("p",), "geom", lambda k, p: (k - 1) * (-p).log1p() + p.log(),
     lambda k, p: -expm1(k * (-p).log1p()), lambda k, p: (k * (-p).log1p()).exp(), lambda p: (1, INF), ("p",))


def binom_logpmf(k, n, p):
    n = whole(n)
    return ln_choose(n, k) + (k * p.log() if k else 0) + ((n - k) * bern_q(p).log() if n > k else 0)


def ln_choose(n, k):
    return num(n + 1).lgamma() - num(k + 1).lgamma() - num(n - k + 1).lgamma()


disc("binomial_dist", ("n", "p"), "binom", binom_logpmf, lambda k, n, p: beta_i(bern_q(p), p, n - k, arb(k + 1)),
     lambda k, n, p: beta_i(p, bern_q(p), arb(k + 1), n - k), lambda n, p: (0, whole(n)), ("p",))
disc("negative_binomial_dist", ("n", "p"), "nbinom",
     lambda k, n, p: (n + k).lgamma() - arb(k + 1).lgamma() - n.lgamma() + n * p.log() + (k * bern_q(p).log() if k else 0),
     lambda k, n, p: beta_i(p, bern_q(p), n, arb(k + 1)), lambda k, n, p: beta_i(bern_q(p), p, arb(k + 1), n),
     lambda n, p: (0, INF), ("n", "p"))

# ---------------------------------------------------------------- finite sums


def tail_sum(first, ratio, n):
    """first · (1 + r_0 + r_0 r_1 + ...), n terms, ratio(i) = r_i falling in i, with a geometric bound on the rest."""
    s = t = first
    for i in range(n - 1):
        if i >= 2_000_000:
            raise Reject("the sum is too long")
        r = ratio(i)
        if i % 16 == 0 and (rest := rest_ball(t, r)) is not None and rest.upper() < tol() * s.lower():
            return s + rest
        t = t * r
        s += t
    return s


def hyper_support(M, n, N):
    M, n, N = whole(M), whole(n), whole(N)
    return max(0, N - (M - n)), min(n, N)


def hyper_logpmf(k, M, n, N):
    M, n, N = whole(M), whole(n), whole(N)
    return ln_choose(n, k) + ln_choose(M - n, N - k) - ln_choose(M, N)


@memo
def hyper_cdf_sf(k, M, n, N):
    """(cdf, sf): the side away from the mode is summed, away from it, and the other is 1 minus it."""
    (lo, hi), (M, n, N) = hyper_support(M, n, N), (whole(M), whole(n), whole(N))
    L = M - n - N
    if k < (N + 1) * (n + 1) // (M + 2):
        v = tail_sum(hyper_logpmf(k, M, n, N).exp(),
                     lambda i: arb((k - i) * (L + k - i)) / ((n - k + i + 1) * (N - k + i + 1)), k - lo + 1)
        return v, 1 - v
    v = tail_sum(hyper_logpmf(k + 1, M, n, N).exp(),
                 lambda i: arb((n - k - 1 - i) * (N - k - 1 - i)) / ((k + 2 + i) * (L + k + 2 + i)), hi - k)
    return 1 - v, v


disc("hypergeometric_dist", ("M", "n", "N"), "hypergeom", hyper_logpmf, lambda k, *s: hyper_cdf_sf(k, *s)[0],
     lambda k, *s: hyper_cdf_sf(k, *s)[1], hyper_support)


def bb_logpmf(k, n, a, b):
    return ln_choose(whole(n), k) + ln_beta(k + a, n - k + b) - ln_beta(a, b)


@memo
def bb_cdf_sf(k, n, a, b):
    """(cdf, sf) of the beta-binomial: every term of the side with less mass, the other as 1 minus it."""
    N = whole(n)

    def total(i, j):
        t = s = bb_logpmf(i, n, a, b).exp()
        for m in range(i, j):
            t = t * (N - m) * (a + m) / ((m + 1) * (b + N - m - 1))
            s += t
        return s
    if k + 0.5 < N * float(a) / (float(a) + float(b)):
        v = total(0, k)
        return v, 1 - v
    v = total(k + 1, N)
    return 1 - v, v


disc("beta_binomial_dist", ("n", "a", "b"), "betabinom", bb_logpmf, lambda k, *s: bb_cdf_sf(k, *s)[0],
     lambda k, *s: bb_cdf_sf(k, *s)[1], lambda n, a, b: (0, whole(n)), ("a", "b"))

# ---------------------------------------------------------------- noncentral families: Poisson mixtures

MIX_TERMS = 10_000_000


def least(x, y):
    return arb(x).min(y)


def kernel(kind, y, yc=None, b=None, a0=None):
    """G(a) along a = a0 + j for mix(). Gamma (yc is None): P(a, y), Q(a, y) or half the gamma(a) density at y. Beta:
    I_y(a, b), its complement, or the beta(a, b) density at y, yc = 1 − y.
    start(a): the state at a. step(state, a, d): the state at a + d. rho(a, d): a bound on G(a+d)/G(a) that holds for
    every later step in direction d, or None. est(a): about G(a+1)/G(a). sigma: the direction in which step only adds."""
    y_, b_ = float(y), None if b is None else float(b)
    if kind == "pdf":
        if yc is None:
            return SimpleNamespace(
                sigma=0, start=lambda a: (((a - 1) * y.log() - y - a.lgamma()).exp() / 2,), est=lambda a: y_ / a,
                step=lambda h, a, d: (h[0] * y / a if d > 0 else h[0] * (a - 1) / y,),
                rho=lambda a, d: y / a if d > 0 else (a - 1) / y)
        return SimpleNamespace(
            sigma=0, start=lambda a: (((a - 1) * y.log() + (b - 1) * yc.log() - ln_beta(a, b)).exp(),),
            est=lambda a: y_ * (a + b_) / a,
            step=lambda h, a, d: (h[0] * y * (a + b) / a if d > 0 else h[0] * (a - 1) / (y * (a + b - 1)),),
            rho=lambda a, d: y * (a + b) / a if d > 0 else (a - 1) / (y * (a + b - 1)))
    if yc is None:
        def d_at(a):   # P(a+1, y) = P(a, y) − d_a, Q(a+1, y) = Q(a, y) + d_a (DLMF 8.8.5)
            return (a * y.log() - y - (a + 1).lgamma()).exp()
        if kind == "P":   # P(a) ≥ d_a, its first term, bounds the ratio going down
            return SimpleNamespace(
                sigma=-1, start=lambda a: (gamma_p(a, y), d_at(a)), est=lambda a: min(1.0, y_ / (a + 1)),
                step=lambda st, a, d: (st[0] + st[1] * a / y, st[1] * a / y),
                rho=lambda a, d: least(1, y / (a + 1)) if d > 0 else 1 + a / y)
        return SimpleNamespace(   # Q(a) ≥ d_{a−1} bounds the ratio going up
            sigma=1, start=lambda a: (gamma_q(a, y), d_at(a)), est=lambda a: 1.0,
            step=lambda st, a, d: (st[0] + st[1], st[1] * y / (a + 1)),
            rho=lambda a, d: (1 + y / a if a > 1 else None) if d > 0 else arb(1))

    def e_at(a):   # I_y(a+1, b) = I_y(a, b) − e_a (DLMF 8.17.20)
        return (a * y.log() + b * yc.log() + (a + b).lgamma() - (a + 1).lgamma() - b.lgamma()).exp()
    if kind == "P":
        # up: the largest term ratio of DLMF 8.17.8; down: I(a) ≥ e_a, a bound that falls with a for b ≥ 1 and is
        # taken at the lowest step a0 + 1 for b < 1
        return SimpleNamespace(
            sigma=-1, start=lambda a: (beta_i(y, yc, a, b), e_at(a)),
            est=lambda a: min(1.0, max(y_, y_ * (a + b_) / (a + 1))),
            step=lambda st, a, d: (st[0] + (e := st[1] * a / (y * (a + b - 1))), e),
            rho=lambda a, d: least(1, y.max(y * (a + b) / (a + 1))) if d > 0 else
            1 + a / (y * (a + b - 1)) if b >= 1 else 1 + (a0 + 1) / (y * (a0 + b)))
    return SimpleNamespace(
        sigma=1, start=lambda a: (beta_i(yc, y, b, a), e_at(a)), est=lambda a: 1.0,
        step=lambda st, a, d: (st[0] + st[1], st[1] * y * (a + b) / (a + 1)),
        rho=lambda a, d: (1 + y * arb(1).max((a + b - 1) / a) if a > 1 else None) if d > 0 else arb(1))


def mix(K, c, lam, a0, kern):
    """Σ_{j≥0} w_j G(a0 + j), w_j = K λ^j/Γ(j + c), outward from near its largest term. A side stops once t·r/(1 − r),
    r the bound on every later term ratio, is small against the sum, and that bound goes into the ball. G is stepped
    only in kern.sigma, where the recurrence adds; the other side is entered at its far end and stepped back."""
    if lam == 0:
        return K / arb(c).gamma() * kern.start(a0)[0]
    eps, loglam, logK, lam_, a0_ = tol(), lam.log(), K.log(), float(lam), float(a0)

    def w_at(j):
        return (logK + j * loglam - arb(j + c).lgamma()).exp()

    def wr(j, d):
        return lam / (j + c) if d > 0 else (j - 1 + c) / lam

    def rest(j, d, t, s, eps=eps):
        """What to add for the terms beyond j, or None while the side goes on."""
        if d < 0 and j == 0:
            return arb(0)
        g = kern.rho(a0 + j, d)
        r = None if g is None else rest_ball(t, wr(j, d) * g)
        return r if r is not None and r.upper() < eps * s.lower() else None

    def side(j, st, w, t, s, d):
        for _ in range(MIX_TERMS):
            if (r := rest(j, d, t, s)) is not None:
                return s + r
            st, w, j = kern.step(st, a0 + j, d), w * wr(j, d), j + d
            t = w * st[0]
            s += t
        raise Reject("the mixture sum is too long")

    # start at the first j whose guessed term ratio λ/(j + c)·est is below 1
    lo, j0 = -1, 0
    while lam_ / (j0 + c) * kern.est(a0_ + j0) >= 1:
        lo, j0 = j0, 2 * j0 + 1
    while j0 - lo > 1:
        mid = (lo + j0) // 2
        lo, j0 = (mid, j0) if lam_ / (mid + c) * kern.est(a0_ + mid) >= 1 else (lo, mid)
    st, w = kern.start(a0 + j0), w_at(j0)
    if not st[0] > 0:   # too wide a ball for the stop test; a higher precision helps
        return arb("nan")
    t = w * st[0]
    if kern.sigma == 0:
        return side(j0, st, w, t, side(j0, st, w, t, t, 1), -1)
    d, s = -kern.sigma, side(j0, st, w, t, t, kern.sigma)
    edge = j0
    for _ in range(MIX_TERMS):
        if (r := rest(edge, d, t, s)) is not None:
            return s + r
        n, u = edge, t   # the far end: where the product of the ratio bounds is small enough
        for _ in range(MIX_TERMS):
            u, n = u * wr(n, d) * kern.rho(a0 + n, d), n + d
            if d < 0 and n == 0 or rest(n, d, u, s, eps / 16) is not None:
                break
        else:
            raise Reject("the mixture sum is too long")
        st, w = kern.start(a0 + n), w_at(n)
        if not st[0] > 0:
            return arb("nan")
        t = part = w * st[0]
        j = n
        while j - d != edge:
            st, w, j = kern.step(st, a0 + j, -d), w * wr(j, -d), j - d
            part += w * st[0]
        s, edge = s + part, n
    raise Reject("the mixture sum is too long")


def ncx2(kind):
    """Σ_j Pois(j; nc/2) G(df/2 + j) at z/2."""
    def f(z, df, nc):
        return mix((-nc / 2).exp(), 1, nc / 2, df / 2, kernel(kind, z / 2))
    return f


cont("noncentral_chi_squared_dist", ("df", "nc"), "ncx2", pdf=ncx2("pdf"), cdf=ncx2("P"), sf=ncx2("Q"), lo=0,
     end=lambda Z, df, nc: power_end(df / 2 - 1, lambda: (-nc / 2).exp() / 2))


def ncf(kind):
    """Σ_j Pois(j; nc/2) G(n/2 + j) at u = nz/(nz + d); for the density times du/dz = nd/(nz + d)²."""
    def f(Z, n, d, nc):
        N, D = frac(n), frac(d)
        S = N * Z + D
        v = mix((-nc / 2).exp(), 1, nc / 2, n / 2, kernel(kind, num(N * Z / S), num(D / S), d / 2, n / 2))
        return v * num(N * D / S**2) if kind == "pdf" else v
    return f


cont("noncentral_f_dist", ("dfn", "dfd", "nc"), "ncf", pdf=ncf("pdf"), cdf=ncf("P"), sf=ncf("Q"), lo=0, exact=True,
     end=lambda Z, n, d, nc: power_end(n / 2 - 1, lambda: (-nc / 2).exp()))


@memo
def nct_sum(kind, odd, Z2, v, d):
    """Lenth's sums (AS 243) at x = z²/(z² + v), λ = d²/2: Σ_j e^-λ λ^j/j! · I_x(j + ½, v/2), or for `odd`
    Σ_j d e^-λ λ^j/(√2 Γ(j + 3/2)) · I_x(j + 1, v/2); with the complements, or the beta densities, for the other kinds."""
    if odd and d == 0:
        return arb(0)
    lam, V = d * d / 2, frac(v)
    a0 = arb(1) if odd else num(HALF)
    K = (-lam).exp() * (d / arb(2).sqrt() if odd else 1)
    return mix(K, 1.5 if odd else 1, lam, a0, kernel(kind, num(Z2 / (Z2 + V)), num(V / (Z2 + V)), v / 2, a0))


def nct_tail(Z, v, d, upper):
    """The cdf or sf of the noncentral t. With E, O the even and odd sums and E_c, O_c those of the complements, for
    d ≥ 0 and z > 0: cdf = Φ(−d) + (E + O)/2, sf = (E_c + O_c)/2; for z < 0: sf = Φ(d) + (E − O)/2 and
    cdf = Φ(−d) − (E − O)/2 = (E_c − O_c)/2."""
    if d < 0:
        Z, d, upper = -Z, -d, not upper
    phi = log_q(-d if upper else d).exp()
    if Z == 0:
        return phi
    if Z > 0:
        return (nct_sum("Q", 0, Z * Z, v, d) + nct_sum("Q", 1, Z * Z, v, d)) / 2 if upper else \
            phi + (nct_sum("P", 0, Z * Z, v, d) + nct_sum("P", 1, Z * Z, v, d)) / 2
    E = nct_sum("P", 0, Z * Z, v, d)
    if upper or E <= 0.5:
        return phi + (E - nct_sum("P", 1, Z * Z, v, d)) / 2 * (1 if upper else -1)
    return (nct_sum("Q", 0, Z * Z, v, d) - nct_sum("Q", 1, Z * Z, v, d)) / 2


def nct_pdf(Z, v, d):
    if d < 0:
        Z, d = -Z, -d
    if Z == 0:   # e^-λ/(√v B(½, v/2))
        return (-d * d / 2 - v.log() / 2 - ln_beta(num(HALF), v / 2)).exp()
    V, S = frac(v), Z * Z + frac(v)
    E, O = nct_sum("pdf", 0, Z * Z, v, d), nct_sum("pdf", 1, Z * Z, v, d)
    return num(abs(Z) * V / S**2) * (E + O if Z > 0 else E - O)


def nct_start(m, p, rest, x0):
    """SciPy's quantile where its own cdf there is within a factor e of p, else that of T + nc, T Student t."""
    import scipy.stats as st
    df, nc, loc, scale = rest
    F = (st.nct.sf if m == "sf" else st.nct.cdf)(x0, df, nc, loc, scale) if math.isfinite(x0) else math.nan
    if F > 0 and abs(math.log(F / p)) < 1:
        return x0
    return loc + scale * (float((st.t.isf if m == "sf" else st.t.ppf)(p, df)) + nc)


cont("noncentral_t_dist", ("df", "nc"), "nct", pdf=nct_pdf, cdf=lambda Z, v, d: nct_tail(Z, v, d, False),
     sf=lambda Z, v, d: nct_tail(Z, v, d, True), exact=True, start=nct_start)

# ---------------------------------------------------------------- multivariate, inputs flattened in row order


def quad_form(S, v):
    """(log det S, v' S⁻¹ v)."""
    y = arb_mat(S).solve(arb_mat([[x] for x in v]))
    return arb_mat(S).det().log(), sum((x * y[i, 0] for i, x in enumerate(v)), arb(0))


def split(xs, d):
    """The point minus the location, and the d × d matrix that follows."""
    return [x - m for x, m in zip(xs[:d], xs[d:2 * d])], [list(xs[2 * d + i * d:3 * d + i * d]) for i in range(d)]


def mvn_logpdf(*xs):
    d = math.isqrt(len(xs) + 1) - 1
    v, S = split(xs, d)
    return -(d * ln_2pi() + sum(quad_form(S, v))) / 2


def mvt_logpdf(*xs):
    d, df = math.isqrt(len(xs)) - 1, xs[-1]
    v, S = split(xs, d)
    det, q = quad_form(S, v)
    return ((df + d) / 2).lgamma() - (df / 2).lgamma() - arb(d) / 2 * (df * arb.pi()).log() - det / 2 \
        - (df + d) / 2 * (q / df).log1p()


def dirichlet_logpdf(*xs):
    x, a = xs[:len(xs) // 2], xs[len(xs) // 2:]
    return sum(a, arb(0)).lgamma() + sum(((c - 1) * y.log() if c != 1 else 0) - c.lgamma() for y, c in zip(x, a))


def multinomial_logpmf(*xs):
    x, p = xs[:len(xs) // 2], xs[len(xs) // 2:]
    if any(k != 0 and q == 0 for k, q in zip(x, p)):
        return -INF
    return (sum(x, arb(0)) + 1).lgamma() + sum((k * q.log() if k != 0 else 0) - (k + 1).lgamma() for k, q in zip(x, p))


def mirror(xs, i):
    """The index of the symmetric matrix entry (c, r) for the entry (r, c) at index i, else None."""
    d = math.isqrt(len(xs) + 1) - 1
    r, c = divmod(i - 2 * d, d)
    return 2 * d + c * d + r if 0 <= r < d else None


def multi(name, logpdf, real=lambda m: None, free=(), twin=lambda xs, i: None):
    def run(m, *xs):
        v = logpdf(*xs)
        return v if m.startswith("log") else 0.0 if isinstance(v, float) else v.exp()
    FUNCS[name] = Fn(name, "multivariate", None, run, real, free, twin=twin)


class Prefixes(tuple):
    """Input names by prefix: 'x_3' in Prefixes(('x_',))."""
    def __contains__(self, name):
        return name.startswith(tuple(self))


multi("multivariate_normal_dist", mvn_logpdf, lambda m: Prefixes(("",)), Prefixes(("",)), mirror)
multi("multivariate_t_dist", mvt_logpdf, lambda m: Prefixes(("",)), Prefixes(("x_", "loc_", "shape_")), mirror)
# one entry of a point on the simplex cannot move alone, so these two have no condition number
multi("dirichlet_dist", dirichlet_logpdf)
multi("multinomial_dist", multinomial_logpmf)
