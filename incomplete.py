"""The normal tail and the regularized incomplete gamma and beta functions, as Arb balls."""
import math

from flint import acb, arb, ctx

from engine import PREC_MAX, Reject, memo, tight, tol

TERMS = 2_000_000       # terms per incomplete beta series before the side is given up
DIRECT = 1e5            # terms above which the cheaper side gets more precision instead of trying the other
QUAD_SHAPE = 1e6        # above this shape the density is integrated; the series grow like the square root of the shape


def log_q(x):
    """The log of the upper normal tail Q(x)."""
    if x >= 30:
        # Q(x) = exp(-x²/2)/(x √(2π)) Σ_k (-1)^k (2k-1)!!/x^(2k), asymptotic: it stops at the precision or at its
        # smallest term, and the remainder has the sign of, and is below, the first omitted term (DLMF 7.12(i))
        x2, s, t, k = x * x, arb(1), arb(1), 0
        while (new := t * (2 * k + 1) / x2) < t and not new <= arb(2) ** -(ctx.prec + 10):
            k, t = k + 1, new
            s += -t if k % 2 else t
        rest = new * arb(0.5, 0.5)
        return -x2 / 2 - x.log() - (2 * arb.pi()).log() / 2 + (s - rest if k % 2 == 0 else s + rest).log()
    if x <= -30:
        return (-log_q(-x).exp()).log1p()
    r = arb(2).sqrt()
    return (-(-x / r).erfc() / 2).log1p() if x < 0 else ((x / r).erfc() / 2).log()


def expm1(x):
    # Arb bounds expm1 of an input below about 2^-(2^62) only to 2^-29 relative; there expm1(x) = x + [±x²]
    return x + arb(0, (x * x).upper()) if abs(x) < arb(2) ** -ctx.prec else x.expm1()


def rest_ball(t, r):
    """The ball [0, t·r/(1 − r)], which holds t_{j+1} + t_{j+2} + ... when every later ratio is at most r < 1."""
    return arb(0).union((t * r / (1 - r)).upper()) if r < 1 else None


# ---------------------------------------------------------------- quadrature at large shapes

def _log1p_minus(y, an=False):
    """log(1 + y) − y as −y² Σ_{n<N} (−y)^n/(n+2) with the remainder bound |y|^(N+2)/((N+2)(1 − |y|)) for |y| < ½:
    the direct difference adds two ball widths that do not cancel."""
    cx, r = isinstance(y, acb), abs(y).upper()
    if not r < 0.5:
        return (1 + y).log(analytic=an) - y if cx else (1 + y).log() - y
    N = int((ctx.prec + 10) / float(-r.log() / arb(2).log())) + 1 if r > 0 else 1
    t, acc = y**0, 0 * y
    for n in range(N):
        acc += t / (n + 2)
        t *= -y
    e = (r ** (N + 2) / ((N + 2) * (1 - r))).upper()
    return -y * y * acc + (acb(arb(0, e), arb(0, e)) if cx else arb(0, e))


def _concave_integral(phi, dphi, wmax):
    """∫_0^∞ e^{φ(w)} dw for concave φ, φ(0) = 0, φ' < 0: acb.integral on [0, W] plus [0, e^{φ(W)}/|φ'(W)|] for the
    rest (φ lies below its tangent). None when W reaches the support end wmax, a branch point of φ, first."""
    W = arb(1)
    while True:
        if W >= wmax:
            return None
        end = phi(acb(W)).real
        if end < -(ctx.prec + 20) * arb(2).log():
            break
        W *= 2
    body = acb.integral(lambda w, an: phi(w, an).exp(), 0, W, rel_tol=tol(), eval_limit=10**6).real
    return body + arb(0).union((end.exp() / abs(dphi(W))).upper())


def gamma_quad(a, x):
    """(v, upper): v = Q(a, x) for x ≥ a, else P(a, x), by integrating the gamma density from x outward. With
    t = x ± wσ, log f(t) − log f(x) = (a − 1)(log(1 ± wk) ∓ wk) ± wk(a − 1 − x), k = σ/x, σ the decay length at x."""
    upper, am1 = x >= a, a - 1
    s, r = 1 if upper else -1, abs(1 - am1 / x)
    sig = arb((min(1 / r, x / am1.sqrt()) if r > 0 else x / am1.sqrt()).mid())
    k = sig / x
    lin = s * k * (am1 - x)
    v = _concave_integral(lambda w, an=False: am1 * _log1p_minus(s * w * k, an) + w * lin,
                          lambda w: am1 * s * k / (1 + s * w * k) - s * sig, arb("inf") if upper else x / sig)
    return None if v is None else ((am1 * x.log() - x - a.lgamma()).exp() * sig * v, upper)


def beta_quad(x, xc, a, b):
    """(v, upper): v = I_xc(b, a) for x at or above the mode, else I_x(a, b), for a, b ≥ 1 and xc = 1 − x, by
    integrating the beta density from x outward like gamma_quad."""
    am1, bm1 = a - 1, b - 1
    upper = x * (am1 + bm1) >= am1
    s = 1 if upper else -1
    slope, curv = abs(am1 / x - bm1 / xc), (am1 / x**2 + bm1 / xc**2).sqrt()
    sig = arb((1 / slope if slope > curv else 1 / curv).mid())
    k1, k2 = sig / x, sig / xc
    lin = s * (am1 * k1 - bm1 * k2)
    v = _concave_integral(
        lambda w, an=False: am1 * _log1p_minus(s * w * k1, an) + bm1 * _log1p_minus(-s * w * k2, an) + w * lin,
        lambda w: s * (am1 * k1 / (1 + s * w * k1) - bm1 * k2 / (1 - s * w * k2)), (xc if upper else x) / sig)
    return None if v is None else ((am1 * x.log() + bm1 * xc.log() - ln_beta(a, b)).exp() * sig * v, upper)


def ln_beta(a, b):
    return a.lgamma() + b.lgamma() - (a + b).lgamma()


# ---------------------------------------------------------------- incomplete gamma

@memo
def _gamma_series(a, x):
    """The smaller side: P for x < a, else Q, or None when Q's bound runs out. The rest is small against v and 1 − v."""
    lower = x < a
    # P = Σ_{j≥0} e^-x x^(a+j)/Γ(a+j+1) (DLMF 8.7.1), ratio x/(a+j+1).
    # Q = Σ_{i≥1} e^-x x^(a-i)/Γ(a-i+1) (DLMF 8.8.6 repeated), ratio (a-i)/x; Q(s, x) ≤ e^-x x^(s-1)/Γ(s) for s ≤ 1
    # bounds what is left while the ratio is positive.
    t = (a * x.log() - x - (a + 1).lgamma()).exp() if lower else ((a - 1) * x.log() - x - a.lgamma()).exp()
    s, j, eps = t, 0, tol()
    while True:
        r = x / (a + j + 1) if lower else (a - j - 1) / x
        if not r > 0:
            return None
        if j % 16 == 0 and (rest := rest_ball(t, r)) is not None and rest.upper() < eps * min(s.lower(), (1 - s).lower()):
            return s + rest
        t, j = t * r, j + 1
        s += t


def gamma_p(a, x, upper=False):
    """The regularized incomplete gamma P(a, x), or Q(a, x), for x > 0."""
    if a < 10:
        return x.gamma_upper(a, regularized=1) if upper else x.gamma_lower(a, regularized=1)
    if a > QUAD_SHAPE and (q := gamma_quad(a, x)) is not None:
        return q[0] if q[1] == upper else 1 - q[0]
    v, is_p = _gamma_series(a, x), x < a
    if v is None:
        v, is_p = x.gamma_upper(a, regularized=1), False
    return v if is_p != upper else 1 - v


def gamma_q(a, x):
    return gamma_p(a, x, True)


# ---------------------------------------------------------------- incomplete beta

def _psum(t, step, bound, done):
    """t_0 + t_1 + ... of positive terms: step(j, t_j) gives t_{j+1}, or None at the end; bound(j, t_j) a ball for the
    rest, or None while there is none. None past TERMS terms."""
    s = t
    for j in range(TERMS):
        if j % 16 == 0 and (rest := bound(j, t)) is not None and done(s, rest):
            return s + rest
        t = step(j, t)
        if t is None:
            return s
        s += t


def _beta_side(u, uc, p, q, flip, base):
    """I_u(p, q) as decaying positive terms. The result is base + this sum, or 1 minus it (flip), and the sum stops
    when its rest is small against that result, or below the working precision."""
    eps = arb(2) ** -(ctx.prec + 8), tol()

    def done(s, rest):
        tot = base + s + rest
        return rest.upper() < eps[1] * (1 - tot if flip else tot).lower() or rest.upper() < eps[0] * tot.lower()

    lpq = (p + q).lgamma() - (p + 1).lgamma() - q.lgamma()
    if q > 1:
        # I_u(p, q) = Σ_m T_m + I_u(p+m+1, q-m-1), T_0 = u^p uc^(q-1)/(p B(p, q)), T_{m+1}/T_m = (q-m-1)/(p+m+1)·u/uc
        # (DLMF 8.17.18), while q-m-1 ≥ 1; the last piece with 0 < q-m-1 < 1 comes from the series below
        T, w, switch = (p * u.log() + (q - 1) * uc.log() + lpq).exp(), u / uc, []

        def step(m, T):
            c = q - m - 1
            if c >= 1:
                return T * c / (p + m + 1) * w
            if not c.is_zero():
                switch.append(m)

        def bound(m, T):
            c = q - m - 1
            if c.is_zero():
                return arb(0)
            r = (u * (p + q) / (p + m + 2)).max(u)
            return arb(0).union((T * c / (p + m + 1) * u / (1 - r)).upper()) if r < 1 else None

        s = _psum(T, step, bound, done)
        if s is None or not switch:
            return s
        rest = _beta_side(u, uc, p + switch[0] + 1, q - switch[0] - 1, flip, base + s)
        return None if rest is None else s + rest
    # I_u(p, q) = Σ_n t_n, t_0 = u^p uc^q/(p B(p, q)), t_{n+1}/t_n = u(p+q+n)/(p+n+1), monotone toward u (DLMF 8.17.8)
    return _psum((p * u.log() + q * uc.log() + lpq).exp(), lambda n, t: t * u * (p + q + n) / (p + n + 1),
                 lambda n, t: rest_ball(t, (u * (p + q + n) / (p + n + 1)).max(u)), done)


def _beta_cost(u, uc, p, q):
    """Roughly how many terms _beta_side needs."""
    u, uc, p, q = float(u), float(uc), float(p), float(q)
    series = 95 / max(-math.log1p(-uc) if uc < 1 else math.inf, 1e-300)
    if q <= 1:
        return series
    n = max(0.0, (q - 1) * u - (p + 1) * uc) + 12 * math.sqrt((p + q) * u * uc) + 20
    return n if n < q else q + series


def _beyond_complement(u, uc, p, q):
    """True when I_u(p, q) is so small that 1 − I_uc(q, p) keeps no digit of it at PREC_MAX bits."""
    u, uc, p, q = float(u), float(uc), float(p), float(q)
    return 0 < uc < 1 and (p * math.log1p(-uc) + q * math.log(uc) + math.lgamma(p + q) - math.lgamma(p + 1)
                           - math.lgamma(q)) < -PREC_MAX * math.log(2)


def _beta_i(x, xc, a, b):
    """I_x(a, b) from the side with fewer terms, I_x(a, b) or 1 − I_xc(b, a) (DLMF 8.17.4); None when both are too long."""
    if a == 1:
        return -(b * xc.log()).expm1()
    if min(a, b) >= 1 and max(a, b) > QUAD_SHAPE and (q := beta_quad(x, xc, a, b)) is not None:
        return 1 - q[0] if q[1] else q[0]
    sides = sorted(((_beta_cost(*s), flip, s) for flip, s in ((False, (x, xc, a, b)), (True, (xc, x, b, a)))),
                   key=lambda s: s[0])
    best = None
    for cost, flip, s in sides:
        if best is not None and cost > DIRECT and not _beyond_complement(*s):
            return best
        v = _beta_side(*s, flip, arb(0))
        if v is None:
            continue
        v = 1 - v if flip else v
        if tight(v):
            return v
        if best is None or v.rad() * abs(best.mid()) < best.rad() * abs(v.mid()):
            best = v
    return best


def _beta_pfaff(u, uc, p, q):
    """I_u(p, q) for q ≤ 1 = u^p uc^(q-1) Γ(p+q)/(Γ(p+1)Γ(q)) Σ_n (1-q)_n/(p+1)_n (-u/uc)^n (DLMF 8.17.8 with 15.8.1).
    The series diverges, but its remainder is at most the next term (Taylor on DLMF 15.6.1); None when the terms stop
    falling before the stop."""
    w, g, s, eps = u / uc, arb(1), arb(1), tol()
    for n in range(TERMS):
        new = -g * (1 - q + n) / (p + 1 + n) * w
        if not abs(new) < abs(g) and not new.is_zero():
            return None
        if abs(new).upper() < eps * s.lower():
            return (p * u.log() + (q - 1) * uc.log() + (p + q).lgamma() - (p + 1).lgamma() - q.lgamma()).exp() \
                * (s + arb(0, abs(new).upper()))
        g = new
        s += g


def _beta_step(x, xc, a, b):
    """I_x(a, b) = I_x(a, b+1) − x^a xc^b/(b B(a, b)) (DLMF 8.17.21), with I_x(a, b+1) by quadrature."""
    r = beta_quad(x, xc, a, b + 1)
    return None if r is None else (1 - r[0] if r[1] else r[0]) - (a * x.log() + b * xc.log() - ln_beta(a, b)).exp() / b


@memo
def beta_i(x, xc, a, b):
    """The regularized incomplete beta I_x(a, b), xc = 1 − x given by the caller so that it carries no cancellation.
    For b ≤ 1 near x = 1 the direct series needs about 1/xc terms, and the complement cancels a small value: there the
    Pfaff form and the step in b serve."""
    small = b <= 1 and _beyond_complement(x, xc, a, b)
    routes = [_beta_i]
    if small:
        ratio = -math.log1p(-float(xc)) - math.log1p((float(b) - 1) / (float(a) + 1))
        long = (ctx.prec + 8) * math.log(2) > (TERMS + 1) * ratio
        routes = [_beta_pfaff] if _beta_cost(x, xc, a, b) > TERMS else [_beta_pfaff, _beta_i] if long else [_beta_i, _beta_pfaff]
    if b < 1 and a > QUAD_SHAPE:
        routes.append(_beta_step)
    best = None
    for route in routes:
        v = route(x, xc, a, b)
        if v is not None and tight(v):
            return v
        best = v if best is None else best
    if best is None:
        raise Reject("every incomplete beta series is too long")
    return best
