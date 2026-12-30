"""Null distributions of test statistics: Studentized range, Kolmogorov–Smirnov, Mann–Whitney, two-sample Smirnov."""
import functools
import math
from fractions import Fraction

import numpy as np
from flint import acb, arb, arb_mat, ctx, fmpz_poly
from scipy.special import log_ndtr

from distributions import INF, cont, disc, smooth, t_logpdf, t_tail, whole
from engine import Reject, frac, memo, num, tight, tol
from incomplete import beta_i

# ---------------------------------------------------------------- Studentized range: k groups, ν degrees of freedom

# cdf = ∫ g(t) W(q e^t) dt, sf = ∫ g V(q e^t), pdf = ∫ g e^t W'(q e^t), with t = log s, s = χ_ν/√ν,
# g(t) = exp(C + νt − νe^{2t}/2), n = k − 1 and, D = Φ(z) − Φ(z − w):
# W(w) = k ∫ φ(z) D^n dz, V(w) = k ∫ φ(z)(Φ(z)^n − D^n) dz, W'(w) = kn ∫ φ(z) φ(z − w) D^(n−1) dz
REL_BITS = 64        # tolerance 2^-(REL_BITS + 12) of the value for the cells, 2^-(REL_BITS + 8) for the tails
RHO, ARCS = 3, 10    # Bernstein ellipse of the Gauss–Legendre error bound, and the balls covering its boundary
NODES = 60           # nodes per variable in a cell before it is split
FLOOR = arb(2) ** -16494


def Phi(x):
    return (-x / arb(2).sqrt()).erfc() / 2


def phi(x):
    return (-x * x / 2).exp() / (2 * arb.pi()).sqrt()


@functools.lru_cache(maxsize=None)
def _legendre(n, prec):
    return [arb.legendre_p_root(n, i, weight=True) for i in range(n)]


def _bound(z, w, k, mode):
    """An upper bound of the inner integrand over the balls z and w; D = w ∫_0^1 φ(z − τw) dτ limits the blow-up."""
    n, a, b = k - 1, Phi(z), Phi(z - w)
    D = min(abs(a - b).upper(), abs(w * phi(z - arb(0.5, 0.5) * w)).upper())
    f = k * abs(phi(z)).upper()
    if mode == "cdf":
        return f * D**n
    if mode == "sf":   # |a^n − D^n| ≤ |b| n max(|a|, |D|)^(n−1)
        return f * abs(b).upper() * n * max(abs(a).upper(), D) ** (n - 1)
    return f * n * D ** (n - 1) * abs(phi(z - w)).upper()


def _chernoff(nu, t):
    """A bound of P(s ≥ e^t) for t ≥ 0 and of P(s ≤ e^t) for t ≤ 0."""
    return min(arb(1), (-(nu / 2) * ((2 * t).exp() - 1 - 2 * t)).exp().upper())


def _cuts(q, k, nu, mode, target):
    """Cut points L, U in z and t0, t1 in t, each pushed out until its tail bound is below target, and their sum."""
    n, s2, s2pi, one = k - 1, arb(2).sqrt(), (2 * arb.pi()).sqrt(), arb(1)
    step = min(arb(0.1), arb(0.25) / nu.sqrt())

    def push(x, dx, f):
        while not (b := f(x).upper()) < target:
            x += dx
        return x, b
    U, b1 = push(arb(2), 1, lambda U: k * Phi(-U) * (n / s2pi if mode == "pdf" else 1))
    L, b2 = push(arb(-2), -1, lambda L: {"cdf": Phi(L) ** k, "sf": k * n * Phi(L) ** 2 / 2, "pdf": k * n * Phi(L) / s2pi}[mode])
    # in t: the χ tail bound times the largest inner value beyond the cut. W ≤ k(w/√(2π))^n, V ≤ kn Φ(−w/√2),
    # W' ≤ kn φ(w/√2)/√2 and, below, W' ≤ kn (w/√(2π))^(n−1)/(2√π); E[s; s > S] ≤ √P(s > S)

    def high(t):
        P, w = _chernoff(nu, t), q * t.exp()
        return {"cdf": P, "sf": P * min(one, (k * n * Phi(-w / s2)).upper()), "pdf": P.sqrt() * k * n * phi(w / s2) / s2}[mode]

    def low(t):
        P, S = _chernoff(nu, t), t.exp()
        return {"cdf": P * min(one, (k * (q * S / s2pi) ** n).upper()), "sf": P,
                "pdf": S * P * k * n * (q * S / s2pi) ** (n - 1) / (2 * arb.pi().sqrt())}[mode]
    t1, b3 = push(arb(0), step, high)
    t0, b4 = push(arb(0), -step, low)
    return L, U, t0, t1, b1 + b2 + b3 + b4


def _tensor(q, k, nu, mode, M, rel_bits):
    """The double integral as a ball, with its tolerance set by its rough size M, and the part of the radius that comes
    from the quadrature. Product Gauss–Legendre on adaptive cells; per cell and variable the error is at most
    K ρ^(−2n) r B (Trefethen 2008, Thm 4.5, K = 64/(15(ρ² − 1))), r the half-length and B the largest |integrand| on
    the ellipse in that variable times the real cell in the other."""
    n, eps = k - 1, arb(M) * arb(2) ** (-rel_bits - 12)
    L, U, t0, t1, tail = _cuts(q, k, nu, mode, (16 * eps).upper())
    rho, pi = arb(RHO), arb.pi()
    K, lrho2 = arb(64) / 15 / (rho * rho - 1), 2 * rho.log()
    circle = [rho * acb(0, arb((2 * j + 1) * pi / ARCS, pi / ARCS)).exp() for j in range(ARCS)]
    arcs = [(e + 1 / e) / 2 for e in circle]
    C, rk = arb(2).log() + nu / 2 * (nu / 2).log() - (nu / 2).lgamma(), 1 / (2 * pi).sqrt()
    radius = [tail]

    def size(t, z):
        s = t.exp()
        g = (C + nu * t - nu * s * s / 2).exp() * (s if mode == "pdf" else 1)
        r = abs(g).upper() * _bound(z, q * s, k, mode)
        return r if r.is_finite() else arb("inf")

    def need(B, area):
        """The smallest number of nodes with K ρ^(−2n) · area · B ≤ eps/2."""
        x = K * area * B / (eps / 2)
        if x.upper() <= 1:
            return 2
        v = float((x.log() / lrho2).upper()) if x.is_finite() else INF
        return max(2, int(v) + 1) if v < 1e9 else 10**9

    def pieces(a, b):
        h = (b - a) / 3
        return [a + (i + arb(0.5)) * h + arb(0, (h / 2).upper()) for i in range(3)]

    def cell(ta, tb, za, zb, depth=0):
        if depth > 300:
            raise Reject("too many cell splits")
        rt, mt, rz, mz = (tb - ta) / 2, (tb + ta) / 2, (zb - za) / 2, (zb + za) / 2
        tp, zp = pieces(ta, tb), pieces(za, zb)
        v = (4 * rt * rz * max(size(t, z) for t in tp for z in zp)).upper()
        if v <= eps.lower():
            radius.append(v)
            return arb(v / 2, v / 2)
        Bt = max(size(mt + rt * x, z) for x in arcs for z in zp)
        Bz = max(size(t, mz + rz * x) for x in arcs for t in tp)
        nt, nz = need(Bt, 2 * rt * rz), need(Bz, 2 * rt * rz)
        if max(nt, nz) > NODES:
            # an infinite bound in z comes from the t pieces, so only a split in t can shrink it
            if nt >= nz or nz == 10**9:
                return cell(ta, mt, za, zb, depth + 1) + cell(mt, tb, za, zb, depth + 1)
            return cell(ta, tb, za, mz, depth + 1) + cell(ta, tb, mz, zb, depth + 1)
        err = (K * 2 * rt * rz * (rho ** (-2 * nt) * Bt + rho ** (-2 * nz) * Bz)).upper()
        zs = [(z, wz * k * (-z * z / 2).exp() * rk, Phi(z), Phi(-z)) for z, wz in
              ((mz + rz * x, wz) for x, wz in _legendre(nz, ctx.prec))]
        total = arb(0)
        for x, wt in _legendre(nt, ctx.prec):
            t = mt + rt * x
            s = t.exp()
            w, row = q * s, arb(0)
            for z, c, a, ac in zs:
                b = Phi(z - w)
                D = a - b if z.mid() < w.mid() / 2 else Phi(w - z) - ac
                if mode == "cdf":
                    row += c * D**n
                elif mode == "pdf":
                    row += c * n * D ** (n - 1) * phi(z - w)
                elif (b / a).upper() < 0.5:   # no cancellation in a^n − D^n = −a^n expm1(n log1p(−b/a))
                    row -= c * a**n * (n * (-b / a).log1p()).expm1()
                else:
                    row += c * (a**n - D**n)
            total += wt * (C + nu * t - nu * s * s / 2).exp() * (s if mode == "pdf" else 1) * row
        radius.append(err)
        return total * rt * rz + arb(0, err)
    v = cell(t0, t1, L, U)
    return v + arb(tail / 2, tail / 2), sum(radius, arb(0)).upper()


def _log_size(q, k, nu, mode):
    """The log of the integral to about one digit, by the trapezoid rule in floats; it only sets the tolerance."""
    lq, n = float(q.log()), k - 1

    def inner(t):
        w = math.exp(min(lq + t, 700.0))
        # beyond w = 100 the mass sits near z = 0 (cdf) or z = w/2 (sf and pdf)
        z = np.linspace(-12, w + 12, 600) if w < 100 else np.r_[p := np.linspace(-12, 12, 300), w / 2 + p]
        a, b = log_ndtr(z), log_ndtr(z - w)
        with np.errstate(all="ignore"):
            # log D from the side where Φ is small; near w = 0 it is w φ(z − w/2)
            hi, lo = np.where(z < w / 2, a, log_ndtr(w - z)), np.where(z < w / 2, b, log_ndtr(-z))
            D = np.where(w < 1e-3, lq + t - (z - w / 2) ** 2 / 2 - 0.919, hi + np.log1p(-np.exp(lo - hi)))
            # a^n − D^n = a^n (1 − (1 − b/a)^n), which is n (b/a) a^n once b/a is below the resolution of 1 − b/a
            gap = np.where(b - a < -30, math.log(n) + b - a, np.log(-np.expm1(n * (D - a))))
            f = {"cdf": n * D, "sf": n * a + gap,
                 "pdf": math.log(n) + (n - 1) * D - (z - w) ** 2 / 2 - 0.919}[mode]
        f = np.nan_to_num(f - z * z / 2 - 0.919 + math.log(k), nan=-np.inf, posinf=-np.inf)
        return np.logaddexp.reduce(f) + math.log(z[1] - z[0])
    c = math.log(2) + nu / 2 * math.log(nu / 2) - math.lgamma(nu / 2)
    lo, hi = -max(0.0, lq) - 40, 0.5 * math.log((nu + n) / nu) + 4
    for _ in range(4):   # zoom in on the part that carries the integral
        t = np.linspace(lo, hi, 80)
        f = np.array([c + nu * x - nu * math.exp(2 * x) / 2 + inner(x) + (x if mode == "pdf" else 0) for x in t])
        big = np.flatnonzero(f > f.max() - 12)
        lo, hi = t[max(big[0] - 1, 0)], t[min(big[-1] + 1, len(t) - 1)]
    return float(np.logaddexp.reduce(f) + math.log(t[1] - t[0]))


@memo
def _sr_ball(q, k, nu, mode):
    M, bits = arb(_log_size(q, k, float(nu), mode)).exp(), REL_BITS
    if q > 1 and M < FLOOR:
        raise Reject("below the binary128 range")
    # D cancels about log2(1/q) bits
    with ctx.workprec(ctx.prec + (int(-float(q.log()) / math.log(2)) + 10 if q < 1 else 0)):
        for _ in range(2):
            v, quad = _tensor(q, k, nu, mode, M, bits)
            if tight(v) or 2 * quad < v.rad():   # tight, or too wide by the arithmetic, which more precision mends
                return v
            M, bits = abs(v.mid()), bits + 8
    raise Reject("the quadrature radius stays too wide")


def _sr_far(q, k, nu):
    """A bound of sf, P(s < e^t) + V(q e^t) for the best t ≤ 0 on a grid."""
    best, t = arb(1), arb(0)
    while q > 1 and t > -(q.log() + 5):
        best, t = min(best, (_chernoff(nu, t) + k * (k - 1) * Phi(-q * t.exp() / arb(2).sqrt())).upper()), t - 0.05
    return best


def sr_side(upper):
    def f(z, k, nu):
        k = whole(k)
        if (far := _sr_far(z, k, nu)) < FLOOR:
            if upper:
                raise Reject("below the binary128 range")
            return 1 - arb(0).union(far)
        if k == 2:   # the range of two normals is √2|Z|, so sf = 2 P(T > q/√2)
            with ctx.workprec(ctx.prec + max(0, math.ceil(math.log2(float(nu)))) + 10):
                v = 2 * t_tail(z / arb(2).sqrt(), nu)
                if not upper and not v < 0.5:
                    q2 = z * z / 2
                    return beta_i(q2 / (nu + q2), nu / (nu + q2), num(Fraction(1, 2)), nu / 2)
                return v if upper else 1 - v
        small = "cdf" if _log_size(z, k, float(nu), "cdf") < math.log(0.5) else "sf"
        v = _sr_ball(z, k, nu, small)
        return v if (small == "sf") == upper else 1 - v
    return f


def sr_pdf(z, k, nu):
    k = whole(k)
    if k > 2:
        if _sr_far(z, k, nu) < FLOOR:
            raise Reject("below the binary128 range")
        return _sr_ball(z, k, nu, "pdf")
    with ctx.workprec(ctx.prec + max(0, math.ceil(math.log2(float(nu)))) + 10):
        return arb(2).sqrt() * t_logpdf(z / arb(2).sqrt(), nu).exp()


def sr_start(m, p, rest, x0):
    """The deep upper root from the tail law sf ≈ A q^(−ν), A = C(k, 2) E|Z1 − Z2|^ν P(χ²_ν/ν < ε²)/ε^ν as ε → 0, once
    that is far past both the normal range's own tail and √ν; SciPy's isf stops near q = 1e4."""
    from scipy.special import erfcinv
    k, nu, loc, scale = rest
    if m != "sf":
        return x0
    log_a = (math.log(k * (k - 1) / 2) + nu * math.log(2) + math.lgamma((nu + 1) / 2) - math.log(math.pi) / 2
             + nu / 2 * math.log(nu / 2) - math.lgamma(nu / 2 + 1))
    log_q = (log_a - math.log(p)) / nu
    near = 10 * (2 * float(erfcinv(min(1.0, 2 * p / (k * (k - 1))))) + math.sqrt(nu))
    if log_q <= math.log(max((x0 - loc) / scale if math.isfinite(x0) else 0.0, near)):
        return x0
    return loc + scale * math.exp(log_q) if log_q < 709 else INF


# the quadrature radius, about 1e-21, hides a difference quotient: the density has no condition number, and the others
# count ν as exact
cont("studentized_range_dist", ("k", "df"), "studentized_range", pdf=sr_pdf, cdf=sr_side(False), sf=sr_side(True), lo=0,
     end=lambda Z, k, nu: 0.0 if k > 2 else sr_pdf(arb(0), k, nu), start=sr_start,
     real=lambda m: None if m == "pdf" else ("q", "x", "loc", "scale"))

# ---------------------------------------------------------------- Kolmogorov's limit law


def series(term, ratio=None):
    """Σ_{k≥1} term(k), positive with every later term ratio at most ratio(k); without `ratio` Σ (−1)^(k−1) term(k) of
    falling terms, whose rest is below the first omitted one."""
    s, k = arb(0), 1
    while True:
        t = term(k)
        rest = t * ratio(k) / (1 - ratio(k)) if ratio else t
        if ratio:
            s += t
        # a sum still containing 0 cannot tell what is small: a higher precision has to
        if (k > 1 or ratio) and (not abs(s.mid()) > s.rad() or abs(rest / s).mid() < tol()):
            return s + (arb(0).union(rest.upper()) if ratio else t * arb(0.5, 0.5) * (1 if k % 2 else -1))
        if not ratio:
            s += t if k % 2 else -t
        k += 1


# sf(z) = 2 Σ (−1)^(k−1) e^(−2k²z²), and cdf(z) = √(2π)/z Σ e^(−(2k−1)²π²/(8z²)) by Jacobi's theta transformation
def kb_cdf(z):
    if z > 1.2:
        return 1 - kb_sf(z)
    a = arb.pi() ** 2 / (8 * z * z)
    return (2 * arb.pi()).sqrt() / z * series(lambda k: (-a * (2 * k - 1) ** 2).exp(), lambda k: (-8 * a * k).exp())


def kb_sf(z):
    return 2 * series(lambda k: (-2 * k * k * z * z).exp()) if z > 1.2 else 1 - kb_cdf(z)


def kb_pdf(z):
    if z > 1.2:
        return 8 * z * series(lambda k: k * k * (-2 * k * k * z * z).exp())
    # the derivative of the cdf series: √(2π)/z² Σ (2b_k − 1) e^(−b_k), b_k = (2k − 1)²π²/(8z²) > 0.85; a term ratio is
    # at most 22 e^(−8ak)
    a = arb.pi() ** 2 / (8 * z * z)

    def term(k):
        b = a * (2 * k - 1) ** 2
        return (2 * b - 1) * (-b).exp()
    return (2 * arb.pi()).sqrt() / (z * z) * series(term, lambda k: 22 * (-8 * a * k).exp())


cont("kolmogorov_dist", (), "kstwobign", pdf=kb_pdf, cdf=kb_cdf, sf=kb_sf, lo=0, kink=smooth)

# ---------------------------------------------------------------- Kolmogorov–Smirnov, n uniforms

ks_real = {"real": lambda m: ("q", "x", "loc", "scale"), "exact": True}


def ks1_terms(Z, n, js):
    """C(n, j) (z + j/n)^(j−1) (1 − z − j/n)^(n−j), with its two bases. Over the j with 1 − z − j/n > 0 these sum to
    (sf − (1 − z)^n)/z, all positive (Birnbaum and Tingey 1951); over the others to cdf/z (Abel's identity)."""
    for j in js:
        a, b = num(Z + Fraction(j, n)), num(1 - Z - Fraction(j, n))
        yield j, a, b, num(math.comb(n, j)) * a ** (j - 1) * b ** (n - j)


def ks1_split(Z, n):
    n = whole(n)
    return n, math.ceil(n * (1 - Z)) - 1


@memo
def ks1_sf(Z, n):
    n, J = ks1_split(Z, n)
    return num(1 - Z) ** n + num(Z) * sum((t for *_, t in ks1_terms(Z, n, range(1, J + 1))), arb(0))


def ks1_cdf(Z, n):
    n, J = ks1_split(Z, n)
    return num(Z) * sum((t for *_, t in ks1_terms(Z, n, range(max(J + 1, 1), n + 1))), arb(0))


def ks1_pdf(Z, n):
    n, J = ks1_split(Z, n)
    return n * num(1 - Z) ** (n - 1) - sum((t * (1 + num(Z) * ((j - 1) / a - (n - j) / b))
                                           for j, a, b, t in ks1_terms(Z, n, range(1, J + 1))), arb(0))


cont("kolmogorov_smirnov_one_sided_dist", ("n",), "ksone", pdf=ks1_pdf, cdf=ks1_cdf, sf=ks1_sf, lo=0, hi=1,
     end=lambda Z, n: arb(1) if Z == 0 else power(n), kink=lambda Z, n: Z in (0, 1, 1 / frac(n), 2 / frac(n)), **ks_real)


def power(n):
    """The one-sided density at z = 1, n(1 − z)^(n−1)."""
    return arb(1) if n == 1 else 0.0


@memo
def ks2_durbin(Z, n, density):
    """n!/n^n (H^n)_(k,k), k = ⌊nz⌋ + 1, with Durbin's (2k−1)-square matrix H (Marsaglia, Tsang and Wang 2003), or its
    derivative in z, n!/n^n Σ_i u_i H' v_(n−1−i), u_i = e_kᵀH^i, v_j = H^j e_k; H' is 0 off column 0 and the last row."""
    k = math.floor(n * Z) + 1
    m, h, two = 2 * k - 1, num(k - n * Z), num(2 * (k - n * Z) - 1)
    fact = [arb(math.factorial(i)) for i in range(m + 2)]
    H = arb_mat(m, m)
    for i in range(m):
        for j in range(min(m, i + 2)):
            H[i, j] = 1 / fact[i - j + 1]
    for i in range(m):
        H[i, 0] -= h ** (i + 1) / fact[i + 1]
        H[m - 1, i] -= h ** (m - i) / fact[m - i]
    if two > 0:
        H[m - 1, 0] += two**m / fact[m]
    e = arb_mat(m, 1)
    e[k - 1, 0] = 1
    scale = (arb(n + 1).lgamma() - n * arb(n).log()).exp()
    vs = [e]
    for _ in range(n - 1 if density else n):
        vs.append(H * vs[-1])
    if not density:
        return scale * vs[-1][k - 1, 0]
    col, row = [n * h**i / fact[i] for i in range(m)], [n * h ** (m - j - 1) / fact[m - j - 1] for j in range(m)]
    if two > 0:
        col[m - 1] -= 2 * n * m * two ** (m - 1) / fact[m]
    col[m - 1] += row[0]
    u, s = e.transpose(), arb(0)
    for w in reversed(vs):
        s += w[0, 0] * sum((u[0, r] * col[r] for r in range(m)), arb(0)) \
            + u[0, m - 1] * sum((row[j] * w[j, 0] for j in range(1, m)), arb(0))
        u = u * H
    return scale * s


def ks2(m):
    def f(Z, n):
        n_, n = n, whole(n)
        if n * Z <= 1:   # cdf = n! (2z − 1/n)^n
            b, g = num(2 * Z - Fraction(1, n)), num(math.factorial(n))
            return 2 * n * g * b ** (n - 1) if m == "pdf" else g * b**n if m == "cdf" else 1 - g * b**n
        if Z >= Fraction(1, 2):   # D⁺ ≥ z and D⁻ ≥ z exclude each other
            v = 2 * ks1_pdf(Z, n_) if m == "pdf" else 2 * ks1_sf(Z, n_)
            return 1 - v if m == "cdf" else v
        if m == "pdf":
            return ks2_durbin(Z, n, True)
        # D⁺ ≥ z and D⁻ ≥ z are negatively related (Esary, Proschan and Walkup 1967), so sf is in [2s − s², 2s]
        s = ks1_sf(Z, n_)
        if s <= 2e-17:
            v = 2 * s - s * s / 2 + arb(0, (s * s / 2).upper())
            return 1 - v if m == "cdf" else v
        v = ks2_durbin(Z, n, False)
        return v if m == "cdf" else 1 - v
    return f


cont("kolmogorov_smirnov_two_sided_dist", ("n",), "kstwo", pdf=ks2("pdf"), cdf=ks2("cdf"), sf=ks2("sf"),
     lo=lambda n: 1 / (2 * frac(n)), hi=1, end=lambda Z, n: arb(2) if n == 1 and Z == 1 else 0.0,
     kink=lambda Z, n: 0 <= Z <= 1 and (2 * Z * frac(n)).denominator == 1, **ks_real)

# ---------------------------------------------------------------- rank tests without ties: exact counts


@functools.lru_cache(maxsize=64)
def mw_counts(m, n):
    """The number of orderings with U = #{(i, j): a_i > b_j} = k, for each k: the coefficients of the Gaussian binomial
    [m + n choose m]_q = Π_{i≤m} (1 − q^(n+i))/(1 − q^i)."""
    p = fmpz_poly([1])
    for i in range(1, m + 1):
        p = p * fmpz_poly([1] + [0] * (n + i - 1) + [-1]) // fmpz_poly([1] + [0] * (i - 1) + [-1])
    return [int(v) for v in p.coeffs()]


def share(count, m, n):
    return num(Fraction(count, math.comb(m + n, m)))


def mw(pick):
    def f(k, n1, n2):
        m, n = whole(n1), whole(n2)
        return share(sum(pick(mw_counts(m, n), k)), m, n)
    return f


disc("mann_whitney_u_dist", ("n1", "n2"), None, lambda k, *s: mw(lambda c, k: c[k:k + 1])(k, *s).log(),
     mw(lambda c, k: c[:k + 1]), mw(lambda c, k: c[k + 1:]), lambda m, n: (0, whole(m) * whole(n)))


@memo
def smirnov_paths(k, m, n):
    """The lattice paths from (0, 0) to (m, n) with |i n − j m| ≤ k gcd(m, n) at every point: the orders with
    lcm(m, n) · D ≤ k."""
    band = k * math.gcd(m, n)
    row = [1] + [0] * n
    for i in range(m + 1):
        for j in range(n + 1):
            row[j] = 0 if abs(i * n - j * m) > band else row[j] + (row[j - 1] if j else 0)
    return row[n]


def smirnov(upper):
    def f(k, n1, n2):
        m, n = whole(n1), whole(n2)
        c = smirnov_paths(k, m, n)
        return share(math.comb(m + n, m) - c if upper else c, m, n)
    return f


disc("smirnov_two_sample_dist", ("n1", "n2"), None, None, smirnov(False), smirnov(True),
     lambda m, n: (0, math.lcm(whole(m), whole(n))))
