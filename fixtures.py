"""Write commonstats' accuracy fixtures: a seeded sample of data/ under commonstats' own names and parameters.

    python fixtures.py OUT [--rows 2000] [--seed 1]

Each function gets up to --rows points, spread evenly over its regimes, in OUT/accuracy_<group>.json. The regions that
commonstats documents as accuracy exceptions are left out.
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import polars as pl

from engine import digits

DATA = Path(__file__).resolve().parent / "data"
CONT = {"pdf": "pdf", "logpdf": "log_density", "cdf": "cdf", "sf": "sf", "logcdf": "ln_cdf", "logsf": "ln_sf",
        "quantile": "quantile", "isf": "isf"}
DISC = {"pmf": "mass", "logpmf": "log_mass", "cdf": "cdf", "sf": "sf", "quantile": "quantile"}
TAILS = {"cdf": "cdf", "sf": "sf"}
F64_MAX, LN_MIN, LN_MAX = Decimal(1.7976931348623157e308), -708.3964185322641, 709.782712893384
LOGS = ("ln_", "log_", "lgamma", "lbeta")


def number(t):
    """A stored value as a Decimal; 0 or ±inf past 1e±100000, since Decimal cannot hold the longest exponents."""
    m, _, e = t.partition("e")
    e = int(e or 0)
    return Decimal(m) * (0 if e < -10**5 else Decimal("inf")) if abs(e) > 10**5 else Decimal(m).scaleb(e)


class Skip(Exception):
    """The row has no exact counterpart in commonstats' parameters."""


def plain(r):
    """The inputs of a row in standard form."""
    if r["loc"] != 0 or r["scale"] != 1:
        raise Skip
    return r


def moved(new, old, r):
    """`new`, the f64 of a converted input; skipped where its rounding (new against the exact old) can move the
    result by more than 1e-15, judged by the row's whole condition number."""
    drift = abs(Decimal(new) - old) / abs(old)
    if new < sys.float_info.min or drift and (r["cond"] is None or drift * Decimal(r["cond"]) > Decimal(1e-15)):
        raise Skip
    return new


def rate(r):
    """1/scale for a type with a rate and no location."""
    if r["loc"] != 0 or not math.isfinite(1 / r["scale"]):
        raise Skip
    return moved(1 / r["scale"], 1 / Decimal(r["scale"]), r)


def scale(r):
    if r["loc"] != 0:
        raise Skip
    return r["scale"]


def ends(r):
    """The ends loc and loc + scale of a uniform, where f64 holds the sum exactly."""
    a, b = r["loc"], r["loc"] + r["scale"]
    if Fraction(a) + Fraction(r["scale"]) != Fraction(b):
        raise Skip
    return [a, b]


def tied(r):
    """True where q is past cdf(k - 1) by rounding only: commonstats then returns k - 1 (its tolerance, doubled, whose
    absolute part holds above ½ only)."""
    q = Decimal(r["q"])
    return abs(q - Decimal(r["quantile_below"])) <= Decimal(2e-13) * min(q, 1 - q) + Decimal(2.0**-53 if q > 0.5 else 0)


def excepted(fn, p, x, t):
    """True in the regions where commonstats' accuracy tables list an exception to its pass rule, for the parameters p,
    the input x and the value t. Change together with those tables."""
    ty, _, m = fn.partition(".")
    if ty == "fisherf":
        return max(p) >= 8e8 and min(p) < 16 or m in ("quantile", "isf") and x < sys.float_info.min
    if ty == "mannwhitney":
        a, b = p
        return min(p) >= 22 and a + b >= 58 and abs(x - a * b / 2) <= 3.3 * math.sqrt(a * b * (a + b + 1) / 12) and t < 0.1
    if ty == "kstwo":
        return p[0] >= 12 and p[0] * x * x < 3.7 and t < 0.015
    if fn == "studentizedrange.pdf":
        return p[0] >= 22 and x < 2 or x >= 10
    if fn == "gamma.log_density":
        return p[0] <= 1e-10 and 0.5 * p[0] < x * p[1] < 2 * p[0]
    if fn == "lognormal.log_density":
        return abs(t) < 1.2e-5
    if fn == "weibull.log_density":
        return p[0] < 0.05 and p[1] <= 1e-290
    return fn == "weibull.ln_sf" and x / p[1] > 1e307


def whole(v):
    if abs(v) >= 2**63:
        raise Skip
    return int(v)


# commonstats type -> (group, file stem, method names, row -> parameters); an int parameter is written as an integer
DISTS = {
    "normal": ("continuous", "normal", CONT, lambda r: [r["loc"], r["scale"]]),
    "cauchy": ("continuous", "cauchy", CONT, lambda r: [r["loc"], r["scale"]]),
    "uniform": ("continuous", "uniform", CONT, ends),
    "exponential": ("continuous", "exponential", CONT, lambda r: [rate(r)]),
    "gamma": ("continuous", "gamma", CONT, lambda r: [r["a"], rate(r)]),
    "weibull": ("continuous", "weibull", CONT, lambda r: [r["c"], scale(r)]),
    "inversegaussian": ("continuous", "inverse_gaussian", CONT,
                        lambda r: [moved(r["mu"] * scale(r), Decimal(r["mu"]) * Decimal(r["scale"]), r), r["scale"]]),
    "studentt": ("continuous", "student_t", CONT, lambda r: [plain(r)["df"]]),
    "chisquared": ("continuous", "chi_squared", CONT, lambda r: [plain(r)["df"]]),
    "fisherf": ("continuous", "f", CONT, lambda r: [plain(r)["dfn"], r["dfd"]]),
    "lognormal": ("continuous", "log_normal", CONT, lambda r: [0.0, plain(r)["s"]]),
    "beta": ("continuous", "beta", CONT, lambda r: [plain(r)["a"], r["b"]]),
    "studentizedrange": ("continuous", "studentized_range", CONT, lambda r: [plain(r)["k"], r["df"]]),
    "bernoulli": ("discrete", "bernoulli", DISC, lambda r: [r["p"]]),
    "binomial": ("discrete", "binomial", DISC, lambda r: [whole(r["n"]), r["p"]]),
    "poisson": ("discrete", "poisson", DISC, lambda r: [r["mu"]]),
    "geometric": ("discrete", "geometric", DISC, lambda r: [r["p"]]),
    "negbinomial": ("discrete", "negative_binomial", DISC, lambda r: [r["n"], r["p"]]),
    "hypergeometric": ("discrete", "hypergeometric", DISC, lambda r: [whole(r["M"]), whole(r["n"]), whole(r["N"])]),
    "mannwhitney": ("htest", "mann_whitney_u", TAILS, lambda r: [whole(r["n1"]), whole(r["n2"])]),
    "smirnov2": ("htest", "smirnov_two_sample", {"sf": "sf"}, lambda r: [whole(r["n1"]), whole(r["n2"])]),
    "kolmogorov": ("htest", "kolmogorov", {"sf": "sf"}, lambda r: plain(r) and []),
    "ksone": ("htest", "kolmogorov_smirnov_one_sided", {"sf": "sf"}, lambda r: [whole(plain(r)["n"])]),
    "kstwo": ("htest", "kolmogorov_smirnov_two_sided", {"sf": "sf"}, lambda r: [whole(plain(r)["n"])]),
}


def x_of(r):
    return whole(r["k"]) if "k" in r and "x" not in r and "q" not in r else r["q"] if "q" in r else r["x"]


def mvn(r):
    d = sum(c.startswith("mean_") for c in r)
    I = range(1, d + 1)
    return [r[f"mean_{i}"] for i in I] + [r[f"cov_{i}_{j}"] for j in I for i in I] + [r[f"x_{i}"] for i in I]


# commonstats function -> (group, file, column, row -> parameters, row -> x)
SOURCES = [(f"{ty}.{fn}", group, f"{stem}_dist.{'inverse' if m in ('quantile', 'isf') else 'forward'}", m, params, x_of)
           for ty, (group, stem, methods, params) in DISTS.items() for m, fn in methods.items()]
SOURCES += [(f"mvnormal.{fn}", "multivariate", f"multivariate_normal_dist.d{d}.forward", m, mvn,
             lambda r: sum(c.startswith("mean_") for c in r))
            for m, fn in (("pdf", "pdf"), ("logpdf", "log_density")) for d in (2, 3, 5, 10, 20)]
SOURCES += [(fn, "special", f"{f}_func.{d}", m, lambda r: [], lambda r: r["x"] if "x" in r else r["p"])
            for fn, f, d, m in (("lgamma", "log_gamma", "forward", "value"), ("gamma", "gamma", "forward", "value"),
                                ("digamma", "digamma", "forward", "value"), ("erf", "error", "forward", "value"),
                                ("erfc", "complementary_error", "forward", "value"),
                                ("erf_inv", "inverse_error", "forward", "value"),
                                ("erfc_inv", "inverse_complementary_error", "forward", "value"))]
SOURCES += [(fn, "special", "log_beta_func.forward", m, lambda r: [r["a"]], lambda r: r["b"])
            for fn, m in (("lbeta", "value"), ("beta", "exp"))]
SOURCES += [("inv_beta_reg", "special", "incomplete_beta_func.inverse", "inv", lambda r: [r["a"], r["b"]], x_of)]
for ln, m in (("", "value"), ("ln_", "log")):
    SOURCES += [(f"{ln}gammp", "incomplete", "lower_incomplete_gamma_func.forward", m, lambda r: [r["a"]], x_of),
                (f"{ln}gammq", "incomplete", "upper_incomplete_gamma_func.forward", m, lambda r: [r["a"]], x_of),
                (f"{ln}betai", "incomplete", "incomplete_beta_func.forward", m, lambda r: [r["a"], r["b"]], x_of)]


def derived(r, m):
    """(value, s) of a column the file does not hold: the log of a stored value, or B(a, b) from its log. The log of
    a cdf or sf near 1 comes from the other side. With s = Σ|x_i T'_i / T|, the log of T has the scale s itself."""
    if m == "exp":
        t, s = r["value"], r["value_s"]
        if t is None or not LN_MIN < float(t) < LN_MAX:
            return None, None
        return digits(str(Decimal(t).exp())), None if s is None else s * abs(float(t))
    m = m.removeprefix("log")
    t, s = r[m], r[f"{m}_s"]
    if t is None or Decimal(t) == 0:
        return None, None
    v = Decimal(t)
    if m != "pdf" and v > Decimal("0.5"):
        o = r[{"cdf": "sf", "sf": "cdf"}[m]]
        if o is None:
            return None, None
        o = Decimal(o)
        ln = -o - o * o / 2 if o < Decimal("1e-20") else (1 - o).ln()
    else:
        ln = v.ln()
    return digits(str(ln)), None if s is None or ln == 0 else float(Decimal(s) / abs(ln))


def point(fn, r, m, params, x):
    T, r["cond"] = (r[m], r[f"{m}_s"]) if m in r else derived(r, m)
    if T is None or "quantile_below" in r and (not T.isdigit() or tied(r)):
        raise Skip
    ps, xv = params(r), x(r)
    t, k = number(T), 0.0
    if excepted(fn, ps, xv, t):
        raise Skip
    if abs(t) > F64_MAX:
        T = "inf" if t > 0 else "-inf"
    elif t == 0:
        T = "0.0" if "e" in T else T
    elif r["cond"] is not None:
        k = float(abs(t) * Decimal(r["cond"]))
    cap = fn.split(".")[-1].startswith(LOGS) and LN_MIN <= t <= LN_MAX and abs(t) > 1
    return {"fn": fn, "params": [repr(p) for p in ps], "x": repr(xv), "truth": T, "k": repr(k), "cap": cap,
            "regime": r["regime"]}


def sample(fn, sources, n, rng):
    """Up to n points of fn, one from each regime in turn."""
    pools = defaultdict(list)
    for _, _, file, m, params, x in sources:
        df = pl.read_parquet(DATA / f"{file}.parquet")
        for regime, i in zip(df["regime"], range(len(df))):
            pools[regime].append((df, i, m, params, x))
    pools = [pools[r] for r in sorted(pools)]
    for p in pools:
        rng.shuffle(p)
    out = {}
    while pools and len(out) < n:
        for p in pools:
            while p and len(out) < n:
                df, i, m, params, x = p.pop()
                try:
                    q = point(fn, df.row(i, named=True), m, params, x)
                except Skip:
                    continue
                out[*q["params"], q["x"]] = q
                break
        pools = [p for p in pools if p]
    return list(out.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    by_fn = defaultdict(list)
    for s in SOURCES:
        by_fn[s[0]].append(s)
    groups = defaultdict(list)
    with localcontext() as c:
        c.prec = 60
        for fn, sources in by_fn.items():
            groups[sources[0][1]] += sample(fn, sources, a.rows, random.Random(f"{a.seed} {fn}"))
    a.out.mkdir(parents=True, exist_ok=True)
    for g, points in groups.items():
        (a.out / f"accuracy_{g}.json").write_text("[\n" + ",\n".join(map(json.dumps, points)) + "\n]\n")
        print(f"accuracy_{g}.json: {len(points)} points of {len({p['fn'] for p in points})} functions")


if __name__ == "__main__":
    main()
