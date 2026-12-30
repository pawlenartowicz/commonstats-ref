"""The registered functions against SciPy's floats, and the comparison that recompute.py relies on."""
import math

import numpy as np
import polars as pl
import pytest
import scipy.special as sp
import scipy.stats as st

import distributions  # noqa: F401  (registers its functions)
import null_distributions  # noqa: F401
from engine import CONT, FUNCS, compute
from fixtures import excepted, tied
from recompute import DATA, layout, same, same_s

CONTINUOUS = {"normal": (), "log_normal": (0.7,), "inverse_gaussian": (1.3,), "exponential": (), "cauchy": (),
              "gumbel_max": (), "logistic": (), "laplace": (), "weibull": (1.7,), "pareto": (2.5,), "uniform": (),
              "gamma": (2.5,), "chi_squared": (3.0,), "inverse_gamma": (2.5,), "beta": (2.5, 1.5), "f": (3.0, 7.0),
              "student_t": (4.5,), "noncentral_chi_squared": (3.0, 2.0), "noncentral_f": (3.0, 7.0, 2.0),
              "noncentral_t": (4.5, 1.2), "studentized_range": (4.0, 9.0), "kolmogorov": (),
              "kolmogorov_smirnov_one_sided": (9.0,), "kolmogorov_smirnov_two_sided": (9.0,)}
DISCRETE = {"bernoulli": (0.3,), "binomial": (12.0, 0.3), "poisson": (3.5,), "geometric": (0.3,),
            "negative_binomial": (4.5, 0.4), "hypergeometric": (30.0, 12.0, 9.0), "beta_binomial": (12.0, 2.5, 1.5)}


def check(name, xs, methods, want, rel=1e-8):
    names = FUNCS[name].inputs
    got = compute(name, methods, ("q", *names[1:]) if methods[0] in ("quantile", "isf") else names, xs)
    for m in methods:
        assert math.isclose(float(got[m][0]), want[m], rel_tol=rel), (name, m, got[m], want[m])


@pytest.mark.parametrize("name", CONTINUOUS)
def test_continuous(name):
    d, shapes, loc, scale = getattr(st, FUNCS[f"{name}_dist"].scipy), CONTINUOUS[name], 0.25, 2.0
    x = float(d.ppf(0.3, *shapes, loc, scale))
    methods = [m for m in CONT if name != "studentized_range" or m in ("pdf", "cdf", "sf")]
    check(f"{name}_dist", (x, *shapes, loc, scale), methods, {m: getattr(d, m)(x, *shapes, loc, scale) for m in methods})
    check(f"{name}_dist", (0.3, *shapes, loc, scale), ["quantile", "isf"],
          {"quantile": x, "isf": d.isf(0.3, *shapes, loc, scale)})


@pytest.mark.parametrize("name", DISCRETE)
def test_discrete(name):
    d, s = getattr(st, FUNCS[f"{name}_dist"].scipy), DISCRETE[name]
    k = float(d.ppf(0.6, *s))
    check(f"{name}_dist", (0.6, *s), ["quantile"], {"quantile": k})
    k = min(k, FUNCS[f"{name}_dist"].support(*s)[1] - 1.0)
    methods = ["pmf", "logpmf", "cdf", "sf"]
    check(f"{name}_dist", (k, *s), methods, {m: getattr(d, m)(k, *s) for m in methods})


MEAN, COV, AT = [0.5, -0.25], [[2.0, 0.5], [0.5, 1.0]], [1.0, 0.75]
A, B = [1.0, 4.0, 6.0, 7.0], [2.0, 3.0, 5.0, 8.0, 9.0, 10.0]   # U = 8 and lcm(4, 6) · D = 6
# data file, its inputs in order, {method: SciPy's value}
OTHERS = [
    ("log_gamma_func.forward", (3.7,), {"value": sp.gammaln(3.7)}),
    ("gamma_func.forward", (-1.3,), {"value": sp.gamma(-1.3)}),
    ("digamma_func.forward", (3.7,), {"value": sp.digamma(3.7)}),
    ("log_beta_func.forward", (2.5, 1.2), {"value": sp.betaln(2.5, 1.2)}),
    ("error_func.forward", (0.7,), {"value": sp.erf(0.7)}),
    ("complementary_error_func.forward", (0.7,), {"value": sp.erfc(0.7)}),
    ("inverse_error_func.forward", (0.3,), {"value": sp.erfinv(0.3)}),
    ("inverse_complementary_error_func.forward", (0.3,), {"value": sp.erfcinv(0.3)}),
    ("lower_incomplete_gamma_func.forward", (1.5, 2.5), {"value": sp.gammainc(2.5, 1.5), "log": math.log(sp.gammainc(2.5, 1.5))}),
    ("lower_incomplete_gamma_func.inverse", (0.3, 2.5), {"inv": sp.gammaincinv(2.5, 0.3)}),
    ("upper_incomplete_gamma_func.forward", (1.5, 2.5), {"value": sp.gammaincc(2.5, 1.5)}),
    ("upper_incomplete_gamma_func.inverse", (0.3, 2.5), {"inv": sp.gammainccinv(2.5, 0.3)}),
    ("incomplete_beta_func.forward", (0.3, 2.5, 1.2), {"value": sp.betainc(2.5, 1.2, 0.3)}),
    ("incomplete_beta_func.inverse", (0.3, 2.5, 1.2), {"inv": sp.betaincinv(2.5, 1.2, 0.3)}),
    ("complementary_incomplete_beta_func.forward", (0.3, 2.5, 1.2), {"value": sp.betaincc(2.5, 1.2, 0.3)}),
    ("multivariate_normal_dist.d2.forward", (*AT, *MEAN, *np.ravel(COV)), {"pdf": st.multivariate_normal.pdf(AT, MEAN, COV)}),
    ("multivariate_t_dist.d2.forward", (*AT, *MEAN, *np.ravel(COV), 4.5), {"pdf": st.multivariate_t.pdf(AT, MEAN, COV, 4.5)}),
    ("dirichlet_dist.d2.forward", (0.25, 0.75, 2.5, 1.2), {"pdf": st.dirichlet.pdf([0.25, 0.75], [2.5, 1.2])}),
    ("multinomial_dist.d2.forward", (3.0, 4.0, 0.25, 0.75), {"pmf": st.multinomial.pmf([3, 4], 7, [0.25, 0.75])}),
    ("mann_whitney_u_dist.forward", (8.0, 4.0, 6.0), {"cdf": st.mannwhitneyu(A, B, alternative="less", method="exact").pvalue}),
    # SciPy's p-value is P(D ≥ d), the sf one step lower
    ("smirnov_two_sample_dist.forward", (5.0, 4.0, 6.0), {"sf": st.ks_2samp(A, B, method="exact").pvalue}),
]


@pytest.mark.parametrize("file, xs, want", OTHERS, ids=[o[0] for o in OTHERS])
def test_other(file, xs, want):
    inputs, _ = layout(list(pl.read_parquet_schema(DATA / f"{file}.parquet")))
    got = compute(file.split(".")[0], list(want), inputs, tuple(map(float, xs)))
    for m, w in want.items():
        assert math.isclose(float(got[m][0]), w, rel_tol=1e-8), (m, got[m], w)


def test_sampler_leaves_out_ties_and_exceptions():
    assert tied({"q": 0.9, "quantile_below": "9.0000000000000000001e-1"})
    assert not tied({"q": 1e-100, "quantile_below": "0.0"})
    assert excepted("mannwhitney.cdf", [22, 36], 252, 0.01) and not excepted("mannwhitney.cdf", [21, 37], 252, 0.01)
    assert excepted("studentizedrange.pdf", [3.0, 5.0], 10.0, 1e-3) and not excepted("studentizedrange.sf", [3.0, 5.0], 10.0, 1e-3)


def test_a_lost_condition_number_differs():
    assert not same_s(None, 0.0) and same_s(0.0, 0.0) and same_s(None, None)


def test_comparison_sees_the_last_digits():
    assert same("1.0000000000000000000e+0", "9.9999999999999999999e-1")
    assert not same("1.0000000000000000300e+0", "1.0000000000000000000e+0")
    assert not same(None, "1.0000000000000000000e+0") and not same("0.0", "1.0000000000000000000e-300")
