# commonstats-ref

Reference values for the accuracy tests of [commonstats](https://github.com/pawlenartowicz/commonstats), and the code that computes them. There are 2,022,519 values of 49 functions. Each is certified with Arb ball arithmetic to a relative error of at most 5e-18 and stored with 20 significant digits.

The functions are those commonstats has, and 12 it could add: beta-binomial, Dirichlet, multinomial, multivariate t, Gumbel, inverse gamma, Laplace, logistic, Pareto, and the noncentral chi-squared, F and t distributions.

## Use

With Python 3.14:

```sh
uv venv --python 3.14
uv pip install -r requirements.txt

.venv/bin/python fixtures.py OUT                      # a sample of data/, as commonstats' accuracy_*.json
.venv/bin/python recompute.py gamma_dist.forward      # compute 50 rows again and compare them with data/
.venv/bin/python -m pytest                            # the functions against SciPy
```

`fixtures.py` takes up to `--rows` points per function (2000), spread over the regimes, with a fixed `--seed`. It leaves out the regions that commonstats documents as accuracy exceptions. To test commonstats on them, write them to its `tests/fixtures/` and run `cargo test --release --features dist,bit-parity --test accuracy`.

`recompute.py` without a file name takes 50 rows of every file, and `--rows 0` takes all rows. All rows of all files take about 150 CPU hours, most of it for the Studentized range and the noncentral distributions; single rows of these can take minutes. `--out DIR` writes the recomputed rows in the format of `data/`, each file as soon as it is finished.

## Data

`data/` has one Parquet file per function and direction. `<function>.forward.parquet` holds values at a point, `<function>.inverse.parquet` holds quantiles. A multivariate file has its dimension in the name (`.d5.`).

| Column | Content |
|---|---|
| before `regime` | the inputs, as exact f64 values |
| `regime` | how the input was chosen: a target tail probability (`lower 1e-10`), a quantile level (`q 0.05`), an end of the support (`end`), a published test table (`ibeta_large_data`), ... |
| `<method>` | the value as text with 20 significant digits, `0.0`, `inf` or `-inf`; empty where no value could be certified |
| `<method>_s` | the relative condition number, the sum of \|x · f'(x) / f\| over the real-valued inputs; whole-number shape parameters count as exact; empty where it is not known |
| `quantile_below` | for a discrete quantile k, the cdf at k − 1 |

A continuous inverse (`quantile`, `isf`, `inv`) is stored as `0.0` where its absolute value is below 2^-16495 (about 3e-4966), and as `inf` or `-inf` where it is above 2^16384 (about 1.2e4932). Values at a point are not cut this way.

Methods and parameters are those of `scipy.stats`: `x`, shapes, `loc`, `scale` for a continuous distribution and `k`, shapes for a discrete one, with `sf` = P(X > x) and `isf` its inverse. The special functions `log_gamma_func` (log|Γ(x)|), `gamma_func`, `digamma_func`, `log_beta_func` (log B(a, b)), `error_func` and `complementary_error_func` are those of `scipy.special`, with inputs `x` or `a`, `b` and the result in `value`. So are `inverse_error_func` and `inverse_complementary_error_func`, with input `p`, stored as `.forward`. The others:

- `mann_whitney_u_dist`: U for samples of sizes `n1` and `n2` without ties.
- `smirnov_two_sample_dist`: `k` = lcm(n1, n2) · D, with D the two-sample Kolmogorov–Smirnov statistic.
- `lower_incomplete_gamma_func`, `upper_incomplete_gamma_func`, `incomplete_beta_func`, `complementary_incomplete_beta_func`: the regularized functions (`value`), their logs (`log`) and their inverses in `x` (`inv`).

## Code

- `engine.py`: precision doubling, root searches, condition numbers.
- `incomplete.py`: normal tail, incomplete gamma, incomplete beta.
- `distributions.py`: distributions and special functions.
- `null_distributions.py`: Studentized range, Kolmogorov–Smirnov, Mann–Whitney, Smirnov.
- `recompute.py`, `fixtures.py`: the two commands above.

## Licence

Code: GPL-3.0-or-later (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA`). The inputs of the regimes whose names end in `_data`, and of `ibeta_asym`, come from the test tables of Boost.Math, under the Boost Software License (`LICENSE-BOOST`).

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
