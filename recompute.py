"""Recompute the values in data/ from their stored inputs and compare them.

    python recompute.py [FILE ...] [--rows 50] [--seed 1] [--workers N] [--out DIR]

FILE is a name in data/ without .parquet; all files when none is given. --rows 0 takes every row, which is about 150
CPU hours for the whole folder. --out writes the recomputed rows in the format of data/, each file as it is finished.
A value agrees when it is within 1e-17 of the stored one, relative, and its condition number within 1e-5; a condition
number the file lacks is not compared.
"""
import argparse
import math
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, localcontext
from pathlib import Path

import polars as pl

import distributions  # noqa: F401  (registers its functions)
import null_distributions  # noqa: F401
from engine import compute

DATA = Path(__file__).resolve().parent / "data"


def layout(columns):
    """(inputs, methods) of a file: the inputs come before `regime`, each value column has a condition number."""
    i = columns.index("regime")
    return columns[:i], [c for c in columns[i + 1:] if f"{c}_s" in columns]


def same(a, b):
    if a is None or b is None or a == b:
        return a == b
    if "inf" in a + b or "0.0" in (a, b):
        return False
    # on mantissas, since an exponent can be longer than Decimal takes
    (x, _, i), (y, _, j) = a.partition("e"), b.partition("e")
    d = int(i or 0) - int(j or 0)
    with localcontext() as c:
        c.prec = 50
        return abs(d) < 3 and abs(Decimal(x).scaleb(d) - Decimal(y)) <= Decimal("1e-17") * abs(Decimal(y))


def same_s(new, stored):
    return stored is None or new is not None and math.isclose(new, stored, rel_tol=1e-5, abs_tol=1e-5)


def task(file, i, row):
    inputs, methods = layout(list(row))
    got = compute(file.split(".")[0], methods, inputs, tuple(row[c] for c in inputs))
    new, bad = dict(row), []
    for m, (v, s) in got.items():
        new[m] = v
        if f"{m}_s" in row:
            new[f"{m}_s"] = s
        if not same(v, row[m]) or f"{m}_s" in row and not same_s(s, row[f"{m}_s"]):
            bad.append((m, {c: row[c] for c in inputs}, (v, s), (row[m], row.get(f"{m}_s"))))
    return file, i, new, len(got), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out and a.out.resolve() == DATA.resolve():
        ap.error("--out would overwrite data/ with the recomputed rows")
    frames = {f: pl.read_parquet(DATA / f"{f}.parquet") for f in a.files or sorted(p.stem for p in DATA.glob("*.parquet"))}
    jobs = []
    for f, df in frames.items():
        ids = range(len(df))
        if a.rows and a.rows < len(df):
            ids = sorted(random.Random(f"{a.seed} {f}").sample(ids, a.rows))
        jobs += [(f, i, df.row(i, named=True)) for i in ids]
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    left, done, values, wrong = Counter(f for f, *_ in jobs), defaultdict(dict), 0, 0
    with ProcessPoolExecutor(a.workers) as pool:
        try:
            for future in as_completed([pool.submit(task, *j) for j in jobs]):
                f, i, new, n, bad = future.result()
                values, wrong, left[f] = values + n, wrong + len(bad), left[f] - 1
                for m, x, got, stored in bad:
                    print(f"{f} {m} {x}\n    got    {got}\n    stored {stored}")
                if a.out:
                    done[f][i] = new
                    if not left[f]:
                        rows = done.pop(f)
                        pl.DataFrame([rows[i] for i in sorted(rows)], schema=frames[f].schema).write_parquet(a.out / f"{f}.parquet")
        except BaseException:   # otherwise the pool first works through every row still in the queue
            pool.shutdown(cancel_futures=True)
            raise
    print(f"{values} values in {len(jobs)} rows of {len(frames)} files: {wrong} differ")
    sys.exit(wrong > 0)


if __name__ == "__main__":
    main()
