"""Verify both Hermitian NX examples, including every point of each backend.

Run with NumPy, CPU PyTorch and x64-enabled CPU JAX in one Python environment:
    JAX_ENABLE_X64=1 python3 verify_niederreiter_xing.py
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from verify_field_net_extension import ReferenceField


class Arithmetic:
    """Tables built only from the independent companion-matrix field oracle."""

    def __init__(self, p, modulus):
        oracle = ReferenceField(p, modulus)
        q = oracle.q
        self.add = [[oracle.add(a, b) for b in range(q)] for a in range(q)]
        self.mul = [[oracle.multiply(a, b) for b in range(q)] for a in range(q)]
        self.neg = [row.index(0) for row in self.add]
        self.inv = [None] + [row.index(1) for row in self.mul[1:]]

    def rank(self, rows):
        basis = {}
        for original in rows:
            row = list(original)
            for col, value in enumerate(row):
                if not value:
                    continue
                if col not in basis:
                    basis[col] = [self.mul[self.inv[value]][x] for x in row]
                    break
                multiples = self.mul[self.neg[value]]
                for j in range(col, len(row)):
                    row[j] = self.add[row[j]][multiples[basis[col][j]]]
        return len(basis)


def _rank_profiles(matrices, strength, arithmetic):
    s = len(matrices)
    ranks = Counter()
    first_bad = None
    for axes in combinations_with_replacement(range(s), strength):
        previous, depth, rows = None, 0, []
        for axis in axes:
            depth = depth + 1 if axis == previous else 0
            rows.append(matrices[axis][depth])
            previous = axis
        rank = arithmetic.rank(rows)
        ranks[rank] += 1
        if rank < strength and first_bad is None:
            first_bad = [axes.count(j) for j in range(s)]
    expected = comb(s + strength - 1, strength)
    assert sum(ranks.values()) == expected
    return {"strength": strength, "profiles": expected, "rank_histogram": dict(sorted(ranks.items())),
            "first_deficient_profile": first_bad}


class SplitDigitOracle:
    """All index digits by two short pure-field sums and a NumPy table gather."""

    def __init__(self, matrices, arithmetic):
        add = np.asarray(arithmetic.add, dtype=np.uint8)
        mul = np.asarray(arithmetic.mul, dtype=np.uint8)
        q = len(add)
        matrix = np.asarray(matrices)
        s, m, _ = matrix.shape

        def partial(columns):
            # At stage j the new digit is the most significant index digit.
            # Keeping the old table contiguous fixes the order of every row.
            sums = np.zeros((1, s, m), dtype=np.uint8)
            for j in columns:
                summands = mul[:, matrix[:, :, j]]
                sums = add[sums[None], summands[:, None]].reshape(-1, s, m)
            return sums

        self.low = partial(range(m // 2))
        self.high = partial(range(m // 2, m))
        self.add, self.q = add, q

    def digits(self, start, count):
        high, low = np.divmod(np.arange(start, start + count), len(self.low))
        return self.add[self.low[low], self.high[high]]


def _as_numpy(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _floating_checks(net, oracle, m, s):
    q, total = oracle.q, oracle.q**m
    powers = np.array([q**k for k in reversed(range(m))])
    samples = sorted({0, 1, total - 1} | {q**j + d for j in range(1, m) for d in (-1, 0, 1)})
    for start in samples:
        # Include adjacent indices at carries and the last index of the net.
        count = min(3, total - start)
        nums = oracle.digits(start, count) @ powers
        points = _as_numpy(net.points(start, count, dtype="float64"))
        assert points.shape == (count, s) and points.dtype == np.float64
        assert np.all((points >= 0) & (points < 1))
        # Floats can differ by roundoff. Recover exact grid numerators and
        # additionally bound the coordinate error in double precision.
        np.testing.assert_array_equal(np.rint(points * total).astype(np.int64), nums)
        np.testing.assert_allclose(points, nums.astype(np.float64) / total,
                                   rtol=2e-15, atol=np.finfo(np.float64).eps)
    return samples


def _pivot_counterexample():
    from niederreiter_xing import hermitian_net

    # At (0,0), x=z and y^3+y=z^4 in characteristic three. The four
    # monomials of pole order <=6 at O are 1, x, x^2, y. Compute their jets
    # and the projection modulo their span independently of the generator.
    width = 14
    y = [0] * width
    for k in range(1, width):
        y[k] = (int(k == 4) - (y[k // 3] if k % 3 == 0 else 0)) % 3
    rows = [[int(i == power) for i in range(width)] for power in (0, 1, 2)] + [y]
    pivots = [next(i for i, a in enumerate(row) if a) for row in rows]
    orders = [i for i in range(width) if i not in pivots][:9]

    def projection(jet):
        remainder = jet[:]
        for pivot, row in zip(pivots, rows):
            factor = remainder[pivot]
            remainder = [(a - factor * b) % 3 for a, b in zip(remainder, row)]
        return [remainder[i] for i in orders]

    raw = [y[i] for i in orders]
    assert pivots == [0, 1, 2, 4] and orders[-1] == 12
    assert raw[-1] == 2 and projection(y) == [0] * 9
    # For the first coordinate place (0,b), b^3=-b and b!=0. At j=4
    # its normalized numerator is 1, so f=1/(y-b). Its raw z^12
    # coefficient is 1/b^2-1/b^4=1, while subtracting its z^4
    # coefficient times y gives -1/b^4=2 in the prime subfield.
    coefficients = {}
    for backend in ("python", "torch", "jax"):
        gen = hermitian_net(3, 1, 9, backend=backend)
        assert gen.places_S[0][0] == 0 and gen.places_S[0][1] != 0 and gen.n_seq == orders
        coefficients[backend] = int(gen.matrices[0][3][-1])
        assert coefficients[backend] == 2, f"unreduced pivot direction for {backend}"
    return {"r": 3, "m": 9, "P": [0, 0], "pivots": pivots, "orders": orders,
            "function": "y in L(6O), y^3+y=x^4", "raw_deletion": raw,
            "quotient_projection": projection(y), "coordinate": "first affine place after (0,0)",
            "generator_row": 4, "raw_degree_12_coefficient": 1,
            "actual_reduced_degree_12_coefficients": coefficients}


def verify_case(r, s, m, batch_size):
    from niederreiter_xing import hermitian_net

    q, g = r*r, r*(r - 1)//2
    nets, times = {}, {}
    for backend in ("python", "torch", "jax"):
        start = perf_counter()
        nets[backend] = hermitian_net(r, s, m, backend=backend)
        times[backend] = {"construction_seconds": perf_counter() - start, "digits_seconds": 0.0,
                          "device": str(getattr(nets[backend].ops, "device", "host"))}
    net = nets["python"]
    matrices = net.matrices
    assert np.asarray(matrices).shape == (s, m, m)
    for other in nets.values():
        np.testing.assert_array_equal(other.matrices, matrices)
        assert list(other.n_seq) == list(net.n_seq) and tuple(other.places_S) == tuple(net.places_S)
    arithmetic = Arithmetic(r, tuple(net.field.modulus))
    expected_orders = [2, 3, 4, 5, 6] if r == 2 else [3, 5, 6, 7, 8, 9]
    assert list(net.n_seq) == expected_orders
    levels = []
    for strength in range(m-g, m+1):
        level = _rank_profiles(matrices, strength, arithmetic)
        levels.append(level)
        if level["first_deficient_profile"] is not None:
            break
    assert levels[0]["first_deficient_profile"] is None, "Hermitian genus bound failed"
    last = levels[-1]
    maximum_strength = last["strength"] - int(last["first_deficient_profile"] is not None)
    rank = arithmetic.rank(row for matrix in matrices for row in matrix)
    assert rank == m, f"only {q**rank} distinct points out of {q**m} indices"

    oracle = SplitDigitOracle(matrices, arithmetic)
    for j in range(m):
        for value in range(1, q):
            column = [[arithmetic.mul[value][row[j]] for row in matrix] for matrix in matrices]
            np.testing.assert_array_equal(oracle.digits(value * q**j, 1)[0], column)
    total = q**m
    checksum = sha256()
    for start in range(0, total, batch_size):
        count = min(batch_size, total - start)
        expected = oracle.digits(start, count)
        checksum.update(expected.tobytes(order="C"))
        for backend, generator in nets.items():
            before = perf_counter()
            actual = _as_numpy(generator.digits(start, count))
            times[backend]["digits_seconds"] += perf_counter() - before
            assert actual.dtype.kind in "iu" and actual.shape == (count, s, m)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{backend}, first index {start}")
    for backend, generator in nets.items():
        samples = _floating_checks(generator, oracle, m, s)
        times[backend]["indices_digits_compared"] = total
        times[backend]["float64_sample_starts"] = samples

    return {"r": r, "q": q, "s": s, "m": m, "genus": g,
            "modulus_ascending": list(net.field.modulus), "retained_orders": list(net.n_seq),
            "coordinate_places": list(net.places_S), "exact_t": m - maximum_strength,
            "rank_of_stacked_rows": rank, "distinct_grid_points": q**rank,
            "profile_checks": levels, "matrix_sha256_uint8_C": sha256(
                np.asarray(matrices, dtype=np.uint8).tobytes(order="C")).hexdigest(),
            "digits_sha256_uint8_C": checksum.hexdigest(), "backends": times}


def main():
    import jax
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "comparison_results" / "nx_verification.json")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    jax.config.update("jax_enable_x64", True)
    report = {"batch_size": args.batch_size, "numpy": str(np.__version__),
              "torch": str(torch.__version__), "jax": str(jax.__version__),
              "pivot_counterexample": _pivot_counterexample(), "cases": []}
    for r, s, m in ((2, 4, 5), (3, 25, 6)):
        case = verify_case(r, s, m, args.batch_size)
        report["cases"].append(case)
        print(f"GF({r*r}), s={s}, m={m}, exact t={case['exact_t']}, "
              f"distinct points={case['distinct_grid_points']}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
