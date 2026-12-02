"""Verify the rational and external Riemann--Roch construction paths."""

import argparse

from niederreiter_xing.field_net_extension import FiniteField
from niederreiter_xing.nx_linear import get_ops
from niederreiter_xing.nx_rational import rational_matrices
from niederreiter_xing.nx_rr import rr_matrices


def _synthetic_jets(precision, field):
    def unit(i):
        return [int(h == i) for h in range(precision)]
    base = [unit(0), unit(2)]
    base[1][3:5] = [1, 2]
    chosen = []
    for leading in (1, 3, 4):
        # Deliberately add the actual L(D) jet, including its nonpivot tail.
        chosen.append([field.add(x, y) for x, y in zip(unit(leading), base[1])])
    return base, chosen


def verify_adaptation(ops):
    field = FiniteField(3)

    def provider(base, expansion, place, j, precision):
        directions, chosen = _synthetic_jets(precision, field)
        return directions + chosen[:j]

    matrices, orders = rr_matrices(field, 1, "B", "Q", ["P"], 3, ops, provider)
    assert orders == [1, 3, 4]
    assert matrices == [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]
    _, raw = _synthetic_jets(6, field)
    assert [raw[0][h] for h in orders] == [1, 1, 2]

    for kind in ("short", "dependent", "non-nested"):
        def malformed(base, expansion, place, j, precision):
            rows = provider(base, expansion, place, j, precision)
            if kind == "short":
                return [r[:-1] for r in rows]
            if j == 1 and kind == "dependent":
                rows[-1] = rows[0]
            if j == 1 and kind == "non-nested":
                rows[1] = [int(h == 2) for h in range(precision)]
            return rows
        try:
            rr_matrices(field, 1, "B", "Q", ["P"], 3, ops, malformed)
        except ValueError:
            continue
        raise AssertionError(f"accepted malformed {kind} provider")


def verify_rational_provider(ops):
    field = FiniteField(2, (1, 1, 1))

    def provider(base, expansion, place, j, precision):
        # At infinity, (x-a)^(-1) = z/(1-az), z=1/x.
        rows = [[1] + [0] * (precision - 1)]
        if j:
            kernel = [0, 1]
            while len(kernel) < precision:
                kernel.append(field.mul(kernel[-1], place))
            for _ in range(j):
                product = []
                for h in range(precision):
                    total = 0
                    for i in range(h + 1):
                        total = field.add(total, field.mul(rows[-1][i], kernel[h-i]))
                    product.append(total)
                rows.append(product)
        return rows

    poles = [0, 1, 2]
    expected = rational_matrices(field, None, poles, 3, None)
    assert rr_matrices(field, 0, 3, None, poles, 3, ops, provider) == expected
    for expansion in (0, 1, None):
        poles = [a for a in (None, 0, 1, 2) if a != expansion]
        assert rational_matrices(field, expansion, poles, 3, ops) == rational_matrices(
            field, expansion, poles, 3, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", choices=("python", "torch", "jax"),
                        default=["python", "torch", "jax"])
    args = parser.parse_args()
    for backend in args.backends:
        ops = get_ops(backend, device=None if backend == "python" else "cpu")
        verify_adaptation(ops)
        verify_rational_provider(ops)
        print(f"{backend}: adapted tails, malformed jets, and rational field passed")


if __name__ == "__main__":
    main()
