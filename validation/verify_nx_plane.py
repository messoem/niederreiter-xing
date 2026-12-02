"""Verify exact plane-curve NX construction. Run with --help for tensor checks."""

import argparse
from itertools import combinations_with_replacement
from math import comb

from niederreiter_xing.field_net_extension import FiniteField
from niederreiter_xing.nx_hermitian import hermitian_matrices, hermitian_places
from niederreiter_xing.nx_linear import get_ops
from niederreiter_xing.nx_plane import plane_matrices
from niederreiter_xing.nx_plane_ring import PlaneRing


def _row_space(rows, field, width, ops):
    basis, pivots = ops.rref(rows, field, width)
    return basis[:len(pivots)]


def _prefix_spaces(left, right, field, ops):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        m = len(a)
        assert len(b) == m
        for j in range(1, m + 1):
            assert _row_space(a[:j], field, m, ops) == _row_space(b[:j], field, m, ops)
    return len(left) * len(left[0])


def _net_property(matrices, field, t, ops):
    m = len(matrices[0])
    strength = m - t
    profiles = 0
    for selected in combinations_with_replacement(range(len(matrices)), strength):
        rows = [row for i, block in enumerate(matrices) for row in block[:selected.count(i)]]
        assert len(ops.rref(rows, field, m)[1]) == strength
        profiles += 1
    return profiles


def _conic(m, places, ops):
    field = FiniteField(5)
    # [u²:u:1] parametrizes XZ=Y². At u=0, the chosen local parameter is Y=u.
    poles = [(a*a % 5, a, 1) for a in places]
    matrices, orders = plane_matrices(
        field, {(1, 0, 1): 1, (0, 2, 0): 4}, (1, 0, 0), (0, 0, 1), poles, m, ops)
    assert orders == list(range(1, m + 1))
    # Independent reference, the ordinary Taylor coefficients of (u-a)**(-j).
    analytic = [
        [[(-1)**j * comb(j+n-1, n) * pow(a, -j-n, 5) % 5 for n in orders]
         for j in range(1, m + 1)] for a in places]
    scalar = get_ops("python")
    flags = _prefix_spaces(matrices, analytic, field, scalar)
    profiles = _net_property(matrices, field, 0, scalar)
    print(f"GF(5) conic: {flags} rational row spaces, {profiles} strength-{m} profiles")
    return matrices, orders


def _hermitian_data(r):
    field = FiniteField(r, degree=2)
    equation = {(0, r, 1): 1, (0, 1, r): 1, (r+1, 0, 0): field.neg(1)}
    poles = [p for p in hermitian_places(field, r) if p is not None and p != (0, 0)]
    return field, equation, poles


def _hermitian_flags(r, m, ops, sample=None):
    field, equation, poles = _hermitian_data(r)
    poles = poles[:sample]
    matrices, orders = plane_matrices(field, equation, (0, 1, 0), (0, 0, 1),
                                      [(*p, 1) for p in poles], m, ops)
    reference, reference_orders = hermitian_matrices(field, r, (0, 0), poles, m)
    assert orders == reference_orders
    flags = _prefix_spaces(matrices, reference, field, get_ops("python"))
    print(f"GF({field.q}) degree {r+1}: {flags} prefix spaces match the Hermitian formula")
    return matrices, orders


def _two_markings(r, m, ops):
    field, equation, poles = _hermitian_data(r)
    infinity, origin = (0, 1, 0), (0, 0, 1)
    # Use 25 coordinate places for the quartic; keep every one on the cubic.
    poles = [(*p, 1) for p in poles[:25]]
    for base, expansion in ((infinity, origin), (origin, infinity)):
        mats, orders = plane_matrices(field, equation, base, expansion, poles, m, ops)
        reduced, new_orders = plane_matrices(field, equation, base, expansion, poles, m-1, ops)
        assert reduced == [[row[:-1] for row in block[:-1]] for block in mats]
        assert new_orders == orders[:-1]
        t = r*(r-1)//2
        profiles = _net_property(mats, field, t, ops)
        print(f"GF({field.q}) degree {r+1}, Q={expansion}: {profiles} strength-{m-t} profiles and nesting")


def _geometric_singularity(ops):
    field = FiniteField(3)
    # The line Z=0 meets the conic X²+Y²+Z²=0 only after a quadratic extension.
    equation = {(2, 0, 1): 1, (0, 2, 1): 1, (0, 0, 3): 1}
    ring = PlaneRing(field, equation)
    base, expansion, pole = [ring.point(p) for p in ((1, 0, 0), (0, 1, 0), (1, 1, 0))]
    try:
        plane_matrices(field, equation, base, expansion, [pole], 3, ops)
    except ValueError as exc:
        assert "algebraic closure" in str(exc)
    else:
        raise AssertionError("geometric singularities outside the rational places were accepted")
    print("Nonrational geometric singularity detected over GF(3)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("python", "torch", "jax"), default="python",
                        help="full Python checks, or a smaller tensor parity run")
    parser.add_argument("--device", default="cpu", help="tensor device, e.g. cpu, cuda, mps")
    args = parser.parse_args()
    ops = get_ops(args.backend, args.device)
    _geometric_singularity(ops)
    if args.backend == "python":
        _conic(5, range(1, 5), ops)
        _two_markings(2, 5, ops)
        _two_markings(3, 6, ops)
        _hermitian_flags(2, 9, ops)
        _hermitian_flags(3, 12, ops)
    else:
        python = get_ops("python")
        assert _conic(3, [1, 2], ops) == _conic(3, [1, 2], python)
        assert _hermitian_flags(2, 3, ops, 2) == _hermitian_flags(2, 3, python, 2)
    print(f"All plane-curve checks passed ({args.backend}, {args.device})")


if __name__ == "__main__":
    main()
