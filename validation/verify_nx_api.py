"""Public API regressions for large-index slices, digit alphabets and plane curves."""

import argparse

from niederreiter_xing import (
    FiniteField, NiederreiterXingNet, PlaneCurve, RationalFunctionField, hermitian_net,
)


def values(a):
    return a if isinstance(a, list) else a.tolist()


def rational(field, m, backend, order=None):
    return NiederreiterXingNet(RationalFunctionField(field), None, None, [0, 1], m,
                              backend=backend, digit_order=order)


def cubic(field):
    # Shift x by the actual extension element a to exercise non-prime coefficients.
    a = field.p
    a2 = field.mul(a, a)
    a3 = field.mul(a2, a)
    # (X-aZ)^3 - (X-aZ)Z² + Z³ - Y²Z.
    equation = {(3, 0, 0): 1, (2, 0, 1): field.neg(field.mul(3, a)),
                (1, 0, 2): field.sub(field.mul(3, a2), 1),
                (0, 0, 3): field.sub(field.add(1, a), a3), (0, 2, 1): field.neg(1)}
    places = [(field.add(x, a), y, 1) for x in range(field.p) for y in range(field.p)
              if (y*y - x**3 + x - 1) % field.p == 0]
    return PlaneCurve(field, equation), places


def check(backend):
    for p, degree in ((31, 5), (29, 7)):
        field = FiniteField(p, degree=degree)
        test = rational(field, 3, backend)
        reference = rational(field, 3, "python")
        assert test.matrices == reference.matrices
        for start in (field.q - 1, 2**63 - 2, reference.size - 3):
            assert values(test.digits(start, 3)) == reference.digits(start, 3)
        curve, places = cubic(field)
        args = (curve, (0, 1, 0), places[0], places[1:4], 3)
        a = NiederreiterXingNet(*args, backend=backend)
        b = NiederreiterXingNet(*args, backend="python")
        assert a.matrices == b.matrices and a.n_seq == b.n_seq
        assert values(a.digits(field.q, 3)) == b.digits(field.q, 3)
    binary = FiniteField(2, degree=63)
    a, b = rational(binary, 2, backend), rational(binary, 2, "python")
    for start in (2**63 - 1, 2**63, 2**64 - 2):
        assert values(a.digits(start, 4)) == b.digits(start, 4)
    for r in (2, 3):
        a = hermitian_net(r, 2, 2, backend=backend, digit_order="givaro")
        b = hermitian_net(r, 2, 2, digit_order="givaro")
        assert values(a.numerators()) == b.numerators()
        assert [x for batch in a.iter_points(batch_size=7) for x in values(batch)] == b.points()
        assert values(a.points(start=a.size, count=0)) == []
        for n in (-1, a.size):
            try:
                a.generate_point(n)
            except ValueError:
                continue
            raise AssertionError("out-of-range point index accepted")
    print(f"{backend}: large fields, cubic curves, index boundaries and digit maps passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["python", "torch", "jax"])
    for name in parser.parse_args().backends:
        check(name)
