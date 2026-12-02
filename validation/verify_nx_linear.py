"""Cross-check exact digital digits, RREF and arithmetic on CPU tensor backends."""

from functools import reduce
from itertools import product
from random import Random
import unittest

from niederreiter_xing.field_net_extension import FiniteField
from niederreiter_xing.nx_linear import get_ops


def _span(rows, field):
    width = len(rows[0])
    return {tuple(reduce(field.add, (field.mul(a, row[j]) for a, row in zip(c, rows)), 0)
                  for j in range(width)) for c in product(range(field.q), repeat=len(rows))}


class ExactLinearTests(unittest.TestCase):
    def test_python_row_space(self):
        ops = get_ops("python")
        for p, degree in ((2, 1), (3, 1), (2, 2)):
            f = FiniteField(p, degree=degree)
            rng = Random(f.q)
            for _ in range(10):
                a = [[rng.randrange(f.q) for _ in range(5)] for _ in range(3)]
                reduced, pivots = ops.rref(a, f, 5)
                self.assertEqual(_span(a, f), _span(reduced, f))
                self.assertEqual(pivots, tuple(sorted(set(pivots))))
                for i, j in enumerate(pivots):
                    self.assertEqual([row[j] for row in reduced], [int(i == k) for k in range(len(a))])
                    self.assertFalse(any(reduced[i][:j]))
                self.assertFalse(any(any(row) for row in reduced[len(pivots):]))

    def _cross_check(self, backend):
        try:
            ops = get_ops(backend, device="cpu")
        except ModuleNotFoundError as e:
            self.skipTest(str(e))
        ref = get_ops("python")
        rng = Random(344)
        for p, n in ((2, 1), (3, 2), (2, 8), (2, 63), (3, 4), (31, 5), (29, 7),
                     (2**61-1, 1), (2**31-1, 2), (2**63-25, 1)):
            with self.subTest(p=p, degree=n):
                f = FiniteField(p, degree=n)
                ar = ops.over(f)
                u = [rng.randrange(f.q) for _ in range(9)] + [0, f.q-1]
                v = [rng.randrange(1, f.q) for _ in range(9)] + [1, f.q-1]
                x, y = ar.array(u), ar.array(v)
                for name in ("add", "sub", "mul"):
                    expected = [getattr(f, name)(a, b) for a, b in zip(u, v)]
                    self.assertEqual(getattr(ar, name)(x, y).tolist(), expected)
                self.assertEqual(ar.neg(x).tolist(), list(map(f.neg, u)))
                self.assertEqual(ar.inv(y).tolist(), list(map(f.inv, v)))
                self.assertEqual(ar.sum(x, 0).item(), reduce(f.add, u, 0))
                self.assertEqual(ops.hadamard(u, v, f), ref.hadamard(u, v, f))
                matrices = [[[rng.randrange(f.q) for _ in range(3)] for _ in range(3)] for _ in range(2)]
                digits = [[rng.randrange(f.q) for _ in range(3)] for _ in range(6)]
                expected = ref.digit_batch(matrices, digits, f)
                self.assertEqual(ops.digit_batch(ar.array(matrices), ar.array(digits), f).tolist(), expected)
                rows = [matrices[0][0], [0]*3, matrices[0][1], matrices[0][0]]
                self.assertEqual(ops.rref(rows, f, 3), ref.rref(rows, f, 3))
                self.assertEqual(ops.rref([], f, 0), ([], ()))
                self.assertEqual(ops.rref([[], []], f, 0), ([[], []], ()))
                self.assertEqual(tuple(ops.digit_batch(matrices, [], f).shape), (0, 2, 3))
        with self.assertRaises(OverflowError):
            ops.over(FiniteField(2, degree=64))
        f = FiniteField(3)
        with self.assertRaises(TypeError):
            ops.rref([[1.25]], f, 1)
        with self.assertRaises(ValueError):
            ops.hadamard([f.q], [0], f)

    def test_torch(self):
        self._cross_check("torch")

    def test_jax(self):
        self._cross_check("jax")


if __name__ == "__main__":
    unittest.main()
