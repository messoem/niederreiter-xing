"""Independent interval-count checks, using exact integer coordinates."""
from collections import Counter
import unittest

from niederreiter_xing import FiniteField, NiederreiterXingNet, RationalFunctionField, hermitian_net


def profiles(s, total):
    if s == 1:
        yield (total,)
    else:
        for depth in range(total + 1):
            for tail in profiles(s - 1, total - depth):
                yield (depth,) + tail


def uniform(net, points, strength):
    for depths in profiles(net.s, strength):
        counts = Counter(tuple(x // net.q**(net.m - d) for x, d in zip(point, depths)) for point in points)
        if len(counts) != net.q**strength or set(counts.values()) != {net.q**(net.m - strength)}:
            return False
    return True


class CoreTests(unittest.TestCase):
    def test_size_counts_indices_not_distinct_coordinates(self):
        net = hermitian_net(2, 1, 2)
        points = net.numerators()
        self.assertEqual(net.size, 16)
        self.assertEqual(len(points), 16)
        self.assertEqual(len(set(map(tuple, points))), 4)
        self.assertTrue(uniform(net, points, 1))

    def test_hermitian_exact_t_one(self):
        net = hermitian_net(2, 4, 5)
        points = net.numerators()
        self.assertEqual(len(set(map(tuple, points))), 4**5)
        self.assertTrue(uniform(net, points, 4))
        self.assertFalse(uniform(net, points, 5))

    def test_rational_t_zero(self):
        for q in (2, 3, 5):
            net = NiederreiterXingNet(RationalFunctionField(FiniteField(q)), None, None, list(range(q)), 3)
            self.assertTrue(uniform(net, net.numerators(), 3))

    def test_batch_and_boundaries(self):
        net = hermitian_net(2, 2, 3)
        self.assertEqual(net.points(), [p for batch in net.iter_points(batch_size=7) for p in batch])
        self.assertEqual(net.points(net.size, 0), [])
        for n in (-1, net.size):
            with self.assertRaises(ValueError):
                net.generate_point(n)
        with self.assertRaises(ValueError):
            list(net.iter_points(batch_size=0))

    def test_exact_digit_order(self):
        net = hermitian_net(2, 2, 3, digit_order='givaro')
        for digits, numerators in zip(net.digits(), net.numerators()):
            self.assertEqual([sum(d * net.q**(net.m-i-1) for i, d in enumerate(row)) for row in digits], numerators)


if __name__ == '__main__':
    unittest.main()
