"""Generate a small Hermitian net without optional dependencies."""
from niederreiter_xing import hermitian_net

net = hermitian_net(r=2, s=4, m=5)
print('Field order:', net.q, 'Number of points:', net.size)
print('First five points:', net.points(count=5))
print('Exact numerators:', net.numerators(count=5))
print('Common denominator:', net.size)
