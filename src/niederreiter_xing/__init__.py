"""Exact Niederreiter--Xing digital nets with Python, PyTorch and JAX backends.

Digits label polynomial-basis elements unless an explicit bijection is given.
Generators use low-to-high input digits and high-to-low output digits.
See NIEDERREITER_XING.md for constructions, conventions and validation.
"""

from dataclasses import dataclass
from itertools import islice
from math import nextafter
from operator import index

from .field_net_extension import FiniteField
from .nx_hermitian import hermitian_matrices, hermitian_places
from .nx_rational import rational_matrices


@dataclass(frozen=True)
class HermitianCurve:
    field: FiniteField
    r: int

    @property
    def genus(self):
        return self.r * (self.r - 1) // 2


@dataclass(frozen=True)
class RationalFunctionField:
    field: FiniteField
    genus = 0


@dataclass(frozen=True)
class PlaneCurve:
    """A smooth projective curve given by a homogeneous ternary polynomial."""
    field: FiniteField
    polynomial: dict

    @property
    def genus(self):
        degree = max(sum(exps) for exps, c in self.polynomial.items() if c)
        return (degree - 1) * (degree - 2) // 2


@dataclass(frozen=True)
class RiemannRochField:
    """A global function field supplying exact local jets of divisor-space bases."""
    field: FiniteField
    genus: int
    basis_jets: object


def _digit_map(field, order):
    if order is None or (isinstance(order, str) and order == "polynomial"):
        return None, None
    if isinstance(order, str):
        if order != "givaro" or (field.p, field.modulus) not in (
                (2, (1, 1, 1)), (3, (2, 2, 1))):
            raise ValueError("the givaro preset covers the two documented archive fields; otherwise pass an explicit digit order")
        values = [0]
        a = 1
        for _ in range(field.q - 1):
            a = field.mul(a, field.p)
            values.append(a)
    else:
        values = list(map(index, order))
    if (len(values) != field.q or values[0] != 0 or len(set(values)) != field.q
            or min(values) < 0 or max(values) >= field.q):
        raise ValueError("digit_order must be a permutation of the field labels fixing zero")
    inverse = [0] * len(values)
    for i, element in enumerate(values):
        inverse[element] = i
    return values, inverse


class NiederreiterXingNet:
    """Construct m by m matrices for ordered rational places of a function field."""

    def __init__(self, F, P_base, P_inf, places_S, m, *, backend="python", device=None, digit_order=None):
        from .nx_linear import get_ops

        self.F, self.field = F, F.field
        self.K = self.field
        self.P_base, self.P_inf = P_base, P_inf
        self.places = self.places_S = tuple(places_S)
        self.s, self.m, self.q = len(self.places), index(m), self.field.q
        if self.m < 1 or self.s < 1:
            raise ValueError("m and the number of coordinate places must be positive")
        self.g = F.genus
        self.size = self.q ** self.m
        self.backend = backend
        self.ops = get_ops(backend, device=device)
        self._forward, self._reverse = _digit_map(self.field, digit_order)
        if isinstance(F, HermitianCurve):
            builder = hermitian_matrices
            if backend != "python":
                from .nx_hermitian_tensor import hermitian_matrices_tensor as builder
            mats, seq = builder(self.field, F.r, P_inf, self.places, self.m, self.ops, base_place=P_base)
        elif isinstance(F, RationalFunctionField):
            # For genus zero D=0: a base place has no role in this construction.
            mats, seq = rational_matrices(self.field, P_inf, self.places, self.m, self.ops)
        elif isinstance(F, PlaneCurve):
            from .nx_plane import plane_matrices
            mats, seq = plane_matrices(self.field, F.polynomial, P_base, P_inf, self.places, self.m, self.ops)
        elif isinstance(F, RiemannRochField):
            from .nx_rr import rr_matrices
            mats, seq = rr_matrices(self.field, self.g, P_base, P_inf, self.places, self.m, self.ops, F.basis_jets)
        else:
            raise TypeError("expected HermitianCurve, RationalFunctionField, PlaneCurve or RiemannRochField")
        self.n_seq = list(seq)
        if backend == "python":
            self.matrices = self._native = mats
        else:
            arithmetic = self.ops.over(self.field)
            self._native = arithmetic.array(mats)
            self.matrices = arithmetic.tolist(self._native)
            if self._forward is not None:
                self._forward = arithmetic.array(self._forward)
                self._reverse = arithmetic.array(self._reverse)

    def _range(self, start, count):
        start = index(start)
        count = self.size - start if count is None else index(count)
        if start < 0 or count < 0 or start + count > self.size:
            raise ValueError("requested point range lies outside [0, q**m)")
        return start, count

    def _index_digits(self, start, count):
        if self.backend == "python":
            result = []
            for n in range(start, start + count):
                row = []
                for _ in range(self.m):
                    n, a = divmod(n, self.q)
                    row.append(self._forward[a] if self._forward is not None else a)
                result.append(row)
            return result
        if self.backend == "torch":
            import torch
            offsets = torch.arange(count, device=self.ops.device, dtype=torch.int64)
            stack = lambda rows: torch.stack(rows, dim=1)
        else:
            import jax
            import jax.numpy as jnp
            offsets = jax.device_put(jnp.arange(count, dtype=jnp.int64), self.ops.device)
            stack = lambda rows: jnp.stack(rows, axis=1)
        if self.q < 2**63 and start + count <= 2**63:
            numbers = offsets + start if count else offsets
            rows = []
            for _ in range(self.m):
                digit = numbers % self.q
                rows.append(self._forward[digit] if self._forward is not None else digit)
                numbers = numbers // self.q
            return stack(rows)
        # Keep start in host big integers. Even a small batch may start well
        # beyond 2**63. Split each digit without overflowing a signed tensor.
        rows = []
        for _ in range(self.m):
            start, digit = divmod(start, self.q)
            tail = offsets if self.q == 2**63 else offsets % self.q
            if self.q == 2**63 and digit == 0:
                rows.append(tail)
                offsets = offsets * 0
                continue
            carry = tail >= self.q - digit
            carry = carry.to(tail.dtype) if self.backend == "torch" else carry.astype(tail.dtype)
            value = tail - carry * (self.q - digit) + (1 - carry) * digit
            rows.append(self._forward[value] if self._forward is not None else value)
            offsets = carry if self.q == 2**63 else offsets // self.q + carry
        return stack(rows)

    def digits(self, start=0, count=None):
        """Return exact output digits [count,s,m] in the selected backend."""
        start, count = self._range(start, count)
        if self.backend == "python" and not count:
            return []
        rows = self.ops.digit_batch(self._native, self._index_digits(start, count), self.field)
        if self._reverse is None:
            return rows
        if self.backend != "python":
            return self._reverse[rows]
        return [[[self._reverse[v] for v in column] for column in point] for point in rows]

    def _numerators(self, digits):
        if self.backend == "python":
            result = []
            for point in digits:
                coords = []
                for row in point:
                    value = 0
                    for a in row:
                        value = value * self.q + a
                    coords.append(value)
                result.append(coords)
            return result
        if self.size - 1 > 2**63 - 1:
            raise OverflowError("exact grid numerators exceed signed int64; use digits() or the Python backend")
        out = digits[..., 0]
        for j in range(1, self.m):
            out = out * self.q + digits[..., j]
        return out

    def numerators(self, start=0, count=None):
        """Return exact integer coordinates on the grid with denominator q**m."""
        return self._numerators(self.digits(start, count))

    def points(self, start=0, count=None, *, dtype="float64"):
        """Convert to floating coordinates in [0,1); exact digits are available separately."""
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")
        digits = self.digits(start, count)
        if self.backend == "python":
            out = [[n / self.size for n in point] for point in self._numerators(digits)]
            if dtype == "float32":
                from struct import pack, unpack
                return [[min(unpack("f", pack("f", x))[0], 1 - 2**-24) for x in point] for point in out]
            return [[min(x, nextafter(1.0, 0.0)) for x in point] for point in out]
        if self.backend == "torch":
            import torch
            convert = lambda a: a.to(getattr(torch, dtype))
        else:
            convert = lambda a: a.astype(dtype)
        if self.size - 1 <= 2**63 - 1:
            result = convert(self._numerators(digits)) / float(self.size)
        else:
            result = convert(digits[..., -1]) / float(self.q)
            for j in range(self.m - 2, -1, -1):
                result = (result + convert(digits[..., j])) / float(self.q)
        upper = 1.0 - 2.0 ** (-24 if dtype == "float32" else -53)
        return result.clip(0, upper)

    def generate_point(self, n):
        """One point at index n, using the active backend."""
        return self.points(n, 1)[0]

    def iter_points(self, start=0, count=None, *, batch_size=4096, dtype="float64"):
        """Yield contiguous batches without materializing the full net."""
        start, count = self._range(start, count)
        batch_size = index(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        for offset in range(0, count, batch_size):
            yield self.points(start + offset, min(batch_size, count - offset), dtype=dtype)


def hermitian_net(r, s, m, *, backend="python", device=None, field=None, modulus=None,
                  base_place=None, expansion_place=(0, 0), places=None, digit_order=None):
    """Use y**r+y=x**(r+1) over GF(r**2), with r a prime power."""
    r, s = index(r), index(s)
    if r < 2 or not 1 <= s <= r**3 - 1:
        raise ValueError("need a prime power r >= 2 and 1 <= s <= r**3-1")
    if field is not None and modulus is not None:
        raise ValueError("supply either a field or its defining modulus")
    if field is None:
        from math import isqrt
        from .field_net_extension import _is_prime
        p = r if _is_prime(r) else next((d for d in range(2, isqrt(r)+1) if r%d == 0), r)
        power, n = r, 0
        while power % p == 0:
            power //= p
            n += 1
        if power != 1:
            raise ValueError("r must be a prime power")
        if modulus is None and r in (2, 3):
            modulus = (1, 1, 1) if r == 2 else (2, 2, 1)
        field = FiniteField(p, modulus, degree=2*n)
    if field.q != r*r:
        raise ValueError("constant field must have order r**2")
    if places is None:
        excluded = (None if base_place is None else tuple(base_place),
                    None if expansion_place is None else tuple(expansion_place))
        places = tuple(islice((p for p in hermitian_places(field,r) if p not in excluded), s))
    else:
        places = tuple(places)
    if len(places) != s:
        raise ValueError("incorrect number of coordinate places")
    return NiederreiterXingNet(HermitianCurve(field,r),base_place,expansion_place,places,m,
                              backend=backend,device=device,digit_order=digit_order)


def run_example():
    net = hermitian_net(2, 4, 5)
    for n, point in enumerate(net.points(0, 5)):
        print(n, point)


def plot_discrepancy_comparison(*, output=None):
    """Render the GF(4), four-dimensional comparison from the archive."""
    from .compare_nx_sobol import plot_comparison
    return plot_comparison(2, output=output)


def plot_high_dim_discrepancy(*, output=None):
    """Render the GF(9), 25-dimensional comparison from the archive."""
    from .compare_nx_sobol import plot_comparison
    return plot_comparison(3, output=output)


if __name__ == "__main__":
    run_example()

__version__ = "0.1.0"
__all__ = ["FiniteField", "HermitianCurve", "RationalFunctionField", "PlaneCurve", "RiemannRochField", "NiederreiterXingNet", "hermitian_net"]
