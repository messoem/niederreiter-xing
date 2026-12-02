"""Finite-field RREF and digital-net digits, using Python, PyTorch, or JAX.

Packed labels are the polynomial-basis integers of field_net_extension.FiniteField.
Tensor arithmetic uses signed int64 and accepts exactly fields with q-1 <= 2**63-1.
Zero rows remain in RREF. Tensor pivot selection transfers one row index per
column; the matrix and all elimination arithmetic stay on the selected device.
"""

from math import isqrt
from operator import index

from .field_net_extension import FiniteField


_I64_MAX = (1 << 63) - 1


def _check_field(field):
    if not isinstance(field, FiniteField):
        raise TypeError("expected a FiniteField")


def _element(value, field):
    value = index(value)
    if not 0 <= value < field.q:
        raise ValueError("element outside the field's label range")
    return value


class _PythonOps:
    name = backend = "python"
    device = None

    def hadamard(self, coefficients, factors, field):
        _check_field(field)
        if len(coefficients) != len(factors):
            raise ValueError("hadamard requires two equally sized vectors")
        return [field.mul(_element(x, field), _element(y, field))
                for x, y in zip(coefficients, factors)]

    def rref(self, rows, field, ncols):
        _check_field(field)
        ncols = index(ncols)
        a = [[_element(v, field) for v in row] for row in rows]
        if ncols < 0 or any(len(row) != ncols for row in a):
            raise ValueError("expected a rectangular matrix with ncols columns")
        pivots = []
        for j in range(ncols):
            h = len(pivots)
            i = next((i for i in range(h, len(a)) if a[i][j]), None)
            if i is None:
                continue
            a[h], a[i] = a[i], a[h]
            factor = field.inv(a[h][j])
            pivot = a[h] = [field.mul(x, factor) for x in a[h]]
            for i, row in enumerate(a):
                if i != h and row[j]:
                    factor = row[j]
                    a[i] = [field.sub(x, field.mul(factor, y)) for x, y in zip(row, pivot)]
            pivots.append(j)
            if len(pivots) == len(a):
                break
        return a, tuple(pivots)

    def digit_batch(self, matrices, input_digits, field):
        _check_field(field)
        if not len(matrices):
            raise ValueError("expected at least one generator matrix")
        m = len(matrices[0])
        if m == 0 or any(len(matrix) != m or any(len(row) != m for row in matrix)
                         for matrix in matrices):
            raise ValueError("expected equally sized nonempty square generator matrices")
        nonzeros = []
        for matrix in matrices:
            for row in matrix:
                values = [_element(c, field) for c in row]
                nonzeros.append([(j, c) for j, c in enumerate(values) if c])
        small = field.q <= 32
        if small:
            addition, multiplication = field._add, field._mul
        output = []
        for row in input_digits:
            if len(row) != m:
                raise ValueError("input digits must have width m")
            x = [_element(v, field) for v in row]
            point = []
            for terms in nonzeros:
                acc = 0
                if small:
                    for j, c in terms:
                        acc = addition[acc][multiplication[c][x[j]]]
                else:
                    for j, c in terms:
                        acc = field.add(acc, field.mul(c, x[j]))
                point.append(acc)
            output.append([point[k:k+m] for k in range(0, len(point), m)])
        return output


class _TensorField:
    """Broadcasting integer array arithmetic. inv requires nonzero inputs."""

    def __init__(self, ops, field):
        self.ops, self.backend, self.field = ops, ops.name, field
        self.xp = ops.xp
        if field.q - 1 > _I64_MAX:
            raise OverflowError("tensor labels must fit in signed int64; use the Python backend")
        self.table = field.q <= 32
        p, n = field.p, field.degree
        if self.table:
            self.add_table = self.array(field._add)
            self.mul_table = self.array(field._mul)
            self.neg_table = self.array(field._neg)
            self.inv_table = self.array([0] + field._inv[1:])
        if not self.table and n > 1 and p != 2:
            self.powers = self.array([p**i for i in range(n)])
            # digits of X**k modulo f for 0 <= k < 2n-1.
            residue = [1] + [0] * (n - 1)
            reduction = []
            for k in range(2*n - 1):
                reduction.append(residue)
                carry = residue[-1]
                residue = [(-carry*field.modulus[0]) % p] + [
                    (residue[i-1] - carry*field.modulus[i]) % p for i in range(1, n)]
            self.reduction = self.array(reduction)
            self.indices = self.array([[max(0, min(n-1, k-i)) for i in range(n)]
                                       for k in range(2*n-1)])
            self.mask = self.array([[int(0 <= k-i < n) for i in range(n)]
                                    for k in range(2*n-1)])
        if not self.table and n > 1 and p == 2:
            self.low_modulus = sum(v << i for i, v in enumerate(field.modulus[:-1]))

    def array(self, values):
        return self.ops.array(values)

    def tolist(self, values):
        return values.tolist()

    def stack(self, arrays, axis=0):
        return self.xp.stack(tuple(arrays), axis=axis)

    def _digits(self, a):
        if not hasattr(a, "ndim"):
            a = self.array(a)
        return (a[..., None] // self.powers) % self.field.p

    def _encode(self, digits):
        # For reduced components all partial sums are <= q-1.
        return (digits * self.powers).sum(axis=-1)

    def _padd(self, a, b):
        p = self.field.p
        if p <= (1 << 62):
            return (a + b) % p
        gap = p - b
        return a - self.xp.where(a >= gap, gap, -b)

    def _pmul(self, a, b):
        p = self.field.p
        if p-1 <= isqrt(_I64_MAX):
            return (a * b) % p
        # Both selected branches of a modular sum stay inside int64, even
        # when p is near 2**63. The number of iterations depends only on p.
        acc = a * 0 + b * 0
        for _ in range(p.bit_length()):
            acc = self._padd(acc, self.xp.where((b & 1) != 0, a, 0))
            b = b >> 1
            a = self._padd(a, a)
        return acc

    def add(self, a, b):
        if self.field.p == 2:
            return a ^ b
        if self.table:
            return self.add_table[a, b]
        if self.field.degree == 1:
            return self._padd(a, b)
        return self._encode((self._digits(a) + self._digits(b)) % self.field.p)

    def neg(self, a):
        if self.field.p == 2:
            return a
        if self.table:
            return self.neg_table[a]
        if self.field.degree == 1:
            return (-a) % self.field.p
        return self._encode((-self._digits(a)) % self.field.p)

    def sub(self, a, b):
        if self.field.p == 2:
            return a ^ b
        if self.table:
            return self.add_table[a, self.neg_table[b]]
        if self.field.degree == 1:
            return (a-b) % self.field.p
        return self._encode((self._digits(a) - self._digits(b)) % self.field.p)

    def _sum_mod(self, a, axis, bound):
        p = self.field.p
        if a.shape[axis]*bound <= _I64_MAX:
            return a.sum(axis=axis) % p
        a = self.xp.moveaxis(a, axis, 0)
        out = self.xp.zeros_like(a[0])
        for v in a:
            out = self._padd(out, v % p)
        return out

    def mul(self, a, b):
        if not hasattr(a, "ndim"):
            a = self.array(a)
        if not hasattr(b, "ndim"):
            b = self.array(b)
        if self.table:
            return self.mul_table[a, b]
        p, n = self.field.p, self.field.degree
        if n == 1:
            return self._pmul(a, b)
        if p == 2:
            out = a * 0 + b * 0
            for _ in range(n):
                out = out ^ self.xp.where((b & 1) != 0, a, 0)
                carry = (a >> (n-1)) != 0
                a = ((a & ((self.field.q-1) >> 1)) << 1) ^ self.xp.where(carry, self.low_modulus, 0)
                b = b >> 1
            return out
        # Form all convolution coefficients at once, then reduce modulo f.
        # n >= 2 implies (p-1)**2 fits int64. Sums have a separate guard.
        x, y = self._digits(a), self._digits(b)
        products = x[..., None, :] * y[..., self.indices] * self.mask
        conv = self._sum_mod(products, -1, (p-1)**2)
        return self._encode(self._sum_mod(conv[..., :, None]*self.reduction, -2, (p-1)**2))

    def inv(self, a):
        if not hasattr(a, "ndim"):
            a = self.array(a)
        if self.table:
            return self.inv_table[a]
        # All entries stay on device during exponentiation.
        exponent = self.field.q - 2
        value = self.xp.ones_like(a)
        while exponent:
            if exponent & 1:
                value = self.mul(value, a)
            exponent >>= 1
            if exponent:
                a = self.mul(a, a)
        return value

    def sum(self, a, axis):
        """Reduce one axis using field addition, including the empty sum."""
        p = self.field.p
        if self.field.degree == 1:
            return self._sum_mod(a, axis, p-1)
        if self.field.p != 2 and not self.table:
            return self._encode(self._sum_mod(self._digits(self.xp.moveaxis(a, axis, 0)), 0, p-1))
        a = self.xp.moveaxis(a, axis, 0)
        if a.shape[0] == 0:
            return self.ops.zeros(a.shape[1:])
        while a.shape[0] > 1:
            half = a.shape[0] // 2
            merged = self.add(a[:half], a[half:2*half])
            a = self.xp.concatenate((merged, a[-1:]), axis=0) if a.shape[0] % 2 else merged
        return a[0]


class _TensorOps:
    def __init__(self, name, device):
        self.name = self.backend = name
        self._arithmetic = None
        if name == "torch":
            import torch
            self.xp = torch
            self.device = torch.device("cpu" if device is None else device)
        else:
            import jax
            import jax.numpy as jnp
            jax.config.update("jax_enable_x64", True)
            self.jax, self.xp = jax, jnp
            if hasattr(device, "platform"):
                self.device = device
            else:
                platform, _, number = str(device or "cpu").partition(":")
                if platform == "cuda":
                    platform = "gpu"
                self.device = jax.devices(platform)[int(number or 0)]

    def array(self, values):
        if self.name == "torch":
            a = self.xp.as_tensor(values, device=self.device)
            if (a.is_floating_point() or a.is_complex()) and a.numel():
                raise TypeError("field labels must be integers")
            return a.to(dtype=self.xp.int64)
        a = self.xp.asarray(values)
        if a.dtype.kind not in "biu" and a.size:
            raise TypeError("field labels must be integers")
        return self.jax.device_put(a.astype(self.xp.int64), self.device)

    def zeros(self, shape):
        if self.name == "torch":
            return self.xp.zeros(shape, dtype=self.xp.int64, device=self.device)
        return self.jax.device_put(self.xp.zeros(shape, dtype=self.xp.int64), self.device)

    def over(self, field):
        _check_field(field)
        if self._arithmetic is None or self._arithmetic.field is not field:
            self._arithmetic = _TensorField(self, field)
        return self._arithmetic

    def _checked(self, values, field):
        a = self.array(values)
        if bool(((a < 0) | (a > field.q-1)).any()):
            raise ValueError("element outside the field's label range")
        return a

    def hadamard(self, coefficients, factors, field):
        ar = self.over(field)
        a, b = self._checked(coefficients, field), self._checked(factors, field)
        if a.ndim != 1 or a.shape != b.shape:
            raise ValueError("hadamard requires two equally sized vectors")
        return ar.mul(a, b).tolist()

    def rref(self, rows, field, ncols):
        ar = self.over(field)
        ncols = index(ncols)
        a = self._checked(rows, field)
        if a.ndim == 1 and a.shape[0] == 0 and ncols >= 0:
            a = a.reshape(0, ncols)
        if a.ndim != 2 or a.shape[1] != ncols:
            raise ValueError("expected a rectangular matrix with ncols columns")
        nrows = a.shape[0]
        if not nrows or not ncols:
            return a.tolist(), ()
        indices = self.array(range(nrows))
        pivots = []
        for j in range(ncols):
            h = len(pivots)
            candidate = self.xp.where((indices >= h) & (a[:, j] != 0), indices, nrows).min()
            i = int(candidate.item())
            if i == nrows:
                continue
            order = self.xp.where(indices == h, i, self.xp.where(indices == i, h, indices))
            a = a[order]
            pivot = ar.mul(a[h], ar.inv(a[h, j]))
            a = self.xp.where((indices == h)[:, None], pivot,
                              ar.sub(a, ar.mul(a[:, j, None], pivot)))
            pivots.append(j)
            if len(pivots) == nrows:
                break
        return a.tolist(), tuple(pivots)

    def digit_batch(self, matrices, input_digits, field):
        ar = self.over(field)
        a, x = self._checked(matrices, field), self._checked(input_digits, field)
        if a.ndim != 3 or not a.shape[0] or not a.shape[1] or a.shape[1] != a.shape[2]:
            raise ValueError("expected equally sized nonempty square generator matrices")
        s, m, _ = a.shape
        if x.ndim == 1 and x.shape[0] == 0:
            x = x.reshape(0, m)
        if x.ndim != 2 or x.shape[1] != m:
            raise ValueError("input digits must have width m")
        if not x.shape[0]:
            return self.zeros((0, s, m))
        expansion = 2*field.degree**2 if field.p != 2 and field.degree > 1 and not ar.table else 1
        chunk = max(1, 2000000 // (s*m*expansion))
        pieces = []
        for start in range(0, x.shape[0], chunk):
            block = x[start:start+chunk]
            out = self.zeros((block.shape[0], s, m))
            for j in range(m):
                out = ar.add(out, ar.mul(block[:, j, None, None], a[:, :, j]))
            pieces.append(out)
        return pieces[0] if len(pieces) == 1 else self.xp.concatenate(tuple(pieces), axis=0)


def get_ops(name, device=None):
    """Choose 'python', 'torch', or 'jax'; tensor backends default to CPU."""
    if name == "python":
        if device is not None and str(device) != "cpu":
            raise ValueError("the Python backend requires CPU")
        return _PythonOps()
    if name in ("torch", "jax"):
        return _TensorOps(name, device)
    raise ValueError("backend must be 'python', 'torch', or 'jax'")
