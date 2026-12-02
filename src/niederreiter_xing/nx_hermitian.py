"""Niederreiter--Xing generators on y**r+y=x**(r+1) over GF(r**2).

Field elements use the integer polynomial-basis encoding of FiniteField.
None denotes the unique geometric point at infinity. Affine places are
(x,y) pairs. The pivot positions and representatives are explicit on this curve.
See Maharaj, Matthews & Pirsic, J. Pure Appl. Algebra 195 (2005), 261--280.
"""

from math import comb
from operator import index


def _power(a, exponent, field):
    result = 1
    while exponent:
        if exponent & 1:
            result = field.mul(result, a)
        exponent >>= 1
        if exponent:
            a = field.mul(a, a)
    return result


def _check_order(field, r):
    r = index(r)
    if r < 2 or field.q != r*r:
        raise ValueError("the Hermitian parameter r must satisfy q = r**2")
    return r


def hermitian_places(field, r):
    """Yield O and all r**3 affine rational places; small prefixes stay lazy.

    At each x, the fiber is one lift of its norm plus the trace-zero
    subspace. Build a prime-field basis for that subspace once using the
    images of b -> b**r-b. No table of field elements is constructed.
    """
    r = _check_order(field, r)
    yield None
    p = field.p
    kernel, pivots = [], {}
    trace_one = None
    for j in range(field.degree):
        a = p**j
        conjugate = _power(a, r, field)
        trace = field.add(conjugate, a)
        if trace_one is None and trace:
            trace_one = field.mul(a, field.inv(trace))
        value = field.sub(conjugate, a)
        row = field._digits(value, field.degree)
        for i in range(len(row)):
            digit = row[i]
            if not digit:
                continue
            if i not in pivots:
                inverse = pow(digit, -1, p)
                pivots[i] = [c * inverse % p for c in row]
                kernel.append(value)
                break
            row = [(u - digit*v) % p for u, v in zip(row, pivots[i])]
        if len(kernel) == field.degree // 2 and trace_one is not None:
            break
    if trace_one is None or p**len(kernel) != r:
        raise ArithmeticError("failed to obtain the relative trace kernel")
    for x in range(field.q):
        lift = field.mul(_power(x, r+1, field), trace_one)
        for number in range(r):
            y = lift
            for b in kernel:
                number, c = divmod(number, p)
                if c:
                    y = field.add(y, field.mul(c, b))
            yield x, y


def _place(value, field, r):
    if value is None:
        return None
    x, y = map(index, value)
    if not (0 <= x < field.q and 0 <= y < field.q):
        raise ValueError("place coordinates must be field elements")
    if field.add(_power(y, r, field), y) != _power(x, r+1, field):
        raise ValueError("the supplied place is not on the Hermitian curve")
    return x, y


def _move_base(point, base, field, r):
    if base is None:
        return point
    if point is None:
        return (0, 0)
    x, y = point
    a, b = base
    x = field.sub(x, a)
    tangent = field.sub(field.sub(y, b), field.mul(_power(a, r, field), x))
    if not tangent:
        return None
    inverse = field.inv(tangent)
    return field.mul(x, inverse), inverse


def _product(left, right, field):
    """Product modulo z**precision, with constant terms in position zero."""
    precision = len(left)
    out = [0] * precision
    right_terms = [(j, c) for j, c in enumerate(right) if c]
    for i, a in enumerate(left):
        if a:
            for j, b in right_terms:
                if i+j >= precision:
                    break
                out[i+j] = field.add(out[i+j], field.mul(a, b))
    return out


def _reciprocal(unit, field):
    inverse = field.inv(unit[0])
    out = [inverse] + [0]*(len(unit)-1)
    terms = [(j, c) for j, c in enumerate(unit) if j and c]
    for k in range(1, len(unit)):
        total = 0
        for j, c in terms:
            if j > k:
                break
            total = field.add(total, field.mul(c, out[k-j]))
        out[k] = field.neg(field.mul(inverse, total))
    return out


def normalize_hermitian_places(field, r, expansion_place, places, *, base_place=None):
    """Return the coordinate places in the chart base=O, expansion=(0,0).

    Move an affine base to (0,0) by a Hermitian translation, then swap the
    last two projective coordinates to send it to O. Another translation
    fixes O and moves the expansion place to the affine origin.
    """
    r = _check_order(field, r)
    base = _place(base_place, field, r)
    expansion = _place(expansion_place, field, r)
    coords = [_place(point, field, r) for point in places]
    if not coords or len(set([base, expansion] + coords)) != len(coords)+2:
        raise ValueError("the base, expansion and nonempty coordinate places must be distinct")
    u, v = _move_base(expansion, base, field, r)
    slope = _power(u, r, field)
    normalized = []
    for point in coords:
        x, y = _move_base(point, base, field, r)
        z = field.sub(x, u)
        normalized.append((z, field.sub(field.sub(y, v), field.mul(slope, z))))
    return normalized


def hermitian_orders(r, m):
    """First m orders outside the pivots of L(2g*O) at the affine origin."""
    r, m = index(r), index(m)
    if r < 2 or m < 1:
        raise ValueError("require r >= 2 and m >= 1")
    # The monomials x^i y^j have pole weight ri+(r+1)j at O and
    # distinct orders i+(r+1)j at the origin. Walk their pivot intervals
    # without enumerating all g+1 monomials when only a few orders are used.
    retained, start = [], 0
    for j in range(r-1):
        pivot_start = (r+1)*j
        retained.extend(range(start, min(pivot_start, start + m-len(retained))))
        if len(retained) == m:
            return retained
        last_i = (r*(r-1) - (r+1)*j)//r
        start = pivot_start + last_i + 1
    retained.extend(range(start, start + m-len(retained)))
    return retained


def _projector(r, orders, y, field):
    # Each pivot basis monomial has its next possible coefficient at least
    # r^2-1 places later, beyond 2g. All pivot columns form an identity.
    # Compute only the higher coefficients projecting into retained orders.
    precision = len(y)
    highest = orders[-1] - (r*r-1)
    out = []
    power = [1] + [0]*(precision-1)
    for j in range(1, min(r-2, highest//(r+1)) + 1):
        power = _product(power, y, field)
        last_i = min((r*(r-1) - (r+1)*j)//r, highest-(r+1)*j)
        for i in range(last_i+1):
            tail = [(d, power[n-i]) for d,n in enumerate(orders) if n >= i and power[n-i]]
            if tail:
                out.append((i+(r+1)*j, tail))
    return out


def hermitian_matrices(field, r, expansion_place, places, m, ops=None, *, base_place=None):
    """Return (m-by-m generator matrices as Python lists, retained Taylor orders).

    Use the canonical representative (x-a)^h / T_P^k, with k=ceil(j/(r+1)),
    h=k(r+1)-j. T_P has divisor (r+1)(P-O). At P the numerator vanishes
    to order h and the quotient has pole order j. Its pole order at O is
    at most hr-k(r+1) <= r(r-1)=2g, so it belongs to L(2g*O+j*P).
    The optional ops argument is accepted for compatibility; the symbolic
    pivot positions and canonical representative require no row reduction.
    """
    r, m = _check_order(field, r), index(m)
    coords = normalize_hermitian_places(field, r, expansion_place, places, base_place=base_place)
    orders = hermitian_orders(r, m)
    precision = orders[-1]+1
    y = [0]*precision
    sign, exponent = 1, r+1
    while exponent < precision:
        y[exponent] = sign
        sign = field.neg(sign)
        exponent *= r
    projection = _projector(r, orders, y, field)
    out = []
    for a, b in coords:
        tangent = y.copy()
        tangent[0], tangent[1] = _power(b, r, field), field.neg(_power(a, r, field))
        inverse = _reciprocal(tangent, field)
        inverse_power = [1]+[0]*(precision-1)
        matrix = []
        for j in range(1, m+1):
            h = (-j) % (r+1)
            if h == r:
                inverse_power = _product(inverse_power, inverse, field)
            numerator = [0]*precision
            for d in range(min(h+1, precision)):
                scalar = comb(h, d) % field.p
                if scalar:
                    numerator[d] = field.mul(scalar, _power(field.neg(a), h-d, field))
            raw = _product(numerator, inverse_power, field)
            row = [raw[n] for n in orders]
            for pivot, tail in projection:
                if raw[pivot]:
                    for d, coefficient in tail:
                        row[d] = field.sub(row[d], field.mul(raw[pivot], coefficient))
            matrix.append(row)
        out.append(matrix)
    return out, orders
