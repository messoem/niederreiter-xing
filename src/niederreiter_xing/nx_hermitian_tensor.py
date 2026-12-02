"""Native PyTorch/JAX generators on the Hermitian curve y**r+y=x**(r+1).

The last tensor axis holds Taylor coefficients in ascending order. All field
arithmetic on series and all projections run on the selected tensor device.
Only place normalization and degree/index arithmetic use scalar Python.
"""

from operator import index

from .nx_hermitian import _check_order, hermitian_orders, normalize_hermitian_places


def _shift(series, degree, concatenate):
    """Multiply by z**degree modulo the fixed precision of this series."""
    return concatenate((series[..., :degree] * 0, series[..., :-degree]), -1)


def _power(value, exponent, arithmetic):
    result = value * 0 + 1
    while exponent:
        if exponent & 1:
            result = arithmetic.mul(result, value)
        exponent >>= 1
        if exponent:
            value = arithmetic.mul(value, value)
    return result


def _inverse_factors(a_r, inverse_constant, y_terms, precision, arithmetic):
    """Factor (1-u)**-1 into short geometric sums in characteristic p.

    The tangent is c*(1-u), with c=b**r and u(0)=0. Modulo z**precision,
    its normalized inverse is the product over p-powers v of
    1+u**v+...+(u**v)**(p-1). Frobenius keeps every u**v sparse.
    """
    p = arithmetic.field.p
    linear = arithmetic.mul(a_r, inverse_constant)
    factors = []
    v = 1
    while v < precision:
        terms = [(v, linear)]
        for degree, sign in y_terms:
            if degree*v >= precision:
                break
            coefficient = arithmetic.neg(inverse_constant) if sign == 1 else inverse_constant
            terms.append((degree*v, coefficient))
        factors.append((min(p-1, (precision-1)//v), terms))
        v *= p
        if v < precision:
            linear = _power(linear, p, arithmetic)
            inverse_constant = _power(inverse_constant, p, arithmetic)
    return factors


def _divide_by_tangent(series, inverse_constant, factors, arithmetic, concatenate):
    """Batched multiplication by the truncated inverse of each place's tangent."""
    series = arithmetic.mul(series, inverse_constant)
    for repetitions, terms in factors:
        original = series
        for _ in range(repetitions):
            product = original
            for degree, coefficient in terms:
                product = arithmetic.add(product, arithmetic.mul(
                    coefficient, _shift(series, degree, concatenate)))
            series = product
    return series


def _multiply_by_numerator(series, negative_a, h, arithmetic, concatenate):
    """Multiply by (z-a)**h using the base-p digits of h and Frobenius."""
    p = arithmetic.field.p
    degree = 1
    constant = negative_a
    while h:
        h, digit = divmod(h, p)
        for _ in range(digit):
            series = arithmetic.add(arithmetic.mul(series, constant),
                                    _shift(series, degree, concatenate))
        degree *= p
        if h:
            constant = _power(constant, p, arithmetic)
    return series


def _project(raw, orders, r, y_terms, arithmetic, concatenate):
    selected = raw[..., arithmetic.array(orders)]
    # x**i*y**j = z**pivot * (y/z**(r+1))**j. Its first possible
    # nonleading coefficient is at pivot + (r**2-1), above every pivot.
    first_tail = r*r-1
    highest_pivot = orders[-1]-first_tail
    max_j = min(r-2, highest_pivot//(r+1))
    if max_j <= 0:
        return selected
    precision = orders[-1]+1
    power = arithmetic.array([1] + [0]*(precision-1))
    for j in range(1, max_j+1):
        previous = power
        for degree, sign in y_terms[1:]:
            shifted = _shift(previous, degree-(r+1), concatenate)
            power = arithmetic.add(power, shifted) if sign == 1 else arithmetic.sub(power, shifted)
        last_i = min((r*(r-1)-(r+1)*j)//r, highest_pivot-(r+1)*j)
        for i in range(last_i+1):
            pivot = i+(r+1)*j
            # power[1] is zero since first_tail >= 3. No retained order
            # equals a pivot, so all positions below pivot+first_tail vanish.
            degrees = arithmetic.array([n-pivot if n-pivot >= first_tail else 1 for n in orders])
            correction = arithmetic.mul(raw[..., pivot:pivot+1], power[degrees])
            selected = arithmetic.sub(selected, correction)
    return selected


def hermitian_matrices_tensor(field, r, expansion_place, places, m, ops, *, base_place=None):
    """Return native integer tensor of shape (s,m,m) and retained Taylor orders.

    For a normalized place (a,b), row j uses (z-a)**h / tangent**k,
    where k=ceil(j/(r+1)), h=k*(r+1)-j, and
    tangent=b**r-a**r*z+y(z). Normalize each local jet modulo L(2g*O).
    """
    r, m = _check_order(field, r), index(m)
    orders = hermitian_orders(r, m)
    coords = normalize_hermitian_places(field, r, expansion_place, places, base_place=base_place)
    arithmetic = ops.over(field)
    if arithmetic.backend == "torch":
        from torch import cat as concatenate
    elif arithmetic.backend == "jax":
        from jax.numpy import concatenate
    else:
        raise ValueError("Hermitian tensor generation requires the torch or jax backend")
    points = arithmetic.array(coords)
    a, b = points[:, :1], points[:, 1:]
    precision = orders[-1]+1
    negative_a = arithmetic.neg(a)
    inverse_constant = arithmetic.inv(_power(b, r, arithmetic))
    y_terms = []
    degree, sign = r+1, 1
    while degree < precision:
        y_terms.append((degree, sign))
        degree, sign = degree*r, -sign
    factors = _inverse_factors(_power(a, r, arithmetic), inverse_constant, y_terms, precision, arithmetic)
    unit = arithmetic.array([1] + [0]*(precision-1))
    inverse_power = unit + (a * 0)
    rows = []
    for first in range(1, m+1, r+1):
        inverse_power = _divide_by_tangent(inverse_power, inverse_constant, factors, arithmetic, concatenate)
        last = min(first+r, m)
        # Within this block of r+1 rows, h increases from first+r-last
        # to r in descending row order; each step multiplies by z-a.
        current = _multiply_by_numerator(inverse_power, negative_a, first+r-last, arithmetic, concatenate)
        block = [current]
        for _ in range(last-first):
            current = arithmetic.add(arithmetic.mul(current, negative_a), _shift(current, 1, concatenate))
            block.append(current)
        rows.extend(reversed(block))
    raw = arithmetic.stack(rows, 1)
    return _project(raw, orders, r, y_terms, arithmetic, concatenate), orders
