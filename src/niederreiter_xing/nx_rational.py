"""Niederreiter--Xing matrices for the rational function field F_q(x)."""

from operator import index


def _place_code(place, order):
    if place is None:
        return None  # The geometric point at infinity on the projective line.
    code = index(place)
    if not 0 <= code < order:
        raise ValueError("finite place must be labelled by a base-field element")
    return code


def _pascal_rows(prime, m):
    # Pascal addition is valid even where a factorial denominator vanishes
    # in the prime field. Only columns through m are needed.
    rows = [[1]]
    for n in range(1, 2 * m):
        previous = rows[-1]
        row = [1]
        for k in range(1, min(n, m) + 1):
            entry = previous[k] if k < len(previous) else 0
            row.append((previous[k - 1] + entry) % prime)
        rows.append(row)
    return rows


def _native_matrices(field, b, poles, m, ar):
    """Batch Pascal addition, powers for all poles, and final products."""
    digits = ar.array(list(range(1, m + 1)))
    j, h = digits[:, None], digits[None, :]
    # One permanent zero slot pads the shift within a Pascal row.
    shift = ar.array([m + 1] + list(range(m)) + [m + 1])
    row = ar.array([1] + [0] * (m + 1))
    pascal_rows = [row]
    for _ in range(1, 2 * m):
        row = ar.add(row, row[shift])
        pascal_rows.append(row)
    pascal = ar.stack(pascal_rows, 0)

    if b is None:
        bases = ar.array(poles)
        coefficient = pascal[h - 1, j - 1]
        power_index = abs(h - j)  # Unused triangle has zero binomial factors.
        coefficients = ar.stack([coefficient] * len(poles), 0)
        indices = ar.stack([power_index] * len(poles), 0)
        last_power = m - 1
    else:
        finite = [a for a in poles if a is not None]
        if finite:
            inverses = ar.inv(ar.sub(ar.array([b] * len(finite)), ar.array(finite)))
            by_pole = dict(zip(finite, range(len(finite))))
        bases = ar.stack([ar.array(b) if a is None else inverses[by_pole[a]]
                          for a in poles], 0)
        signs = ar.array([(-1 if k % 2 else 1) % field.p for k in range(1, m + 1)])
        regular = ar.mul(pascal[j + h - 1, h], signs)
        infinity = pascal[j, h]
        coefficients = ar.stack([infinity if a is None else regular for a in poles], 0)
        indices = ar.stack([abs(j - h) if a is None else j + h for a in poles], 0)
        last_power = 2 * m if finite else m - 1
    powers = [ar.array([1] * len(poles))]
    for _ in range(last_power):
        powers.append(ar.mul(powers[-1], bases))
    table = ar.stack(powers, 1)
    axes = ar.array(list(range(len(poles))))[:, None, None]
    return ar.tolist(ar.mul(coefficients, table[axes, indices]))


def rational_matrices(field, expansion_place, places, m, ops):
    """Return (s square digit matrices, [1,...,m]) for P^1/F_q.

    Finite places are integer field labels in the supplied polynomial
    basis. None is the geometric point at infinity and may occur either
    as expansion place or as one coordinate place. The local parameter
    is x-b at a finite expansion place b, and 1/x at infinity.

    For a finite pole a take k_j=(x-a)^(-j), for a pole at infinity take
    k_j=x^j. Subtract the constant k_j(expansion_place); its jet at every
    positive exponent is unchanged. The omitted pivot exponent is zero.
    """
    m = index(m)
    if m < 0:
        raise ValueError("m must be nonnegative")
    b = _place_code(expansion_place, field.q)
    poles = [_place_code(pole, field.q) for pole in places]
    if b in poles or len(set(poles)) != len(poles):
        raise ValueError("the expansion place and all coordinate places must be distinct")
    if not m or not poles:
        return [[] for _ in poles], list(range(1, m + 1))
    if ops is not None and ops.backend != "python":
        return _native_matrices(field, b, poles, m, ops.over(field)), list(range(1, m + 1))

    pascal = _pascal_rows(field.p, m)
    coefficients, factors = [], []
    for a in poles:
        if b is None:
            # z=1/x: (x-a)^(-j) = z^j (1-az)^(-j).
            base, last_power = a, m - 1
        elif a is None:
            # z=x-b: x^j = (b+z)^j.
            base, last_power = b, m - 1
        else:
            # z=x-b: (x-a)^(-j) = (b-a)^(-j) (1+z/(b-a))^(-j).
            base, last_power = field.inv(field.sub(b, a)), 2 * m
        powers = [1]
        for _ in range(last_power):
            powers.append(field.mul(powers[-1], base))

        for j in range(1, m + 1):
            for h in range(1, m + 1):
                if b is None:
                    c = pascal[h - 1][j - 1] if h >= j else 0
                    v = powers[h - j] if h >= j else 0
                elif a is None:
                    c = pascal[j][h] if h <= j else 0
                    v = powers[j - h] if h <= j else 0
                else:
                    c = pascal[j + h - 1][h]
                    if h % 2:
                        c = (-c) % field.p
                    v = powers[j + h]
                coefficients.append(c)
                factors.append(v)

    entries = [field.mul(c, v) for c, v in zip(coefficients, factors)]
    matrices = []
    for start in range(0, len(entries), m * m):
        matrices.append([entries[j:j + m] for j in range(start, start + m * m, m)])
    return matrices, list(range(1, m + 1))
