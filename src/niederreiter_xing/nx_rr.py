"""Niederreiter--Xing construction from user-supplied Riemann--Roch jets."""

from operator import index


def _checked_rows(rows, dimension, precision, order):
    rows = [[index(value) for value in row] for row in rows]
    if len(rows) != dimension:
        raise ValueError(f"Riemann--Roch basis must contain {dimension} rows")
    if any(len(row) < precision for row in rows):
        raise ValueError(f"Riemann--Roch jets require at least {precision} coefficients")
    rows = [row[:precision] for row in rows]
    if any(not 0 <= value < order for row in rows for value in row):
        raise ValueError("jet coefficient outside the supplied finite field")
    return rows


def _checked_basis(rows, dimension, pole_degree, precision, field, ops):
    basis, pivots = ops.rref(rows, field, precision)
    if len(pivots) != dimension:
        raise ValueError("dependent Riemann--Roch basis jets")
    if max(pivots) > pole_degree:
        raise ValueError("a basis jet vanishes beyond its divisor degree")
    return basis[:dimension], pivots


def _residuals(rows, basis, pivots, field, arithmetic):
    """Project rows off a reduced basis using its pivot coordinates."""
    if arithmetic is not None:
        vectors = arithmetic.array(rows)
        directions = arithmetic.array(basis)
        scales = vectors[:, arithmetic.array(pivots)]
        result = vectors
        # Use rank-one updates to avoid a batch-by-basis-by-precision tensor.
        for j in range(len(pivots)):
            result = arithmetic.sub(result, arithmetic.mul(scales[:, j:j+1], directions[j]))
        return arithmetic.tolist(result)
    result = []
    for row in rows:
        residual = row.copy()
        for direction, pivot in zip(basis, pivots):
            scale = row[pivot]
            if scale:
                residual = [field.sub(x, field.mul(scale, y)) for x, y in zip(residual, direction)]
        result.append(residual)
    return result


def rr_matrices(field, genus, base_place, expansion_place, places, m, ops, basis_jets):
    """Return (s square digit matrices, retained nonpivot orders).

    The callback basis_jets(B, Q, P, j, precision) returns the Taylor jets
    of a basis of L(2g B + j P) in one fixed uniformizer at Q. It receives
    P=None,j=0 for the base space. A coordinate may itself be named None
    when j>0. All rows begin at exponent zero and contain at least precision
    integer field labels. If D=2g B has multiplicity d at Q, provide jets
    of z**d times each function, using this same trivialization throughout.

    The provider supplies the actual function-field spaces at distinct
    rational coordinate places. This routine checks ranks, degree bounds
    and nesting of the supplied jets. It chooses the first provider basis
    element outside the preceding space, preserving supplied basis order.
    Algebraically different valid provider choices may give different nets.
    """
    g, m = index(genus), index(m)
    if g < 0 or m < 1:
        raise ValueError("genus must be nonnegative and m must be positive")
    places = list(places)
    if not places:
        raise ValueError("at least one coordinate place is required")
    for i, place in enumerate(places):
        if place == expansion_place or place in places[:i]:
            raise ValueError("coordinate places must be distinct and different from the expansion place")
    # A nonzero section of a divisor of degree 2g+j has order at most
    # 2g+j in a regular trivialization at Q. The jet map is injective.
    precision = 2*g + m + 1
    arithmetic = None if ops.backend == "python" else ops.over(field)

    def get_rows(place, j):
        jets = basis_jets(base_place, expansion_place, place, j, precision)
        return _checked_rows(jets, g + j + 1, precision, field.q)

    base = get_rows(None, 0)
    base_basis, base_pivots = _checked_basis(base, g + 1, 2*g, precision, field, ops)
    excluded = set(base_pivots)
    n_seq = [h for h in range(precision) if h not in excluded][:m]
    matrices = []
    for place in places:
        previous, pivots = base_basis, base_pivots
        selected = []
        for j in range(1, m + 1):
            rows = get_rows(place, j)
            current, leading = _checked_basis(rows, g + j + 1, 2*g + j, precision, field, ops)
            if any(map(any, _residuals(previous, current, leading, field, arithmetic))):
                raise ValueError(f"non-nested Riemann--Roch spaces at step {j}")
            remainder = _residuals(rows, previous, pivots, field, arithmetic)
            chosen = next(i for i, row in enumerate(remainder) if any(row))
            selected.append(rows[chosen])
            previous, pivots = current, leading
        # Subtract actual full jets in L(D). Discarding pivot entries of
        # the raw jets alone would retain their unwanted higher coefficients.
        adapted = _residuals(selected, base_basis, base_pivots, field, arithmetic)
        matrices.append([[row[h] for h in n_seq] for row in adapted])
    return matrices, n_seq
