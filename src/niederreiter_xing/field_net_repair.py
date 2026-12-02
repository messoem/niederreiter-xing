"""Deterministic search for nonzero values of prescribed linear forms.

Work in coordinates u_i given by independent input forms. Every u_i is
restricted to the nonzero field elements. Only the remaining forms can fail.
None from a search here means that an exact solver must take over.
"""

from heapq import heapify, heappop, heappush


def try_subfield_basis(forms, rank, field):
    """Test 1, X, ..., X**(rank-1) as values of the independent forms.

    The input uses the same sparse coordinates as try_basis_values. In the
    polynomial representation of GF(p**n), the integer p**i represents X**i
    for i < n. If every nonzero extra form has coefficients in a subfield K
    (possibly after scaling that form), and rank <= [GF(p**n):K], these
    powers are independent over K. The test only needs field arithmetic,
    even when K is unknown. None defers to the other search methods.
    """
    if rank > field.degree:
        return None
    values = []
    power = 1
    for _ in range(rank):
        values.append(power)
        power *= field.p
    for form in forms:
        total = 0
        for axis, coefficient in form.items():
            total = field.add(total, field.mul(coefficient, values[axis]))
        if total == 0:
            return None
    return values


def _variable_order(forms, incidence):
    """For pair constraints use a reverse minimum-degree removal order."""
    variables = list(range(len(incidence)))
    if not forms or any(len(form) != 2 for form in forms):
        return sorted(variables, key=lambda axis: -len(incidence[axis]))
    degrees = [len(edges) for edges in incidence]
    heap = [(degree, axis) for axis, degree in enumerate(degrees)]
    heapify(heap)
    removed = []
    while heap:
        degree, axis = heappop(heap)
        if degrees[axis] != degree:
            continue
        degrees[axis] = -1
        removed.append(axis)
        for row, _ in incidence[axis]:
            i, j = forms[row]
            other = j if axis == i else i
            if degrees[other] >= 0:
                degrees[other] -= 1
                heappush(heap, (degrees[other], other))
    removed.reverse()
    return removed


def _minimum_score(scores, q):
    """Minimum over F_q^*, including the unlisted values of score zero."""
    missing = 1
    while missing < q and missing in scores:
        missing += 1
    best = missing if missing < q else min(scores)
    for candidate, score in scores.items():
        if (score, candidate) < (scores.get(best, 0), best):
            best = candidate
    return best


def try_basis_values(forms, rank, field):
    """Find nonzero u_i so that every sparse form on u is nonzero.

    forms is a sequence of dicts {coordinate: nonzero coefficient}, written
    in the basis of rank independent input forms. The basis forms themselves
    are already enforced by the domains of u and should be omitted.
    All coordinates and all field elements are encoded as integers.

    Conditional expectation chooses the starting vector. Strictly improving
    one-coordinate changes then repair remaining violations when possible.
    No search is exponential. A returned vector is a positive certificate.
    """
    q = field.q
    incidence = [[] for _ in range(rank)]
    for index, form in enumerate(forms):
        if not form:
            return None
        for axis, coefficient in form.items():
            incidence[axis].append((index, coefficient))
    remaining = [len(form) for form in forms]
    sums = [0] * len(forms)
    values = [1] * rank
    for axis in _variable_order(forms, incidence):
        # With t unassigned terms left, choosing the one value that makes
        # the partial sum zero changes its expected penalty by (-1/(q-1))^t
        # relative to any other choice. Compare these costs as exact integers.
        exceptional = []
        for row, coefficient in incidence[axis]:
            remaining[row] -= 1
            if sums[row]:
                root = field.mul(field.neg(sums[row]), field.inv(coefficient))
                exceptional.append((root, remaining[row]))
        scores = {}
        max_tail = max((tail for _, tail in exceptional), default=0)
        weights = {}
        for root, tail in exceptional:
            if tail not in weights:
                scale = (q - 1) ** (max_tail - tail)
                weights[tail] = -scale if tail % 2 else scale
            scores[root] = scores.get(root, 0) + weights[tail]
        value = _minimum_score(scores, q)
        values[axis] = value
        for row, coefficient in incidence[axis]:
            sums[row] = field.add(sums[row], field.mul(coefficient, value))

    violated = {row for row, value in enumerate(sums) if value == 0}
    while violated:
        # A strict improvement must touch at least one current violation.
        axes = sorted({axis for row in violated for axis in forms[row]})
        best_gain = 0
        for axis in axes:
            scores = {}
            for row, coefficient in incidence[axis]:
                correction = field.mul(sums[row], field.inv(coefficient))
                root = field.sub(values[axis], correction)
                if root:
                    scores[root] = scores.get(root, 0) + 1
            candidate = _minimum_score(scores, q)
            gain = scores.get(values[axis], 0) - scores.get(candidate, 0)
            if gain > best_gain:
                best_gain, best_axis, best_value = gain, axis, candidate
        if best_gain == 0:
            return None
        delta = field.sub(best_value, values[best_axis])
        values[best_axis] = best_value
        for row, coefficient in incidence[best_axis]:
            sums[row] = field.add(sums[row], field.mul(coefficient, delta))
            if sums[row]:
                violated.discard(row)
            else:
                violated.add(row)
    return values
