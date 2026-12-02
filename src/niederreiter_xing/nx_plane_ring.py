"""Exact homogeneous sections and local jets of a smooth plane curve.

Coefficients are encoded elements of the supplied finite field. The affine
chart sets the last nonzero projective coordinate to one. The local parameter
is the free affine coordinate minus its value at the specified point.
"""

from operator import index


def _exponents(degree):
    return tuple((i, j, degree - i - j)
                 for i in range(degree + 1) for j in range(degree - i + 1))


def _series_product(a, b, precision, field):
    product = [0] * precision
    for i, x in enumerate(a[:precision]):
        if x:
            for j in range(min(len(b), precision - i)):
                if b[j]:
                    product[i+j] = field.add(product[i+j], field.mul(x, b[j]))
    return product


def series_quotient(a, b, precision, field):
    """Coefficients of a / b modulo t**precision when b has a unit constant."""
    inverse = field.inv(b[0])
    result = []
    for i in range(precision):
        value = a[i]
        for j in range(1, min(i + 1, len(b))):
            if b[j] and result[i-j]:
                value = field.sub(value, field.mul(b[j], result[i-j]))
        result.append(field.mul(value, inverse))
    return result


def _powers(series, maximum, precision, field):
    powers = [[1]]
    for _ in range(maximum):
        powers.append(_series_product(powers[-1], series, precision, field))
    return powers


def _chart_jets(monomials, coordinates, chart, precision, field):
    axes = [i for i in range(3) if i != chart]
    first, second = axes
    powers = {i: _powers(coordinates[i], max(e[i] for e in monomials),
                         precision, field) for i in axes}
    return [_series_product(powers[first][e[first]], powers[second][e[second]],
                            precision, field) for e in monomials]


class PlaneRing:
    """Graded pieces of K[X,Y,Z]/(F), in increasing lexicographic monomial order."""

    def __init__(self, field, polynomial):
        self.field = field
        terms = {}
        for exponents, coefficient in polynomial.items():
            exponent = tuple(map(index, exponents))
            coefficient = index(coefficient)
            if len(exponent) != 3 or min(exponent) < 0:
                raise ValueError("plane forms require three nonnegative exponents")
            if not 0 <= coefficient < field.q:
                raise ValueError("invalid encoded coefficient")
            if coefficient:
                terms[exponent] = coefficient
        degrees = {sum(exponent) for exponent in terms}
        if len(degrees) != 1 or 0 in degrees:
            raise ValueError("the curve needs a nonzero homogeneous form of positive degree")
        self.degree = degrees.pop()
        self._terms = terms
        self._lead = max(terms)
        scale = field.neg(field.inv(terms[self._lead]))
        self._tail = [(e, field.mul(c, scale)) for e, c in terms.items() if e != self._lead]
        self._derivatives = []
        for axis in range(3):
            derivative = {}
            for e, c in terms.items():
                power = e[axis] % field.p
                if power:
                    d = list(e)
                    d[axis] -= 1
                    derivative[tuple(d)] = field.mul(c, power)
            self._derivatives.append(derivative)
        self._bases = {}
        self._reductions = {}
        self._local_data = {}
        self._coordinates = {}
        self._jets = {}
        self._smooth = False

    def check_smooth(self, ops=None):
        """Certify geometric smoothness by a homogeneous Jacobian rank test.

        Over the algebraic closure, a base-point-free system of degree d in
        the plane contains three forms forming a regular sequence. Its quotient
        vanishes in degrees > 3(d-1). Apply this to F and the products of its
        partials by the coordinates. Conversely a projective singular point
        annihilates the entire Jacobian ideal under evaluation. Including F
        is needed when the characteristic divides d. Smoothness implies
        geometric integrality by Bezout. Raises ValueError for singular curves.
        """
        if self._smooth:
            return True
        field = self.field
        target = 3 * (self.degree - 1) + 1
        monomials = _exponents(target)
        columns = {e: i for i, e in enumerate(monomials)}

        def jacobian_rows():
            for poly in [self._terms, *self._derivatives]:
                if not poly:
                    continue
                degree = sum(next(iter(poly)))
                for a, b, c in _exponents(target - degree):
                    yield {columns[a+i, b+j, c+k]: v for (i, j, k), v in poly.items()}

        if ops is not None:
            rows = []
            for row in jacobian_rows():
                dense = [0] * len(columns)
                for col, value in row.items():
                    dense[col] = value
                rows.append(dense)
            _, pivots = ops.rref(rows, field, len(columns))
            rank = len(pivots)
        else:
            basis = {}
            for row in jacobian_rows():
                while row:
                    pivot = min(row)
                    if pivot not in basis:
                        inv = field.inv(row[pivot])
                        basis[pivot] = {i: field.mul(v, inv) for i, v in row.items()}
                        break
                    factor = row[pivot]
                    for col, v in basis[pivot].items():
                        new = field.sub(row.get(col, 0), field.mul(v, factor))
                        if new:
                            row[col] = new
                        else:
                            row.pop(col, None)
                if len(basis) == len(columns):
                    break
            rank = len(basis)
        if rank != len(columns):
            raise ValueError("curve is singular over the algebraic closure")
        self._smooth = True
        return True

    def monomials(self, k):
        k = index(k)
        if k < 0:
            raise ValueError("negative homogeneous degree")
        if k not in self._bases:
            self._bases[k] = tuple(e for e in _exponents(k)
                                   if any(x < y for x, y in zip(e, self._lead)))
        return self._bases[k]

    def _normal_forms(self, k):
        if k in self._reductions:
            return self._reductions[k]
        field = self.field
        indices = {e: i for i, e in enumerate(self.monomials(k))}
        reductions = {}
        lx, ly, lz = self._lead
        for e in _exponents(k):
            if e in indices:
                reductions[e] = ((indices[e], 1),)
                continue
            x, y, z = e[0] - lx, e[1] - ly, e[2] - lz
            result = {}
            for (i, j, h), c in self._tail:
                for col, value in reductions[x+i, y+j, z+h]:
                    updated = field.add(result.get(col, 0), field.mul(c, value))
                    if updated:
                        result[col] = updated
                    else:
                        result.pop(col, None)
            reductions[e] = tuple(result.items())
        self._reductions[k] = reductions
        return reductions

    def product_matrix(self, k, left_vector):
        """Each row is left_vector times one basis monomial in R_k, in R_{2k}."""
        basis = self.monomials(k)
        if len(left_vector) != len(basis):
            raise ValueError("wrong number of homogeneous coefficients")
        field = self.field
        summands = [(e, c) for e, c in zip(basis, left_vector) if c]
        reductions = self._normal_forms(2*k)
        width = len(self.monomials(2*k))
        rows = []
        for x, y, z in basis:
            row = [0] * width
            for (a, b, c), coefficient in summands:
                for col, value in reductions[a+x, b+y, c+z]:
                    row[col] = field.add(row[col], field.mul(coefficient, value))
            rows.append(row)
        return rows

    def product_matrices(self, k, sections, arithmetic):
        """Yield multiplication maps of sections, batched on a tensor backend."""
        if arithmetic is None:
            for section in sections:
                yield self.product_matrix(k, section)
            return
        basis = self.monomials(k)
        width = len(self.monomials(2*k))
        reductions = self._normal_forms(2*k)
        # Bound the extra batch axis. Each sparse monomial normal form is
        # symbolic; synthesis of all sections from these maps is native.
        batch_size = max(1, 200_000 // (len(basis) * width))
        for start in range(0, len(sections), batch_size):
            batch = sections[start:start + batch_size]
            coefficients = arithmetic.array(batch)
            products = None
            for i, (a, b, c) in enumerate(basis):
                if not any(w[i] for w in batch):
                    continue
                rows = []
                for x, y, z in basis:
                    row = [0] * width
                    for column, value in reductions[a+x, b+y, c+z]:
                        row[column] = value
                    rows.append(row)
                term = arithmetic.mul(coefficients[:, i:i+1, None], arithmetic.array(rows))
                products = term if products is None else arithmetic.add(products, term)
            if products is None:
                yield from ([[0] * width for _ in basis] for _ in batch)
            else:
                yield from arithmetic.tolist(products)

    def point(self, triple):
        """Return the chart-normalized triple; check rationality and smoothness."""
        field = self.field
        p = tuple(map(index, triple))
        if len(p) != 3 or not any(p) or any(v < 0 or v >= field.q for v in p):
            raise ValueError("invalid encoded projective coordinates")
        chart = max(i for i, value in enumerate(p) if value)
        scale = field.inv(p[chart])
        p = tuple(field.mul(v, scale) for v in p)
        if p in self._local_data:
            return p
        coords = [[v] for v in p]

        def evaluate_at_point(poly):
            if not poly:
                return 0
            jets = _chart_jets(poly, coords, chart, 1, field)
            result = 0
            for coefficient, jet in zip(poly.values(), jets):
                result = field.add(result, field.mul(coefficient, jet[0]))
            return result

        if evaluate_at_point(self._terms):
            raise ValueError("the supplied point is not on the curve")
        for dependent in reversed(range(3)):
            if dependent != chart and evaluate_at_point(self._derivatives[dependent]):
                break
        else:
            raise ValueError("the supplied point is singular")
        self._local_data[p] = chart, dependent, 3 - chart - dependent
        return p

    def _chart_coordinates(self, p, precision):
        existing = self._coordinates.get(p)
        if existing and len(existing[0]) >= precision:
            return existing
        field = self.field
        chart, dependent, free = self._local_data[p]
        coords = [[value] + [0] * (precision - 1) for value in p]
        if precision > 1:
            coords[free][1] = 1
        known = 1
        if existing:
            known = len(existing[0])
            coords[dependent][:known] = existing[dependent]
        while known < precision:
            bound = min(precision, 2 * known)

            def evaluate(poly):
                value = [0] * bound
                jets = _chart_jets(poly, coords, chart, bound, field)
                for coefficient, jet in zip(poly.values(), jets):
                    for j, v in enumerate(jet):
                        if v:
                            value[j] = field.add(value[j], field.mul(coefficient, v))
                return value

            residual = evaluate(self._terms)
            derivative = evaluate(self._derivatives[dependent])
            correction = series_quotient(residual, derivative, bound, field)
            for i in range(known, bound):
                coords[dependent][i] = field.sub(coords[dependent][i], correction[i])
            known = bound
        self._coordinates[p] = coords
        return coords

    def jets(self, k, point, precision):
        """Rows give the first precision coefficients of each dehomogenized monomial."""
        basis = self.monomials(k)
        p = self.point(point)
        precision = index(precision)
        if precision < 0:
            raise ValueError("negative jet precision")
        if not precision:
            return [[] for _ in basis]
        key = k, p
        existing = self._jets.get(key)
        if existing is None or len(existing[0]) < precision:
            coords = self._chart_coordinates(p, precision)
            chart = self._local_data[p][0]
            existing = _chart_jets(basis, coords, chart, precision, self.field)
            self._jets[key] = existing
        return [row[:precision] for row in existing]
