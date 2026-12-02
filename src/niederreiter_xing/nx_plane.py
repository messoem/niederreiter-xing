"""Niederreiter–Xing matrices from a smooth projective plane curve.

The homogeneous coordinate ring supplies all sections of O_C(k) in any
nonnegative degree. The Python, PyTorch and JAX paths share monomial normal
forms and local series arithmetic. Tensor backends batch the synthesis of
section products, jet linear combinations, projections and Gaussian
elimination. The dense spaces are most suitable for small examples.
For the use of multiplication of
sections to compute divisor spaces, see K. Khuri-Makdisi, Math. Comp. 73
(2004), 333–357, https://arxiv.org/abs/math/0105182.
"""

from operator import index

from .nx_plane_ring import PlaneRing, series_quotient
from .nx_rr import _residuals


def _dot(left, right, field):
    result = 0
    for a, b in zip(left, right):
        if a and b:
            result = field.add(result, field.mul(a, b))
    return result


def _combination(coefficients, rows, field):
    return [_dot(coefficients, column, field) for column in zip(*rows)]


def _combine_jets(sections, jets, field, arithmetic):
    if arithmetic is None:
        return [_combination(w, jets, field) for w in sections]
    coefficients = arithmetic.array(sections)
    series = arithmetic.array(jets)
    result = coefficients[:, :1] * 0 + series[0] * 0
    for i, column in enumerate(zip(*sections)):
        if any(column):
            term = arithmetic.mul(coefficients[:, i:i+1], series[i])
            result = arithmetic.add(result, term)
    return arithmetic.tolist(result)


def _nullspace(equations, width, field, ops):
    if equations:
        rows, pivots = ops.rref(equations, field, width)
    else:
        rows, pivots = [], []
    pivot_set = set(pivots)
    basis = []
    for free in range(width):
        if free in pivot_set:
            continue
        vector = [0] * width
        vector[free] = 1
        for pivot, row in zip(pivots, rows):
            vector[pivot] = field.neg(row[free])
        basis.append(vector)
    return basis


def _quotient_coordinates(row, echelon, pivots, free, field):
    """Canonical coordinates modulo the row space of a reduced echelon basis."""
    nonzero = [(row[p], v) for p, v in zip(pivots, echelon) if row[p]]
    out = []
    for j in free:
        a = row[j]
        for c, v in nonzero:
            if v[j]:
                a = field.sub(a, field.mul(c, v[j]))
        out.append(a)
    return out


class _DivisorSpaces:
    def __init__(self, ring, field, ops, base, expansion, genus):
        self.ring = ring
        self.field = field
        self.ops = ops
        self.base = base
        self.expansion_place = expansion
        self.genus = genus
        arithmetic = ops.over(field) if hasattr(ops, "over") else None
        self.arithmetic = arithmetic if arithmetic and arithmetic.backend != "python" else None

    def project(self, rows, echelon, pivots, free):
        if self.arithmetic is None:
            return [_quotient_coordinates(row, echelon, pivots, free, self.field) for row in rows]
        residuals = _residuals(rows, echelon[:len(pivots)], pivots, self.field, self.arithmetic)
        return [[row[c] for c in free] for row in residuals]

    def basis(self, point, j):
        """Return k, a homogeneous denominator G, and numerators of L(2gB+jP)."""
        ring, field, ops = self.ring, self.field, self.ops
        deg_e = 2 * self.genus + j
        # deg O_C(k)(-E) >= 2g makes this line bundle globally generated.
        k = (deg_e + 2 * self.genus + ring.degree - 1) // ring.degree
        width = len(ring.monomials(k))
        constraints = []
        for place, order in ((self.base, 2 * self.genus), (point, j)):
            if order:
                constraints.extend(map(list, zip(*ring.jets(k, place, order))))
        vanishing = _nullspace(constraints, width, field, ops)
        expected = deg_e + 1 - self.genus
        if len(vanishing) != k * ring.degree - deg_e + 1 - self.genus:
            raise ArithmeticError("the sections vanishing on E have an incorrect dimension")
        # A basis element is nonvanishing at Q because Q is outside E.
        eval_q = [row[0] for row in ring.jets(k, self.expansion_place, 1)]
        denominator = next((w for w in vanishing if _dot(w, eval_q, field)), None)
        if denominator is None:
            raise ArithmeticError("the denominator space has a base point at the expansion place")

        # A/G belongs to L(E) exactly when A*W is contained in G*R_k.
        # At every geometric point the minimal vanishing order of W is E there.
        sections = [denominator] + [w for w in vanishing if w != denominator]
        products = ring.product_matrices(k, sections, self.arithmetic)
        product_width = len(ring.monomials(2 * k))
        echelon, pivots = ops.rref(next(products), field, product_width)
        if len(pivots) != width:
            raise ArithmeticError("multiplication by a nonzero section must be injective")
        pivot_set = set(pivots)
        free = [j for j in range(product_width) if j not in pivot_set]
        conditions = []
        for product in products:
            remainders = self.project(product, echelon, pivots, free)
            conditions.extend(list(column) for column in zip(*remainders) if any(column))
        numerators = _nullspace(conditions, width, field, ops)
        if len(numerators) != expected:
            raise ArithmeticError("the computed space has the wrong Riemann–Roch dimension")
        return k, denominator, numerators

    def expansion(self, k, denominator, numerators, precision):
        jets = self.ring.jets(k, self.expansion_place, precision)
        evaluated = _combine_jets([denominator, *numerators], jets, self.field, self.arithmetic)
        den = evaluated[0]
        return [
            series_quotient(a, den, precision, self.field) for a in evaluated[1:]
        ]

    def pole_generator(self, point, j, precision):
        k, den, numerators = self.basis(point, j)
        # A nonzero section of O_C(k) has precisely k*d zeros with multiplicity.
        local = self.ring.jets(k, point, k * self.ring.degree + 1)
        den_at_p = _combination(den, local, self.field)
        order = next(i for i, value in enumerate(den_at_p) if value)
        if order < j:
            raise ArithmeticError("the denominator does not have the prescribed vanishing")
        principal = [row[order - j] for row in local]
        for a in numerators:
            lead = _dot(a, principal, self.field)
            if lead:
                # Normalize the leading coefficient in the parameter at P to one.
                factor = self.field.mul(den_at_p[order], self.field.inv(lead))
                a = [self.field.mul(factor, c) for c in a]
                return self.expansion(k, den, [a], precision)[0]
        raise ArithmeticError("no generator of the one-dimensional pole quotient was found")


def plane_matrices(field, polynomial, base_place, expansion_place, places, m, ops=None):
    """Return (s matrices of shape m by m, retained Taylor exponents).

    The input homogeneous polynomial is a dictionary of exponent triples
    to field-element codes. Each place is a projective triple over field.
    All places must be pairwise distinct and lie on the smooth projective
    plane curve. Global geometric smoothness is checked with the Jacobian
    ideal. A smooth plane hypersurface is geometrically integral by Bézout.

    D = 2g * base_place. Local series at expansion_place are first reduced
    against the echelon basis of L(D); the remaining exponents define the
    columns. Local normalizations and function choices depend on the input
    coordinates and the equation. They agree across successive values of m.
    """
    m = index(m)
    if m < 1:
        raise ValueError("matrix size m must be positive")
    if ops is None:
        from .nx_linear import get_ops
        ops = get_ops("python")
    ring = PlaneRing(field, polynomial)
    ring.check_smooth(ops)
    base = ring.point(base_place)
    expansion = ring.point(expansion_place)
    poles = [ring.point(p) for p in places]
    if not poles or len(set((base, expansion, *poles))) != 2 + len(poles):
        raise ValueError("supply at least one pole and pairwise distinct rational places")
    genus = (ring.degree - 1) * (ring.degree - 2) // 2
    spaces = _DivisorSpaces(ring, field, ops, base, expansion, genus)
    # Nonzero elements of L(D) cannot vanish to order greater than deg D.
    # Among the first m+g+1 indices there are at most g+1 excluded pivots.
    precision = max(2 * genus + 1, m + genus + 1)
    k, den, numerators = spaces.basis(None, 0)
    jets = spaces.expansion(k, den, numerators, precision)
    echelon, pivots = ops.rref(jets, field, precision)
    if len(pivots) != genus + 1 or max(pivots) > 2 * genus:
        raise ArithmeticError("the jets do not resolve L(2gB)")
    excluded = set(pivots)
    n_seq = [r for r in range(precision) if r not in excluded][:m]
    matrices = []
    for pole in poles:
        jets = [spaces.pole_generator(pole, j, precision) for j in range(1, m + 1)]
        matrices.append(spaces.project(jets, echelon, pivots, n_seq))
    return matrices, n_seq
