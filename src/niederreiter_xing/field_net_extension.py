"""Exact one-column extension of digital nets over finite fields.

Elements use the polynomial basis: the integer sum(a_i*p**i) represents
sum(a_i*X**i). No third-party packages are required.
"""

from collections import deque
from collections.abc import Mapping
from hashlib import shake_256
from itertools import combinations_with_replacement
from math import isqrt
from operator import index

from .field_net_repair import try_basis_values, try_subfield_basis


def _is_prime(n):
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n < 2:
        return False
    for b in bases:
        if n % b == 0:
            return n == b
    odd = n - 1
    twos = 0
    while odd % 2 == 0:
        twos += 1
        odd //= 2
    for b in bases:
        value = pow(b, odd, n)
        if value in (1, n - 1):
            continue
        for _ in range(twos - 1):
            value = value * value % n
            if value == n - 1:
                break
        else:
            return False
    # Sorenson and Webster, Math. Comp. 86 (2017), 985-1003: the first
    # strong pseudoprime to these twelve bases exceeds 2**64. Outside
    # this range retain the exact trial-division fallback.
    return n < 2**64 or all(n % d for d in range(41, isqrt(n) + 1, 2))


def _rabin_checkpoints(n):
    """Indices n/l for prime l | n, with early small-factor checks."""
    # For every irreducible of degree n, gcd(f, X^(p^i)-X)=1 for 0<i<n.
    checks = set(range(1, min(n, 5)))
    remainder, divisor = n, 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            checks.add(n // divisor)
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 1
    if remainder > 1:
        checks.add(n // remainder)
    return checks


def _modulus_candidates(p, order, rng):
    """Visit all monic candidates with nonzero constant in a stable order."""
    # A nonzero step coprime to p traverses all lower coefficient vectors.
    # Spreading the step across the digits avoids long runs of near-identical
    # polynomials. SHAKE only determines the order; testing is exact.
    size = (order.bit_length() + 7) // 8
    digest = shake_256(order.to_bytes(size, "big")).digest(size)
    step = int.from_bytes(digest, "big") % order
    if step % p == 0:
        step += 1
    candidate = 1
    for _ in range(order):
        if candidate % p:
            yield candidate
        if rng is not None:
            draw = rng.randrange(order)
            if draw % p and draw != candidate:
                yield draw
        candidate = (candidate + step) % order


def _binary_remainder(a, modulus):
    degree = modulus.bit_length()
    while a.bit_length() >= degree:
        a ^= modulus << (a.bit_length() - degree)
    return a


def _binary_inverse(value, modulus):
    """Extended Euclidean elimination with packed polynomials in F2[X]."""
    other, coeff, other_coeff = modulus, 1, 0
    while value != 1:
        shift = value.bit_length() - other.bit_length()
        if shift < 0:
            value, other = other, value
            coeff, other_coeff = other_coeff, coeff
            shift = -shift
        value ^= other << shift
        coeff ^= other_coeff << shift
    return _binary_remainder(coeff, modulus)


def _power(value, exponent, multiply):
    result = 1
    while exponent:
        if exponent & 1:
            result = multiply(result, value)
        exponent >>= 1
        if exponent:
            value = multiply(value, value)
    return result


class FiniteField:
    """GF(p^n) in a polynomial basis, with integer digits in [0, p**n).

    FiniteField(p) uses n=1. FiniteField(p, degree=n) chooses a deterministic
    irreducible. FiniteField(p, modulus) preserves the specified basis;
    coefficients of the monic modulus are in ascending order. Supplying
    both parameters requires matching degrees. The chosen polynomial is
    available as field.modulus and may be saved with matrices.

    With degree specified, rng (an object with randrange) can interleave
    random candidates in the exhaustive deterministic order. Independent
    uniform draws give O(n) expected tests. Every positive result passes
    Rabin's exact irreducibility test. Even a constantly repeating rng cannot
    prevent the deterministic traversal from finishing.
    """

    def __init__(self, prime, modulus=None, *, degree=None, rng=None):
        self.p = p = index(prime)
        if not _is_prime(p):
            raise ValueError("the characteristic must be prime")
        if degree is not None:
            degree = index(degree)
            if degree < 1:
                raise ValueError("degree must be positive")
        if modulus is not None:
            modulus = tuple(map(index, modulus))
            if len(modulus) < 2 or modulus[-1] != 1 or any(not 0 <= c < p for c in modulus):
                raise ValueError("modulus must be monic, nonconstant and reduced modulo p")
            if degree is not None and degree != len(modulus) - 1:
                raise ValueError("degree must equal the degree of the explicit modulus")
            degree = len(modulus) - 1
        self.degree = degree or 1
        self.q = p**self.degree
        checks = _rabin_checkpoints(self.degree)
        if modulus is not None or self.degree == 1:
            self._set_modulus(modulus if modulus is not None else (0, 1))
            if self.degree > 1 and not self._irreducible(checks):
                raise ValueError("modulus must be irreducible")
        else:
            for candidate in _modulus_candidates(p, self.q, rng):
                self._set_modulus(tuple(self._digits(candidate, self.degree)) + (1,))
                if self._irreducible(checks):
                    break
            else:
                raise ArithmeticError("exhausted candidates for an irreducible modulus")
        # Small-field elimination benefits from complete tables. Large fields
        # use polynomial arithmetic directly, without O(q**2) initial memory.
        if self.q <= 32:
            elements = range(self.q)
            self._add = [[self._add_raw(a, b) for b in elements] for a in elements]
            self._mul = [[self._mul_raw(a, b) for b in elements] for a in elements]
            self._neg = [row.index(0) for row in self._add]
            self._inv = [None] + [row.index(1) for row in self._mul[1:]]
        else:
            self._add = self._mul = self._neg = self._inv = None

    def _set_modulus(self, modulus):
        self.modulus = modulus
        if self.p == 2:
            self._packed_modulus = self._encode(modulus)

    def _coprime_to_modulus(self, difference):
        if self.p == 2:
            a, b = self._packed_modulus, difference
            while b:
                a, b = b, _binary_remainder(a, b)
            return a == 1
        a, b = list(self.modulus), self._digits(difference, self.degree)
        while True:
            while b and b[-1] == 0:
                b.pop()
            if len(b) <= 1:
                return bool(b)
            inverse = pow(b[-1], -1, self.p)
            monic = [v * inverse % self.p for v in b]
            a, b = monic, self._remainder(a, monic)

    def _irreducible(self, checks):
        if self.modulus[0] == 0:
            return False
        # Iterate X^(p^i) mod f. The polynomial X has integer encoding p.
        x = self.p
        current = x
        for i in range(1, self.degree + 1):
            if self.p == 2:
                current = self._mul_raw(current, current)
            else:
                current = _power(current, self.p, self._mul_raw)
            if i in checks:
                if self.p == 2:
                    diff = current ^ x
                else:
                    digits = self._digits(current, self.degree)
                    digits[1] = (digits[1] - 1) % self.p
                    diff = self._encode(digits)
                if not self._coprime_to_modulus(diff):
                    return False
        return current == x

    def _digits(self, a, length):
        digits = []
        for _ in range(length):
            a, digit = divmod(a, self.p)
            digits.append(digit)
        return digits

    def _remainder(self, coeffs, monic):
        d = len(monic) - 1
        for high in range(len(coeffs) - 1, d - 1, -1):
            lead = coeffs[high]
            if lead:
                for k, c in enumerate(monic[:-1]):
                    j = high - d + k
                    coeffs[j] = (coeffs[j] - lead*c) % self.p
        return coeffs[:d]

    def _encode(self, coeffs):
        value = 0
        for c in reversed(coeffs):
            value = self.p*value + c
        return value

    def _add_raw(self, a, b):
        if self.degree == 1:
            return (a + b) % self.p
        p = self.p
        if p == 2:
            return a ^ b
        return self._encode([(u + v) % p for u, v in
                             zip(self._digits(a, self.degree), self._digits(b, self.degree))])

    def _mul_raw(self, a, b):
        if self.degree == 1:
            return a*b % self.p
        if not a or not b:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        if self.p == 2:
            product = 0
            while b:
                bit = b & -b
                product ^= a << (bit.bit_length() - 1)
                b ^= bit
            return _binary_remainder(product, self._packed_modulus)
        left = self._digits(a, self.degree)
        right = self._digits(b, self.degree)
        coeffs = [0] * (2*self.degree - 1)
        for i, u in enumerate(left):
            for j, v in enumerate(right):
                coeffs[i+j] = (coeffs[i+j] + u*v) % self.p
        return self._encode(self._remainder(coeffs, self.modulus))

    def add(self, a, b):
        return self._add[a][b] if self._add is not None else self._add_raw(a, b)

    def mul(self, a, b):
        return self._mul[a][b] if self._mul is not None else self._mul_raw(a, b)

    def neg(self, a):
        if self._neg is not None:
            return self._neg[a]
        if self.p == 2:
            return a
        if self.degree == 1:
            return -a % self.p
        return self._encode([-c % self.p for c in self._digits(a, self.degree)])

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def inv(self, a):
        if not a:
            raise ZeroDivisionError("zero has no multiplicative inverse")
        if self._inv is not None:
            return self._inv[a]
        if a == 1:
            return 1
        if self.degree == 1 or a < self.p:
            return pow(a, -1, self.p)
        if self.p == 2:
            return _binary_inverse(a, self._packed_modulus)

        # Remainders are congruent to a times their coefficient modulo f.
        # Carry that one Bezout coefficient through each long division.
        p = self.p
        dividend, divisor = list(self.modulus), self._digits(a, self.degree)
        while divisor[-1] == 0:
            divisor.pop()
        coeff, divisor_coeff = [], [1]
        while len(divisor) > 1:
            inv_lead = pow(divisor[-1], -1, p)
            for shift in range(len(dividend) - len(divisor), -1, -1):
                factor = dividend[shift + len(divisor) - 1] * inv_lead % p
                if not factor:
                    continue
                for i, v in enumerate(divisor):
                    dividend[i + shift] = (dividend[i + shift] - factor * v) % p
                needed = shift + len(divisor_coeff) - len(coeff)
                if needed > 0:
                    coeff.extend([0] * needed)
                for i, v in enumerate(divisor_coeff):
                    coeff[i + shift] = (coeff[i + shift] - factor * v) % p
            while dividend[-1] == 0:
                dividend.pop()
            dividend, divisor = divisor, dividend
            coeff, divisor_coeff = divisor_coeff, coeff
        scale = pow(divisor[0], -1, p)
        return self._encode([v * scale % p for v in divisor_coeff])


def _axpy(out, c, row, field):
    """Add c times a sparse row in place, keeping zero positions implicit."""
    for j, v in row.items():
        updated = field.add(out.get(j, 0), field.mul(c, v))
        if updated:
            out[j] = updated
        else:
            out.pop(j, None)


def _scale(row, c, field):
    return {j: field.mul(c, a) for j, a in row.items()}


def _reduce(basis, row, trace, field):
    """Echelon reduction carrying an identically transformed second row."""
    while row:
        pivot = min(row)
        if pivot not in basis:
            factor = field.inv(row[pivot])
            basis[pivot] = (_scale(row, factor, field), _scale(trace, factor, field))
            return None
        factor = field.neg(row[pivot])
        old_row, old_trace = basis[pivot]
        _axpy(row, factor, old_row, field)
        _axpy(trace, factor, old_trace, field)
    return trace


def _normal_key(row, field):
    if not row:
        return ()
    factor = field.inv(row[min(row)])
    return tuple(sorted(_scale(row, factor, field).items()))


def _dot(row, x, field):
    result = 0
    for j, c in row.items():
        result = field.add(result, field.mul(c, x[j]))
    return result


def _column_from_basis(basis, values, width, field):
    """Solve the independent row equations with all free coordinates set to zero."""
    column = [0] * width
    for pivot in sorted(basis, reverse=True):
        reduced, trace = basis[pivot]
        column[pivot] = field.sub(_dot(trace, values, field), _dot(reduced, column, field))
    return column


def _peel(rows, width, field):
    incidence = [set() for _ in range(width)]
    for i, row in enumerate(rows):
        for j in row:
            incidence[j].add(i)
    active = set(range(len(rows)))
    pending = deque(j for j, ids in enumerate(incidence) if 0 < len(ids) < field.q)
    history = []
    while pending:
        j = pending.popleft()
        if not incidence[j]:
            continue
        removed = sorted(incidence[j])
        history.append((j, [rows[i] for i in removed]))
        for i in removed:
            active.remove(i)
            for k in rows[i]:
                incidence[k].remove(i)
                if len(incidence[k]) == field.q - 1:
                    pending.append(k)
    return [rows[i] for i in sorted(active)], history


def _basis_model(rows, field):
    # Independent rows receive consecutive y_j. The traces of a dependent
    # row express that row as a linear combination of these basis rows.
    basis = {}
    extras = []
    for row in rows:
        rank = len(basis)
        trace = _reduce(basis, dict(row), {rank: 1}, field)
        if trace is not None:
            del trace[rank]
            extras.append(_scale(trace, field.neg(1), field))
    return basis, extras


def _events(extras, rank):
    """Place each dependent value immediately after its last basis variable."""
    opening = [[] for _ in range(rank)]
    closing = [[] for _ in range(rank)]
    for i, row in enumerate(extras):
        opening[min(row)].append(i)
        closing[max(row)].append(i)
    active = set()
    schedule = []
    for j in range(rank):
        before = sorted(active)
        active.update(opening[j])
        active.difference_update(closing[j])
        schedule.append((before, sorted(active), closing[j]))
    return schedule


def _trellis(extras, rank, field, schedule, stats):
    # A state holds the partial sums of just those parity checks which meet
    # both the processed and unprocessed variables. A closed check must be
    # nonzero; its dependent value is then uniquely determined and discarded.
    states = {()}
    parents = []
    for j, (before, after, closing) in enumerate(schedule):
        previous = {i: k for k, i in enumerate(before)}
        items = after + closing
        indices = [previous.get(i, -1) for i in items]
        values = (1,) if j == 0 else range(1, field.q)
        deltas = [(v, [field.mul(extras[i].get(j, 0), v) for i in items]) for v in values]
        next_states = {}
        for state in states:
            subsums = [state[k] if k >= 0 else 0 for k in indices]
            for value, delta in deltas:
                result = [field.add(a, b) for a, b in zip(subsums, delta)]
                if all(result[len(after):]):
                    key = tuple(result[:len(after)])
                    if key not in next_states:
                        next_states[key] = (state, value)
        if stats is not None:
            stats["peak_states"] = max(stats["peak_states"], len(next_states))
        if not next_states:
            return None
        parents.append(next_states)
        states = next_states.keys()
    key, result = (), [0]*rank
    for j in reversed(range(rank)):
        key, result[j] = parents[j][key]
    return result


def _branch(extras, rank, field, stats):
    closing = [[] for _ in range(rank)]
    for row in extras:
        closing[max(row)].append(row)
    result = [0]*rank

    def allowed(j):
        forbidden = {0}
        result[j] = 0
        for row in closing[j]:
            partial = _dot(row, result, field)
            forbidden.add(field.mul(field.neg(partial), field.inv(row[j])))
        values = (1,) if j == 0 else range(1, field.q)
        return (a for a in values if a not in forbidden)

    j, candidates = 0, [allowed(0)]
    while candidates:
        value = next(candidates[-1], None)
        if value is None:
            candidates.pop()
            j -= 1
            continue
        result[j] = value
        if stats is not None:
            stats["branch_nodes"] += 1
        j += 1
        if j == rank:
            return result
        candidates.append(allowed(j))
    return None


def solve_nonzero_forms(forms, width, field, method="auto", stats=None):
    """Solve h*x != 0 simultaneously; return a witness or None.

    Supply dense rows or sparse maps from zero-based indices to field
    elements. 'peel' removes variables of degree < q then searches basis
    values. 'syndrome' uses the exact trellis directly. 'auto' peels first,
    tries constructive methods and uses an exact fallback on the core.
    stats, when given, is a dictionary populated with operation counts.
    """
    if method not in ("auto", "peel", "syndrome"):
        raise ValueError("method must be 'auto', 'peel', or 'syndrome'")
    width = index(width)
    if width < 0:
        raise ValueError("width must be nonnegative")
    if stats is not None:
        stats.clear()
        stats.update(forms=0, peeled_forms=0, core_forms=0, core_rank=0, codimension=0,
                     peak_states=0, branch_nodes=0, solver="peeling")
    unique = {}
    for form in forms:
        if isinstance(form, Mapping):
            items = form.items()
        else:
            if len(form) != width:
                raise ValueError("dense row has the wrong width")
            items = enumerate(form)
        row = {}
        for j, c in items:
            j, c = index(j), index(c)
            if not (0 <= j < width and 0 <= c < field.q):
                raise ValueError("index or field element out of range")
            if c:
                row[j] = c
        key = _normal_key(row, field)
        if not key:
            if stats is not None:
                stats.update(forms=len(unique) + 1, solver="zero-form")
            return None
        unique[key] = dict(key)
    rows = list(unique.values())
    if method == "syndrome":
        core, history = rows, []
    else:
        core, history = _peel(rows, width, field)
    if stats is not None:
        stats.update(forms=len(rows), peeled_forms=len(rows)-len(core), core_forms=len(core))
    x = [0]*width
    if core:
        basis, extras = _basis_model(core, field)
        rank = len(basis)
        if stats is not None:
            stats.update(core_rank=rank, codimension=len(extras))
        y = None
        if method == "auto":
            if extras and 1 < rank <= field.degree:
                y = try_subfield_basis(extras, rank, field)
                if y is not None and stats is not None:
                    stats["solver"] = "subfield-basis"
            if y is None:
                y = try_basis_values(extras, rank, field)
                if y is not None and stats is not None:
                    stats["solver"] = "basis-repair"
            if y is None and field.degree > 1 and len(core) <= field.degree*rank:
                from field_net_transversal import transversal_solution
                dense = [[int(i == j) for j in range(rank)] for i in range(rank)]
                dense.extend([row.get(j, 0) for j in range(rank)] for row in extras)
                y = transversal_solution(dense, field)
                if y is not None and stats is not None:
                    stats["solver"] = "transversal"
        if y is None:
            schedule = _events(extras, rank) if method != "peel" else None
            active_width = max((len(after) for _, after, _ in (schedule or ())), default=0)
            # Each retained state also needs a predecessor, at every layer.
            # When this worst-case estimate exceeds the working budget,
            # auto chooses exact depth-first search with polynomial memory.
            state_budget = max(1, 200_000 // rank)
            narrow = active_width < rank - 1 and active_width <= state_budget.bit_length()
            use_dp = method == "syndrome" or (method == "auto" and narrow
                                               and field.q**active_width <= state_budget)
            if stats is not None:
                stats["solver"] = "syndrome" if use_dp else "branch"
                if schedule is not None:
                    stats["active_width"] = active_width
            y = (_trellis(extras, rank, field, schedule, stats) if use_dp
                 else _branch(extras, rank, field, stats))
        if y is None:
            return None
        x = _column_from_basis(basis, y, width, field)
    for j, removed in reversed(history):
        forbidden = {field.mul(field.neg(_dot(row, x, field)), field.inv(row[j]))
                     for row in removed}
        x[j] = next(a for a in range(field.q) if a not in forbidden)
    return x


def _assemble(matrices, column, depth):
    m = len(matrices[0])
    width = m + 1
    # The last digit of the first component is unconstrained below full depth;
    # at full depth its corresponding single-axis profile already forces it nonzero.
    if depth < width:
        column[m] = 1
    return [[row + [column[i*width + j]] for j, row in enumerate(matrix + [[0]*m])]
            for i, matrix in enumerate(matrices)]


def _prepare_net(matrices, t, field, target_t, stats):
    """Validate the source and build sparse prefix rows for either search."""
    if not isinstance(field, FiniteField):
        raise TypeError("supply a FiniteField with the source digit convention")
    matrices = [[[index(c) for c in row] for row in matrix] for matrix in matrices]
    if not matrices:
        raise ValueError("at least one generating matrix is required")
    m = len(matrices[0])
    t = index(t)
    if not 0 <= t <= m:
        raise ValueError("t must be between 0 and m")
    if target_t is not None:
        target_t = index(target_t)
        if not 0 <= target_t <= m + 1:
            raise ValueError("target_t must be between 0 and m+1")
    if stats is not None:
        stats.clear()
        stats.update(profiles=0, forms=0)
    blocks = []
    old_basis = {}
    for matrix in matrices:
        if len(matrix) != m or any(len(row) != m for row in matrix):
            raise ValueError("generating matrices must be square and have equal sizes")
        block = []
        for row in matrix:
            if any(not 0 <= c < field.q for c in row):
                raise ValueError("digit out of field range")
            sparse = {i: c for i, c in enumerate(row) if c}
            block.append(sparse)
            if len(old_basis) < m:
                _reduce(old_basis, sparse.copy(), {}, field)
        blocks.append(block + [{}])
    if len(old_basis) < m or (target_t is None and t == 0):
        if stats is not None:
            stats["status"] = "noninjective-source" if len(old_basis) < m else "no-strict-target"
        return None
    depth = m + 1 - (t - 1 if target_t is None else target_t)
    return matrices, blocks, depth


def _profile_forms(blocks, depth, field, stats):
    """Return one normal per forbidden hyperplane, or None for a rank obstruction."""
    width = len(blocks[0])
    forms = {}
    for axes in combinations_with_replacement(range(len(blocks)), depth):
        if stats is not None:
            stats["profiles"] += 1
        last, row_id, dependency, basis = -1, 0, None, {}
        for axis in axes:
            row_id = row_id + 1 if axis == last else 0
            last = axis
            variable = axis*width + row_id
            trace = _reduce(basis, blocks[axis][row_id].copy(), {variable: 1}, field)
            if trace is not None:
                if dependency is not None:
                    if stats is not None:
                        stats.update(forms=len(forms), solver="rank-obstruction")
                    return None
                dependency = trace
        if dependency is not None:
            forms[_normal_key(dependency, field)] = dependency
    return list(forms.values())


def extend_field_net(matrices, t, field, target_t=None, method="auto", stats=None):
    """Return extended matrices, preserving the original q**m distinct points.

    The default target is t-1; the supplied t is a bound, not recomputed.
    Digits must use the exact same field representation as the source matrices.
    'lazy' obtains violated forms by separation, bypassing upfront enumeration
    of all depth profiles. Other methods first enumerate the profiles.
    """
    if method not in ("auto", "peel", "syndrome", "lazy"):
        raise ValueError("method must be 'auto', 'peel', 'syndrome', or 'lazy'")
    source = _prepare_net(matrices, t, field, target_t, stats)
    if source is None:
        return None
    matrices, blocks, depth = source
    width = len(blocks[0])
    if method == "lazy":
        from field_net_transversal import try_lazy_extension

        def exact_solver(rows):
            return solve_nonzero_forms(rows, width*len(blocks), field, method="auto")

        status, column = try_lazy_extension(blocks, depth, field, stats=stats,
                                            exact_solver=exact_solver)
        if stats is not None:
            stats.update(solver="lazy", forms=stats["lazy_forms"])
        if status == "solution":
            return _assemble(matrices, column, depth)
        if status == "impossible":
            return None
        method = "auto"
    forms = _profile_forms(blocks, depth, field, stats)
    if forms is None:
        return None
    solver_stats = {} if stats is not None else None
    column = solve_nonzero_forms(forms, width*len(blocks), field, method, solver_stats)
    if stats is not None:
        stats.update(solver_stats)
    if column is None:
        return None
    return _assemble(matrices, column, depth)
