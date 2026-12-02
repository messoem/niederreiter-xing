"""Independent companion-matrix field oracle extracted from the archive."""

class ReferenceField:
    """Independent coefficient arithmetic using repeated multiplication by X.

    Applying the companion matrix for the defining monic polynomial replaces
    polynomial convolution and division. The two products can thus be compared
    for arbitrary prime characteristics and degrees in the same digit basis.
    """

    def __init__(self, p, modulus):
        self.p = p
        self.n = len(modulus) - 1
        self.q = p**self.n
        self.places = tuple(p**i for i in range(self.n))
        self.modulus = modulus

    def add(self, a, b):
        return sum(((a // d + b // d) % self.p) * d for d in self.places)

    def negate(self, a):
        return sum((-(a // d) % self.p) * d for d in self.places)

    def multiply(self, a, b):
        p = self.p
        current = [a // d % p for d in self.places]
        total = [0] * self.n
        for d in self.places:
            scalar = b // d % p
            total = [(t + scalar * c) % p for t, c in zip(total, current)]
            top = current[-1]
            current = [(u - top * c) % p
                       for u, c in zip([0] + current[:-1], self.modulus)]
        return sum(t * d for t, d in zip(total, self.places))
