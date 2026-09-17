"""Small immutable symbolic vectors with Euclidean and Minkowski products."""

from dataclasses import dataclass

from symbolica import Expression, N, S


@dataclass(frozen=True)
class SymbolicaVec:
    values: tuple[Expression, ...]

    def __init__(self, values):
        values = tuple(v if isinstance(v, Expression) else N(v) for v in values)
        if len(values) != self.dimension:
            raise ValueError(f"Expected {self.dimension} components.")
        object.__setattr__(self, "values", values)

    @property
    def dimension(self):
        return 3

    @classmethod
    def from_name(cls, name):
        start = 0 if cls is SymbolicaLorenzVec else 1
        return cls(S(f"{name}_{i}") for i in range(start, 4))

    @classmethod
    def zero(cls):
        return cls([0] * (4 if cls is SymbolicaLorenzVec else 3))

    def _components(self, other):
        if isinstance(other, SymbolicaVec):
            if type(self) is not type(other):
                raise TypeError("Cannot mix spatial and Lorentz vectors.")
            return other.values
        return (other,) * len(self.values)

    def __add__(self, other):
        return type(self)(
            a + b for a, b in zip(self.values, self._components(other), strict=True)
        )

    __radd__ = __add__

    def __sub__(self, other):
        return type(self)(
            a - b for a, b in zip(self.values, self._components(other), strict=True)
        )

    def __neg__(self):
        return type(self)(-a for a in self.values)

    def __mul__(self, other):
        if isinstance(other, SymbolicaVec):
            return sum(
                (
                    a * b
                    for a, b in zip(self.values, self._components(other), strict=True)
                ),
                N(0),
            )
        return type(self)(a * other for a in self.values)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (N(1) / other)

    def squared(self):
        return self * self

    def normalized(self):
        return self / self.squared().sqrt()

    def get_subs_dict(self, values):
        return {sym: N(num) for sym, num in zip(self.values, values, strict=True)}


class SymbolicaLorenzVec(SymbolicaVec):
    """Lorentz vector with metric (+, -, -, -)."""

    @property
    def dimension(self):
        return 4

    def t(self):
        return self.values[0]

    def spatial(self):
        return SymbolicaVec(self.values[1:])

    def __mul__(self, other):
        if isinstance(other, SymbolicaLorenzVec):
            return self.t() * other.t() - self.spatial() * other.spatial()
        return super().__mul__(other)

    __rmul__ = __mul__


SymbolicaLorentzVec = SymbolicaLorenzVec
