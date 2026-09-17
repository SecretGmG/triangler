"""Native symbolic operations and shared evaluator function definitions."""

from symbolica import Expression, FunctionDefinition, S

ON_SHELL = S("triangler::on_shell")
_mass, _x, _y, _z = S("triangler::mass", "triangler::x", "triangler::y", "triangler::z")


def function_definitions():
    """Keep the repeated energy formula in the evaluator's function graph."""
    return [
        FunctionDefinition(
            ON_SHELL,
            [_mass, _x, _y, _z],
            (_mass**2 + _x**2 + _y**2 + _z**2).sqrt(),
            inlining="never",
        )
    ]


def REAL(value: Expression) -> Expression:
    return (value + value.conj()) / 2


def IMAG(value: Expression) -> Expression:
    return (value - value.conj()) / (2 * Expression.I)


def THETA(value: Expression) -> Expression:
    """Strict Heaviside of the real part, including theta(0) = 0."""
    real = REAL(value)
    return Expression.IF(real, (1 + real / real.abs()) / 2, 0)
