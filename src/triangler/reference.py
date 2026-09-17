"""OneLOop master integrals in the shared Symbolica development kernel."""

import numpy as np
from symbolica import S
from symbolica.community import oneloop

# OneLOop's finite C0 coefficient converts to the i/(2pi)^4 convention.
TO_FEYNMAN = -1 / (16 * np.pi**2)
C0 = S("oneloopmaster::C0")


def triangle_coefficients(p1_sq, p2_sq, p3_sq, m0_sq, m1_sq, m2_sq, *, mu_squared=1.0):
    """Return (finite, simple pole, double pole); inputs are squared quantities."""
    return oneloop.C0(
        float(p1_sq),
        float(p2_sq),
        float(p3_sq),
        complex(m0_sq),
        complex(m1_sq),
        complex(m2_sq),
        mu_squared=mu_squared,
    )


def triangle_reference(*args, mu_squared=1.0):
    finite, simple_pole, double_pole = triangle_coefficients(
        *args, mu_squared=mu_squared
    )
    if simple_pole != 0 or double_pole != 0:
        raise ValueError(
            "The triangle has Laurent poles and cannot be compared with a finite 3D integral."
        )
    if not np.isfinite(complex(finite)):
        raise ValueError("The reference triangle is non-finite at these kinematics.")
    return complex(finite) * TO_FEYNMAN


def triangle_expressions(invariants, squared_masses, mu_squared=1):
    """Return native Symbolica expressions for all three Laurent coefficients."""
    if len(invariants) != 3 or len(squared_masses) != 3:
        raise ValueError("C0 requires three invariants and three squared masses.")
    return oneloop.get_expression(C0(*invariants, *squared_masses, mu_squared))
