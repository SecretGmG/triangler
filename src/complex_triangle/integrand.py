"""Public constructor for the numerical scalar triangle integrand."""

from collections.abc import Sequence
from math import isfinite, sqrt
from typing import Literal

import numpy as np

from .context import TriangleIntegrandContext, TriangleIntegrandEvaluator
from .integrand_builder import IntegrandBuilder
from .wrapped_eval import WrappedEvaluator


def triangle_integrand(
    masses: Sequence[complex],
    *,
    invariants: tuple[float, float, float],
    subtract: bool = True,
    counterterm_center: Literal["threshold", "origin"] = "threshold",
    counterterm_origin: Sequence[float] = (0.0, 0.0, 0.0),
    subtraction_mask: Literal["disk", "interval"] = "disk",
    subtraction_width: float | None = None,
    integrated_mask: Literal["exponential", "step"] = "exponential",
    integrated_width: float | None = None,
    jit: bool | None = None,
) -> TriangleIntegrandEvaluator:
    """Build a callable for fixed masses and center-of-momentum kinematics.

    Pass three masses (before squaring) and the squared invariants
    `(p1**2, p2**2, (p1 + p2)**2)`. The returned callable accepts one Cartesian
    loop momentum of shape `(3,)` or an array of shape `(..., 3)`.
    The evaluator measures radial directions from `counterterm_origin`, in
    the same coordinates as the input momenta.

    The local counterterm is centered at the real part of each radial pole
    by default. Choose `counterterm_center="origin"` to center it at
    `counterterm_origin`. The disk mask shrinks the real radial interval as
    the pole moves off-axis. The interval mask uses the full half-width.
    By default `subtraction_width` is half the center-of-momentum energy.
    `integrated_width` is the Gaussian standard deviation or the step mask's
    half-width. It defaults to `subtraction_width`.

    At `counterterm_origin` the callable returns the unsubtracted value when
    that term is enabled. The radial counterterms have no direction there.
    """
    mass_values = [complex(mass) for mass in masses]
    if len(mass_values) != 3:
        raise ValueError("Expected three propagator masses.")

    if counterterm_center not in ("threshold", "origin"):
        raise ValueError("counterterm_center must be 'threshold' or 'origin'.")
    if subtraction_mask not in ("disk", "interval"):
        raise ValueError("subtraction_mask must be 'disk' or 'interval'.")
    if integrated_mask not in ("exponential", "step"):
        raise ValueError("integrated_mask must be 'exponential' or 'step'.")

    origin = np.asarray(counterterm_origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("counterterm_origin must be a finite Cartesian 3-vector.")
    context = TriangleIntegrandContext(masses=mass_values, origin=np.r_[0.0, origin])
    context.set_external_momenta(*invariants)
    if subtraction_width is None:
        subtraction_width = sqrt(invariants[2]) / 2
    if not isfinite(subtraction_width) or subtraction_width <= 0:
        raise ValueError("subtraction_width must be positive and finite.")
    if integrated_width is None:
        integrated_width = subtraction_width
    if not isfinite(integrated_width) or integrated_width <= 0:
        raise ValueError("integrated_width must be positive and finite.")

    builder = IntegrandBuilder()
    builder.center_counterterm_region_at_origin = counterterm_center == "origin"
    builder.use_complex_dist = subtraction_mask == "disk"
    builder.smooth_mask = integrated_mask == "exponential"
    # The low-level exponential mask uses exp(-(distance / width)**2).
    context.mask_width = (
        sqrt(2) * integrated_width if builder.smooth_mask else integrated_width
    )
    context.subtraction_width = subtraction_width
    if not subtract:
        context.only_unsubtracted()

    evaluator = WrappedEvaluator(builder.combined_result(), builder.get_args(), jit=jit)
    return TriangleIntegrandEvaluator(evaluator, context, absolute_momenta=True)
