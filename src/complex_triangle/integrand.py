"""Public constructor for the numerical scalar triangle integrand."""

from collections.abc import Sequence
from functools import cache
from math import isfinite, sqrt
from typing import Literal

import numpy as np

from .context import TriangleIntegrandContext, TriangleIntegrandEvaluator, norm
from .integrand_builder import IntegrandBuilder
from .origin import default_counterterm_origin
from .wrapped_eval import EvaluationBackend, WrappedEvaluator


def _real_array(values, shape, description):
    """Copy and validate the real-valued vectors supplied by a caller."""
    array = np.asarray(values)
    if array.shape != shape or np.iscomplexobj(array):
        raise ValueError(f"Expected {description}.")
    array = array.astype(float)
    if not np.isfinite(array).all():
        raise ValueError(f"Expected finite components for {description}.")
    return array


@cache
def _symbolic_integrand(center_at_origin, disk, exponential):
    """Build each of the eight subtraction configurations once."""
    builder = IntegrandBuilder()
    builder.center_counterterm_region_at_origin = center_at_origin
    builder.use_complex_dist = disk
    builder.smooth_mask = exponential
    return builder.combined_result(), tuple(builder.get_args())


def triangle_integrand(
    masses: Sequence[complex],
    *,
    invariants: tuple[float, float, float] | None = None,
    momenta: Sequence[Sequence[float]] | np.ndarray | None = None,
    subtract: bool = True,
    counterterm_center: Literal["threshold", "origin"] = "threshold",
    counterterm_origin: Sequence[float] | np.ndarray | None = None,
    subtraction_mask: Literal["disk", "interval"] = "disk",
    subtraction_width: float | None = None,
    integrated_mask: Literal["exponential", "step"] = "exponential",
    integrated_width: float | None = None,
    backend: EvaluationBackend | None = None,
    jit: bool | None = None,
) -> TriangleIntegrandEvaluator:
    """Build a callable for fixed masses and external kinematics.

    Pass three masses (before squaring) and either `invariants` with
    `(p1**2, p2**2, (p1 + p2)**2)` in the center-of-momentum frame or
    `momenta=(p1, p2)` with real four-vectors ordered as `(E, px, py, pz)`.
    The returned callable accepts Cartesian spatial loop momenta of shape
    `(..., 3)` in the chosen frame. Radial directions are measured from
    `counterterm_origin`, chosen from the active threshold surfaces by default.

    The local counterterm is centered at the real part of each radial pole
    by default. Choose `counterterm_center="origin"` to center it at
    `counterterm_origin`. The disk mask shrinks the real radial interval as
    the pole moves off-axis. The interval mask uses the full half-width.
    By default `subtraction_width` is half the center-of-momentum energy when
    the total momentum is timelike. Otherwise it uses the largest invariant scale.
    `integrated_width` is the Gaussian standard deviation or the step mask's
    half-width. It defaults to `subtraction_width`.

    At `counterterm_origin` the callable returns the unsubtracted value when
    that term is enabled. The radial counterterms have no direction there.

    Select `backend="compiled"` (default), `"jit"`, or `"interpreter"`.
    An unavailable accelerated backend falls back to the interpreter.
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

    if (invariants is None) == (momenta is None):
        raise ValueError("Pass exactly one of invariants or momenta.")

    context = TriangleIntegrandContext(masses=mass_values)
    if invariants is not None:
        context.set_external_momenta(*invariants)
        total_squared = invariants[2]
    else:
        context.p1, context.p2 = _real_array(
            momenta, (2, 4), "two real four-vectors (E, px, py, pz)"
        )
        total_squared = norm(context.p1 + context.p2)

    context.origin[1:] = (
        default_counterterm_origin(context)
        if counterterm_origin is None
        else _real_array(
            counterterm_origin, (3,), "a real Cartesian counterterm_origin"
        )
    )

    if subtraction_width is None:
        scale_squared = total_squared
        if scale_squared <= 0:
            scale_squared = max(
                abs(total_squared), abs(norm(context.p1)), abs(norm(context.p2))
            )
        scale = sqrt(scale_squared) or max(map(abs, mass_values)) or 1.0
        subtraction_width = scale / 2
    if not isfinite(subtraction_width) or subtraction_width <= 0:
        raise ValueError("subtraction_width must be positive and finite.")
    if integrated_width is None:
        integrated_width = subtraction_width
    if not isfinite(integrated_width) or integrated_width <= 0:
        raise ValueError("integrated_width must be positive and finite.")

    exponential = integrated_mask == "exponential"
    # The symbolic exponential uses exp(-(distance / width)**2).
    context.mask_width = sqrt(2) * integrated_width if exponential else integrated_width
    context.subtraction_width = subtraction_width
    if not subtract:
        context.only_unsubtracted()

    expression, parameters = _symbolic_integrand(
        counterterm_center == "origin", subtraction_mask == "disk", exponential
    )
    evaluator = WrappedEvaluator(expression, parameters, backend=backend, jit=jit)
    return TriangleIntegrandEvaluator(evaluator, context, absolute_momenta=True)
