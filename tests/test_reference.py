import numpy as np
import pytest

from complex_triangle import triangle_integrand
from complex_triangle.context import (
    ThresholdFinder,
    TriangleIntegrandContext,
    spherical,
)
from complex_triangle.integrator import ComplexIntegrator
from complex_triangle.reference import (
    TO_FEYNMAN,
    triangle_coefficients,
    triangle_expressions,
    triangle_reference,
)


def test_equal_mass_vacuum_triangle():
    # Independent analytic limit: C0(0,0,0;m²,m²,m²) = -1/(2m²).
    mass_squared = 2 - 0.1j
    finite, single, double = triangle_coefficients(0, 0, 0, *([mass_squared] * 3))
    assert finite == pytest.approx(-1 / (2 * mass_squared), rel=1e-12)
    assert single == double == 0
    result = triangle_reference(0, 0, 0, *([mass_squared] * 3))
    assert result == pytest.approx(-TO_FEYNMAN / (2 * mass_squared), rel=1e-12)


def test_invalid_width():
    with pytest.raises(ValueError):
        triangle_reference(1, 1, 4, 1 + 0.1j, 1, 1)


def test_native_symbolic_coefficients():
    coefficients = triangle_expressions([0, 0, 0], [2, 2, 2])
    assert len(coefficients) == 3
    assert coefficients[0].evaluate({}) == pytest.approx(-0.25)
    assert coefficients[1].evaluate({}) == 0
    assert coefficients[2].evaluate({}) == 0


@pytest.mark.parametrize(
    "masses,invariants",
    [
        ([0.4] * 3, (1, 3, 8)),
        ([0] * 3, (-1, -1.5, 1)),
        ([0] * 3, (-1, -2, 1)),
    ],
)
def test_public_integrand_at_zero_width_matches_reference(masses, invariants):
    integrand = triangle_integrand(masses, invariants=invariants, jit=False)
    result = ComplexIntegrator(3).integrate(integrand, spherical, 10, 5000)
    reference = integrand.context.get_reference()
    assert abs(result.real_avg - reference.real) < 6 * result.real_err
    assert abs(result.imag_avg - reference.imag) < 6 * result.imag_err


def test_lab_frame_integrand_uses_an_automatic_threshold_origin():
    # Only the p1 channel has an active threshold, and k=0 is outside it.
    momenta = [[6.0, np.sqrt(31), 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]]
    integrand = triangle_integrand([0.6 - 0.03j] * 3, momenta=momenta, jit=False)
    np.testing.assert_allclose(integrand.context.origin[1:], [np.sqrt(31) / 2, 0, 0])
    assert integrand.context.subtraction_width == pytest.approx(1.5)

    result = ComplexIntegrator(3).integrate(integrand, spherical, 10, 5000)
    reference = integrand.context.get_reference()
    assert abs(result.real_avg - reference.real) < 6 * result.real_err
    assert abs(result.imag_avg - reference.imag) < 6 * result.imag_err


def test_appendix_c_origin_and_fixed_kinematics_overlap():
    masses = [172.52, 4.18, 172.52]
    ctx = TriangleIntegrandContext(masses=masses)

    def configure(p2):
        ctx.set_external_momenta(120**2, p2**2, 350**2)

    threshold, origin = ThresholdFinder(ctx).find_origin(configure, 190, 210)
    assert threshold == pytest.approx(201.904892331, abs=1e-8)
    np.testing.assert_allclose(origin, [0, 0, 37.43245959], atol=1e-8)

    configure(205)
    for transverse_momentum in (0.0, 5.0):
        p2 = ctx.p2.copy()
        p2[1] = transverse_momentum
        integrand = triangle_integrand(masses, momenta=(ctx.p1, p2), jit=False)
        offsets, ordered_masses = integrand.context.get_ordered_qs_and_masses()
        offsets = np.asarray(offsets)
        energies = np.sqrt(
            (offsets[:, 1:] ** 2).sum(axis=1) + np.asarray(ordered_masses) ** 2
        )
        assert energies[0] + energies[1] < offsets[1, 0] - offsets[0, 0]
        assert energies[0] + energies[2] < offsets[2, 0] - offsets[0, 0]

    fixed = triangle_integrand(
        masses,
        invariants=(120**2, 205**2, 350**2),
        counterterm_origin=origin,
        jit=False,
    )
    np.testing.assert_array_equal(fixed.context.origin[1:], origin)


@pytest.mark.parametrize("subtracted", [False, True])
def test_triangle_numerical_integral_matches_reference(subtracted):
    from complex_triangle.context import TriangleIntegrandEvaluator
    from complex_triangle.integrand_builder import IntegrandBuilder
    from complex_triangle.wrapped_eval import WrappedEvaluator

    ctx = TriangleIntegrandContext(
        masses=[(0.4 - 0.1j) if subtracted else (2 - 0.1j)] * 3
    )
    ctx.set_external_momenta(1, 3, 8)
    ib = IntegrandBuilder()
    ib.center_counterterm_region_at_origin = False
    ib.smooth_mask = True
    expression = ib.combined_result() if subtracted else ib.unsubtracted()
    evaluator = TriangleIntegrandEvaluator(
        WrappedEvaluator(expression, ib.get_args()), ctx
    )
    result = ComplexIntegrator(3).integrate(evaluator.eval, spherical, 10, 3000)
    reference = ctx.get_reference()
    assert abs(result.real_avg - reference.real) < 6 * result.real_err
    assert abs(result.imag_avg - reference.imag) < 6 * result.imag_err
    assert np.isfinite(reference)
