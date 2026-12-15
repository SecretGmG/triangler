import numpy as np
import pytest
from symbolica import Expression, N, S

import complex_triangle.wrapped_eval as wrapped_eval
from complex_triangle import triangle_integrand
from complex_triangle.context import (
    TriangleIntegrandContext,
    TriangleIntegrandEvaluator,
    spherical,
)
from complex_triangle.integrand_builder import IntegrandBuilder
from complex_triangle.integrator import ComplexIntegrator
from complex_triangle.runtime import jit_supported
from complex_triangle.symbolic import IMAG, REAL, THETA
from complex_triangle.symbolica_vectors import SymbolicaLorenzVec, SymbolicaVec
from complex_triangle.wrapped_eval import WrappedEvaluator


def test_vectors():
    v = SymbolicaVec([1, 2, 3])
    assert v.squared() == N(14)
    p = SymbolicaLorenzVec([4, 1, 2, 3])
    assert p.squared() == N(2)
    assert (p - 1).values == tuple(map(N, [3, 0, 1, 2]))
    assert isinstance(p + 1, SymbolicaLorenzVec)
    with pytest.raises(ValueError):
        SymbolicaVec([1, 2])


@pytest.mark.parametrize("jit", [False, True])
def test_complex_operations_and_broadcasting(jit):
    if jit and not jit_supported():
        pytest.skip("This machine does not allow executable JIT memory.")
    z = S("test_z")
    v = SymbolicaVec.from_name("test_v")
    evaluator = WrappedEvaluator(
        [REAL(z), IMAG(z), THETA(z), v.squared()], [z, v], jit=jit
    )
    points = np.array([-2 + 3j, 0j, 4 - 5j])
    result = evaluator.evaluate([points, [1, 2, 3]])
    np.testing.assert_allclose(result, [[-2, 3, 0, 14], [0, 0, 0, 14], [4, -5, 1, 14]])
    with pytest.raises(ValueError):
        evaluator.evaluate([points])
    assert evaluator.evaluate([np.empty(0), np.empty((0, 3))]).shape == (0, 4)


def test_contexts_do_not_share_mutable_defaults():
    first, second = TriangleIntegrandContext(), TriangleIntegrandContext()
    first.masses[0] = 5
    first.p1[0] = 8
    assert second.masses[0] == 1
    assert second.p1[0] == 2


def test_constant_evaluator():
    assert WrappedEvaluator(N(2), []).evaluate([])[0] == 2


def test_default_compiled_backend_matches_interpreter():
    points = np.random.default_rng(0).normal(size=(12, 8, 3))
    for mass in (0, 0.4, 0.4 - 0.04j):
        options = dict(masses=[mass] * 3, invariants=(1, 3, 8))
        compiled = triangle_integrand(**options)
        if compiled.backend != "compiled":
            pytest.skip("The native C++ evaluator could not be built.")
        interpreter = triangle_integrand(**options, backend="interpreter")
        assert interpreter.backend == "interpreter"
        assert compiled(points).shape == (12, 8)
        np.testing.assert_allclose(
            compiled(points), interpreter(points), rtol=2e-10, atol=1e-13
        )


def test_compiled_library_is_reused_without_recompiling(monkeypatch, tmp_path):
    def unexpected_compile(evaluator, library=None):
        raise AssertionError("The cached library should have been loaded.")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    x = S("cached_library_x")
    first = WrappedEvaluator(x**2 + 1, [x])
    if first.backend != "compiled":
        pytest.skip("The native C++ evaluator could not be built.")
    assert len(list(tmp_path.glob("complex-triangle/*.so"))) == 1

    # A new process starts with empty in-memory caches.
    wrapped_eval._select_backend.cache_clear()
    monkeypatch.setattr(wrapped_eval, "_compile_cpp", unexpected_compile)
    second = WrappedEvaluator(x**2 + 1, [x])
    assert second.backend == "compiled"
    np.testing.assert_array_equal(second.evaluate([[2, 3]]), [5, 10])

    # A different expression must not reuse that library.
    with pytest.warns(RuntimeWarning, match="Using the interpreter"):
        other = WrappedEvaluator(x**2 + 2, [x])
    assert other.backend == "interpreter"


@pytest.mark.parametrize("backend", ["compiled", "jit"])
def test_backend_fallback_during_initialization(monkeypatch, backend):
    def missing_compiler(evaluator, library=None):
        raise OSError("C++ compiler unavailable")

    monkeypatch.setattr(wrapped_eval, "_compile_cpp", missing_compiler)
    monkeypatch.setattr(wrapped_eval, "jit_supported", lambda: False)
    x = S(f"fallback_{backend}_x")
    with pytest.warns(RuntimeWarning, match="Using the interpreter"):
        evaluator = WrappedEvaluator(x + 1, [x], backend=backend)
    assert evaluator.backend == "interpreter"
    np.testing.assert_array_equal(evaluator.evaluate([[2, 3]]), [3, 4])


def test_jit_fallback_when_the_first_evaluation_fails(monkeypatch):
    # Symbolica can initialize the native kernel lazily during evaluation.
    panic = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})

    class FailedJit:
        def evaluate_complex(self, values):
            raise panic("executable memory denied")

    build = wrapped_eval._build
    monkeypatch.setattr(wrapped_eval, "jit_supported", lambda: True)
    monkeypatch.setattr(
        wrapped_eval,
        "_build",
        lambda expressions, parameters, jit: (
            FailedJit() if jit else build(expressions, parameters, False)
        ),
    )
    x = S("lazy_jit_x")
    evaluator = WrappedEvaluator(x**2, [x], backend="jit")
    assert evaluator.backend == "jit"
    with pytest.warns(RuntimeWarning, match="Using the interpreter"):
        np.testing.assert_array_equal(evaluator.evaluate([[2, 3]]), [4, 9])
    assert evaluator.backend == "interpreter"


@pytest.mark.parametrize("subtract", [False, True])
def test_public_triangle_integrand(subtract):
    masses = [0.4 - 0.04j, 0.5 - 0.02j, 0.6 - 0.03j]
    integrand = triangle_integrand(
        masses, invariants=(1, 3, 8), subtract=subtract, jit=False
    )
    points = np.array([[[0.2, 0.3, 0.4], [0.4, -0.7, 1.2]]])

    builder = IntegrandBuilder()
    builder.center_counterterm_region_at_origin = False
    builder.use_complex_dist = True
    builder.smooth_mask = True
    width = np.sqrt(8) / 2
    assert integrand.context.subtraction_width == pytest.approx(width)
    context = TriangleIntegrandContext(
        masses=masses, subtraction_width=width, mask_width=np.sqrt(2) * width
    )
    context.set_external_momenta(1, 3, 8)
    expression = builder.combined_result() if subtract else builder.unsubtracted()
    reference = TriangleIntegrandEvaluator(
        WrappedEvaluator(expression, builder.get_args(), jit=False), context
    )

    assert integrand(points).shape == (1, 2)
    np.testing.assert_allclose(integrand(points), reference.eval(points), rtol=1e-12)
    assert integrand(points[0, 0]).shape == ()
    assert integrand(points[0, 0]) == pytest.approx(reference.eval(points[0, 0]))
    assert integrand(np.empty((0, 3))).shape == (0,)
    if subtract:
        unsubtracted = triangle_integrand(
            masses, invariants=(1, 3, 8), subtract=False, jit=False
        )
        origin = [0.0, 0.0, 0.0]
        assert np.isfinite(integrand(origin))
        assert integrand(origin) == unsubtracted(origin)


def test_public_integrand_with_custom_center_and_masks():
    masses = [0.4 - 0.04j] * 3
    origin = np.array([0, 0.1, -0.2, 0.3])
    integrand = triangle_integrand(
        masses,
        invariants=(1, 3, 8),
        counterterm_center="origin",
        counterterm_origin=origin[1:],
        subtraction_mask="interval",
        subtraction_width=0.9,
        integrated_mask="step",
        integrated_width=0.7,
        jit=False,
    )
    context = TriangleIntegrandContext(
        masses=masses, origin=origin, subtraction_width=0.9, mask_width=0.7
    )
    context.set_external_momenta(1, 3, 8)
    builder = IntegrandBuilder()
    reference = TriangleIntegrandEvaluator(
        WrappedEvaluator(builder.combined_result(), builder.get_args(), jit=False),
        context,
    )
    points = np.array([[0.2, 0.3, 0.4], [0.4, -0.7, 1.2]])
    np.testing.assert_allclose(
        integrand(points), reference(points - origin[1:]), rtol=1e-12
    )


def test_explicit_center_of_momentum_vectors_match_invariants():
    masses = [0.4 - 0.04j] * 3
    canonical = triangle_integrand(masses, invariants=(1, 3, 8), jit=False)
    momenta = np.stack([canonical.context.p1, canonical.context.p2])
    direct = triangle_integrand(masses, momenta=momenta, jit=False)
    points = [[0.2, 0.3, 0.4], [0.4, -0.7, 1.2]]
    np.testing.assert_allclose(direct(points), canonical(points), rtol=1e-12)
    np.testing.assert_array_equal(direct.context.origin, canonical.context.origin)

    shifted = triangle_integrand(
        masses, momenta=momenta, counterterm_origin=[0.4, -0.2, 0.3], jit=False
    )
    momenta[:] = 0
    np.testing.assert_array_equal(shifted.context.p1, canonical.context.p1)
    np.testing.assert_array_equal(shifted.context.p2, canonical.context.p2)
    np.testing.assert_array_equal(shifted.context.origin, [0.0, 0.4, -0.2, 0.3])


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({}, "exactly one"),
        ({"invariants": (1, 3, 8), "momenta": np.zeros((2, 4))}, "exactly one"),
        ({"momenta": np.zeros((3, 4))}, "two real four-vectors"),
        ({"momenta": np.full((2, 4), np.inf)}, "finite components"),
    ],
)
def test_public_integrand_rejects_invalid_kinematics(inputs, message):
    with pytest.raises(ValueError, match=message):
        triangle_integrand([0.4] * 3, **inputs)


@pytest.mark.parametrize("imag", [0.8, 1.0, 1.2])
def test_disk_window_and_gaussian_addback(monkeypatch, imag):
    builder = IntegrandBuilder()
    builder.center_counterterm_region_at_origin = False
    builder.use_complex_dist = True
    builder.smooth_mask = True
    builder.counterterm_eta_indices = [(0, 1)]
    pole = 2 + 1j * imag
    monkeypatch.setattr(
        builder,
        "e_surf_counterterm",
        lambda i, j: [(N(1), N(2) + N(imag) * Expression.I)],
    )
    evaluator = WrappedEvaluator(
        [builder.combined_counterterms(), builder.integrated_counterterm()],
        builder.get_args(),
        jit=False,
    )
    sigma = 1.0
    context = TriangleIntegrandContext(
        subtraction_width=1, mask_width=np.sqrt(2) * sigma, max_eta_min=1
    )
    # r=2.8 lies inside the unshrunk interval but outside the disk.
    radii = np.array([2.4, 2.8])
    points = np.column_stack([radii, np.zeros((2, 2))])
    local, addback = evaluator.evaluate(context.get_args() + [points]).T
    if imag >= 1:
        np.testing.assert_array_equal(local, 0)
        np.testing.assert_array_equal(addback, 0)
        return

    half_width = np.sqrt(1 - imag**2)
    expected_local = (pole / radii[0]) ** 2 / (radii[0] - pole)
    np.testing.assert_allclose(local, [expected_local, 0], rtol=1e-12)
    integrated = np.log(half_width - 1j * imag) - np.log(-half_width - 1j * imag)
    gaussian = np.exp(-((radii - 2) ** 2) / (2 * sigma**2))
    gaussian /= np.sqrt(2 * np.pi) * sigma * (4 + sigma**2)
    np.testing.assert_allclose(addback, pole**2 * integrated * gaussian, rtol=1e-12)


def test_unsubtracted_against_numpy():
    ib = IntegrandBuilder()
    ctx = TriangleIntegrandContext(masses=[1 - 0.1j, 2 - 0.2j, 3 - 0.3j])
    evaluator = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.unsubtracted(), ib.get_args()), ctx
    )
    momenta = np.array([[0.2, 0.3, 0.5], [1.1, -0.7, 0.4], [-0.3, 0.8, 1.2]])
    qs, masses = ctx.get_ordered_qs_and_masses()
    energies = np.sqrt(
        np.sum((momenta[:, None, :] - np.array(qs)[None, :, 1:]) ** 2, axis=-1)
        + np.array(masses) ** 2
    )

    def eta(i, j):
        return energies[:, i] + energies[:, j] + qs[i][0] - qs[j][0]

    expected = sum(1 / (eta(i, j) * eta(k, ell)) for i, j, k, ell in ib.part_indices)
    expected /= (4 * np.pi) ** 3 * energies.prod(axis=1)
    np.testing.assert_allclose(evaluator.eval(momenta), expected, rtol=2e-12)


def test_radial_roots_and_derivative():
    ib = IntegrandBuilder()
    ctx = TriangleIntegrandContext(masses=[0.4 - 0.01j] * 3)
    qs, masses = ctx.get_ordered_qs_and_masses()
    roots = WrappedEvaluator(ib.eta_radius_roots(0, 2), ib.get_args())
    direction = np.array([0.2, 0.3, 1.0])
    direction /= np.linalg.norm(direction)
    for radius in roots.evaluate(ctx.get_args() + [direction])[0]:
        k = radius * direction
        energies = [
            np.sqrt(np.sum((k - q[1:]) ** 2) + m * m) for q, m in zip(qs, masses)
        ]
        assert abs(energies[0] + energies[2] + qs[0][0] - qs[2][0]) < 1e-10

    derivative = WrappedEvaluator(ib.ddk_eta(0, 2, ib.k), ib.get_args())
    radius = 1.3
    step = 1e-5

    def surface(r):
        return sum(
            np.sqrt(np.sum((r * direction - qs[i][1:]) ** 2) + masses[i] ** 2)
            for i in (0, 2)
        )

    expected = (surface(radius + step) - surface(radius - step)) / (2 * step)
    actual = derivative.evaluate(ctx.get_args() + [radius * direction])[0]
    assert actual == pytest.approx(expected, rel=1e-8)


def test_integrator_polynomial_and_nonfinite():
    def identity(xs):
        return xs, np.ones(len(xs))

    res = ComplexIntegrator(1).integrate(
        lambda xs: xs[:, 0] + 2j * xs[:, 0] ** 2, identity, 8, 2000
    )
    assert abs(res.real_avg - 0.5) < 6 * res.real_err
    assert abs(res.imag_avg - 2 / 3) < 6 * res.imag_err
    assert res.iters == 16000
    with pytest.raises(FloatingPointError):
        ComplexIntegrator(1).integrate(
            lambda xs: np.full(len(xs), np.nan), identity, 1, 100
        )


def test_spherical_jacobian():
    x = np.array([[0.3, 0.4, 0.7]])
    step = 1e-6
    columns = [
        (spherical(x + np.eye(3)[i] * step)[0] - spherical(x - np.eye(3)[i] * step)[0])[
            0
        ]
        / (2 * step)
        for i in range(3)
    ]
    points, jacobian = spherical(x)
    assert abs(np.linalg.det(np.column_stack(columns))) == pytest.approx(
        jacobian[0], rel=1e-8
    )
    origin = [2.0, -1.0, 0.5]
    shifted, shifted_jacobian = spherical(x, origin=origin)
    np.testing.assert_array_equal(shifted, points + origin)
    np.testing.assert_array_equal(shifted_jacobian, jacobian)


def test_disabled_singular_counterterms_are_not_evaluated():
    ib = IntegrandBuilder()
    ctx = TriangleIntegrandContext(p1=np.zeros(4), p2=np.zeros(4))
    ctx.only_unsubtracted()
    combined = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.combined_result(), ib.get_args()), ctx
    )
    k = np.array([0.2, 0.3, 0.4])
    energy = np.sqrt(np.dot(k, k) + 1)
    expected = 6 / (4 * energy**2) / ((4 * np.pi) ** 3 * energy**3)
    assert combined.eval(k) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "centered,smooth,complex_distance",
    [(True, False, False), (False, True, False), (False, False, True)],
)
@pytest.mark.parametrize("jit", [False, True])
def test_counterterm_components(centered, smooth, complex_distance, jit):
    if jit and not jit_supported():
        pytest.skip("This machine does not allow executable JIT memory.")
    ib = IntegrandBuilder()
    ib.center_counterterm_region_at_origin = centered
    ib.smooth_mask = smooth
    ib.use_complex_dist = complex_distance
    ctx = TriangleIntegrandContext(masses=[0.4 - 0.04j] * 3)
    ctx.set_external_momenta(1, 3, 8)
    expressions = ib.components()
    slow = WrappedEvaluator(expressions, ib.get_args(), jit=False)
    combined = WrappedEvaluator(ib.combined_result(), ib.get_args(), jit=jit)
    args = ctx.get_args() + [
        np.array([[0.2, 0.3, 0.4], [0.4, -0.7, 1.2], [0.1, 0.3, -1.5]])
    ]
    expected = slow.evaluate(args)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(
        combined.evaluate(args),
        expected @ np.array([ctx.a, -ctx.b, ctx.c]),
        rtol=1e-10,
        atol=1e-14,
    )
    if jit:
        fast = WrappedEvaluator(expressions, ib.get_args(), jit=True)
        np.testing.assert_allclose(
            fast.evaluate(args), expected, rtol=1e-10, atol=1e-14
        )
