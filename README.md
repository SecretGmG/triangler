# Complex Triangle

Numerical evaluation of scalar triangle integrals with complex masses using
the Cross-Free Family (CFF) representation. The implementation and studies
accompany Cedric Sigrist's thesis, [*Regularizing complex-valued thresholds in
numerical integration of loop integrals*](docs/thesis.pdf) (February 2026).

## Method

The CFF representation (§2.2) expresses the triangle as a spatial loop
integral. The zeros of the energy denominators are the **E-surfaces** (§3).
Along each radial line `k = k₀ + r k̂`, the evaluator finds the complex
threshold poles `r*`, subtracts their local pole terms, and adds back the
analytic radial integral of the counterterms (§4). The returned integrand is
the combined expression in Eq. (4.25), ready for numerical integration over
the spatial loop momentum.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Install the published
Symbolica 3 wheel and all notebook dependencies:

```sh
bash scripts/notebooks.sh notebooks/triangle.py
```

The launcher installs the dependencies from `uv.lock`, including the published
Symbolica wheel with its integrated OneLOop implementation. Symbolica's normal
licensing requirements apply.

Complex Triangle defaults to `backend="compiled"`, which uses [Symbolica's C++
compiler path](https://symbolica.io/docs/python_api/Evaluator/) to build and load
a shared library. The library is cached in `$XDG_CACHE_HOME/complex-triangle`
(`~/.cache/complex-triangle` by default), so later Python processes load it
without compiling again. Delete that directory to force a rebuild. Choose
`backend="jit"` for
Symbolica's in-memory JIT or `backend="interpreter"` for its optimized interpreter.
If the selected accelerated backend fails, the package warns and switches
directly to the interpreter. Read `integrand.backend` for the active backend.

## Notebooks

All notebooks are plain Python marimo apps; Jupyter is no longer required.

Suggested tour:

| Notebook | What to explore | Thesis |
| --- | --- | --- |
| [triangle.py](notebooks/triangle.py) | Interactive triangle integrand and OneLOop comparison | §§4–5 |
| [thresh.py](notebooks/thresh.py) | One-dimensional poles and local counterterms | §4.1 |
| [e_surface.py](notebooks/e_surface.py) | Three-dimensional E-surface geometry | §3.3, Fig. 3.1 |
| [small_width.py](notebooks/small_width.py) | Subtraction as the imaginary part of the mass approaches zero | §6.1 |
| [threshold_masses.py](notebooks/threshold_masses.py) | E-surface existence checks across a real-mass scan | §§3.1.1, 6.2 |
| [anomalous_thresholds.py](notebooks/anomalous_thresholds.py) | Contact of two E-surfaces and the anomalous-threshold scan | Appendix C |
| [gl_comp.py](notebooks/gl_comp.py) | Additional comparison of subtraction choices | §4 |
| [newton_method.py](notebooks/newton_method.py) | Newton basins for complex radial roots | Appendix D |
| [presentation.py](notebooks/presentation.py) | Walkthrough of the derivations and geometry | §§2–4 |

Browse all notebooks with `bash scripts/notebooks.sh`. The launcher releases
a kernel 30 seconds after its browser tab disconnects, so closed notebooks do not retain a
restricted Symbolica instance. With a restricted license, keep only one
Symbolica notebook running at a time; close the previous tab before opening
another, then allow 30 seconds for its kernel to stop. Brief disconnects and
refreshes within that window preserve the session.

Open any with `bash scripts/notebooks.sh notebooks/<name>.py`. Original studies have a
**Run study** button: their stateful calculations run in sequence within one
cell. This preserves context mutations and random-number ordering. The new
triangle explorer separates its controls and computations reactively.
Study settings remain editable in the Python source. Long scans and animation
exports can take minutes. Figures are written to the repository's `images/`
directory, independently of the working directory.

The notebook launcher installs the notebook and visualization extras. Install
`complex-triangle[plotting]` if you only need the package's Matplotlib helpers.

## Python API

From a checkout, install the numerical package with `python -m pip install .`.
It requires NumPy and Symbolica. For a Python 3.12+ project using uv, run
`uv add /path/to/checkout`.

```python
from complex_triangle import triangle_integrand

integrand = triangle_integrand(
    masses=[0.4 - 0.04j] * 3,
    invariants=(1.0, 3.0, 8.0),
)
print(integrand([0.2, 0.3, 0.4]))
print(integrand([[0.2, 0.3, 0.4], [0.4, -0.7, 1.2]]))
```

Supply three propagator masses before squaring and the squared invariants
`(p1², p2², (p1 + p2)²)` to construct kinematics in the center-of-momentum
frame. To use a specific frame, supply the two independent external
four-momenta as `momenta=(p1, p2)` instead. Each has components
`(E, px, py, pz)`, and the third external momentum is fixed by momentum
conservation.

```python
integrand = triangle_integrand(
    masses=[0.6 - 0.03j] * 3,
    momenta=((6.0, 31**0.5, 0.0, 0.0), (0.0, 0.0, 3.0, 0.0)),
)
print(integrand([2.0, 0.3, 0.4]))
```

The input loop momenta are Cartesian spatial vectors with shape `(..., 3)`. The
complex output has shape `(...,)` and represents the integrand with respect to
`d³k`, so include the Jacobian when changing variables. The callable uses the
frame and loop routing of the supplied momenta.

The thesis denotes the real center of the local subtraction window by `μ`
and its radial half-width by `λ` (§4.1). In the default variable-width
sliver, `μ = Re(r_star)` and `λ` shrinks as the pole moves off the real axis.
The package's default `subtraction_width` is half the center-of-momentum
energy, `sqrt((p1 + p2)²) / 2`, for timelike total momentum. Otherwise it is
half the largest scale from the absolute squared invariants, with a mass scale
fallback if they all vanish. With `subtraction_mask="disk"`, the half-width is
`sqrt(subtraction_width**2 - Im(r_star)**2)`. The window is empty when
`abs(Im(r_star)) >= subtraction_width`. The analytic addback is smeared with a
Gaussian in the radial coordinate, with standard deviation equal to
`subtraction_width` by default. This Gaussian is the scaling function
`g_exp` in §4.3, normalized with the radial measure `r² dr`. The thesis writes
its width parameter as `Λ`, where `Λ = sqrt(2) × integrated_width`.

Use `counterterm_center="origin"` to center the radial window at
`counterterm_origin`, and `subtraction_mask="interval"` to keep the full
half-width at any pole imaginary part. Choose `integrated_mask="step"` for a
step mask. Set `integrated_width` to override the Gaussian standard deviation
or the step mask's half-width. Use `subtract=False` for the unsubtracted
integrand. The existing `jit=True` and `jit=False` arguments select JIT and the
interpreter, respectively, when `backend` is omitted.

Zero-width and massless propagators can be used for infrared-finite kinematics.
At the single point `counterterm_origin`, the callable uses the unsubtracted
value because the radial direction is undefined. Infrared-divergent kinematics
require a separate treatment.

### Automatic subtraction origin

The origin `k₀` in Eq. (4.6) sets the point from which the evaluator casts radial
lines. The subtraction-window center `μ` is a scalar position along each line.

Appendix C of the thesis locates a contact point for a **scan**. Choose the
two facing E-surface roots along the z-axis, bisect the scan parameter until
they coincide, and reuse that point as the radial origin across the scan.
`ThresholdFinder.find_origin` implements that procedure. The anomalous-threshold
notebook reproduces the thesis result at `sqrt(p2²) ≈ 201.904892331` GeV, with
the origin at `z ≈ 37.43245959` GeV.

For a single kinematic point, the constructor applies the same requirement
using the real-mass E-surfaces. It keeps zero if zero is inside all active
surfaces or if there are no active surfaces. Otherwise it searches the line or
plane of the propagator offsets for the point minimizing the largest ratio
`(E_i + E_j) / abs(q_i⁰ - q_j⁰)` among active pairs. A ratio below one means
the point is inside that surface. If one surface is disjoint from an
overlapping pair, the constructor can choose a common interior point for the
pair. If no common interior is available, it uses the point of closest approach
in this normalized-energy measure.

Inspect the choice with `integrand.context.origin[1:]` or pass a fixed origin
with `counterterm_origin=(x, y, z)`.

### Integration and lower-level access

The VEGAS wrapper uses the hemisphere and signed radial variable from §5.1.
Center the sampling map on `k₀` so its Jacobian uses the same radius as the
counterterm.

```python
from functools import partial

from complex_triangle.context import spherical
from complex_triangle.integrator import ComplexIntegrator

sample = partial(spherical, origin=integrand.context.origin[1:])
result = ComplexIntegrator(3).integrate(integrand, sample, 10, 3000)
print(result)
print(integrand.context.get_reference())
```

For custom symbolic expressions, use
`TriangleIntegrandContext` and `TriangleIntegrandEvaluator` from
`complex_triangle.context`. `IntegrandBuilder` exposes centered and sliver regions,
Gaussian and step masks, complex-distance bounds, and per-sample threshold
checks. `builder.components()` returns the three expressions for joint evaluation.

Expressions use native absolute values, conjugation and conditional branches.
On-shell energies use a shared, non-inlined `FunctionDefinition`, so pole
substitutions do not repeatedly expand the energy formula. Surfaces reuse
immutable symbolic vectors. Symbolica
optimizes expressions together, sharing repeated work. Evaluators are cached
in memory by expression, parameter order, and backend. Compiled builds use
temporary files. Disabled terms are
conditional so an irrelevant singular counterterm does not contaminate an
unsubtracted evaluation. Complex fast-math is disabled to retain branch choices.

As in §5.1, VEGAS trains on the integrand magnitude by default and estimates the
real and imaginary components separately. It also estimates the integral of
the magnitude. `err_abs()` combines the component standard errors in
quadrature. `relative_abs_err()` divides that error by the estimated integral
of the magnitude, and the current notebooks plot `rsd()`, which multiplies
that ratio by `sqrt(N)` for `N` samples. This spells out the repository's
convention alongside the thesis's shorthand in Eq. (5.1).

## Reference integrals

`complex_triangle.reference` uses [`symbolica.community.hepkit.oneloop`](https://symbolica.io/docs/python_api/community/hepkit/oneloop/)
from the published Symbolica package.
This provides the OneLOop comparison used in §5.2. The thesis accessed OneLOop
through OneLOopBridge (Appendix B).
Inputs are squared real invariants and squared complex masses with nonpositive
imaginary parts. Coefficients are ordered finite, simple pole, double pole.
The conversion to this project's normalization is `-1/(16*pi**2)`.
A divergent reference raises an error instead of dropping its Laurent poles.
`triangle_expressions()` exposes the analytic coefficients as native Symbolica
expressions in the same kernel.

## Checks

```sh
uv run --all-extras pytest
uv run ruff check src scripts notebooks tests
uv run ruff format --check src scripts notebooks tests
uv run --all-extras marimo check --strict notebooks
uv run python scripts/homotopy.py
```

Tests cover symbolic vector operations, complex branches, batch broadcasting,
CFF values against a NumPy formula, radial roots, VEGAS error estimates, analytic
vacuum C0 values and a numerical integration/reference comparison.
Run Symbolica checks sequentially when using a restricted license.

The tests execute notebook defaults without starting the long scans or animation
exports. Full study runs are opt-in through each notebook's **Run study** button.
JIT-dependent tests skip on machines that prohibit executable memory.

## License and credits

Project code: MIT. Symbolica has its own license. Symbolica Community OneLOop implements
Andreas van Hameren's OneLOop algorithms; credit
[OneLOop (2011)](https://doi.org/10.1016/j.cpc.2011.06.011) when using these results.
