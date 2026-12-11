# Complex Triangle

Numerical scalar triangle integrals with complex masses, using the Cross-Free
Family representation and threshold subtraction. The study notebooks reproduce
the calculations for *Regularising complex-valued thresholds in numerical
integration of loop integrals*.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Install the published
Symbolica 3 wheel and all notebook dependencies:

```sh
bash scripts/notebooks.sh notebooks/triangle.py
```

The launcher installs the dependencies from `uv.lock`, including the published
Symbolica wheel with its integrated OneLOop implementation. Symbolica's normal
licensing requirements apply.

Complex Triangle uses Symbolica's optimized interpreter when executable JIT memory is
unavailable. `WrappedEvaluator(..., jit=False)` selects that mode explicitly;
`jit=True` requires executable memory.

## Notebooks

All notebooks are plain Python marimo apps; Jupyter is no longer required.

Suggested tour:

| Notebook | What to explore |
| --- | --- |
| `triangle.py` | Start here: reactive mass/width controls, integrand plot and numerical/reference comparison. |
| `thresh.py` | Quick one-dimensional examples of poles and local counterterm subtraction. |
| `e_surface.py` | The three-dimensional geometry of a threshold surface. |
| `small_width.py` | How subtraction performs as the imaginary mass approaches zero. |
| `threshold_masses.py` | Mass scans and threshold-check strategies. |
| `anomalous_thresholds.py` | More challenging threshold kinematics. |
| `gl_comp.py` | Comparison of subtraction and integration choices. |
| `newton_method.py` | Root finding in the complex plane and animation frames. |
| `presentation.py` | Full thesis walkthrough with derivations and animations. |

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
`(p1², p2², (p1 + p2)²)` for a valid center-of-momentum configuration. The
input momenta are Cartesian spatial vectors with shape `(..., 3)`. The
complex output has shape `(...,)` and represents the integrand with respect to
`d³k`, so include the Jacobian when changing variables. The callable accepts
momenta in the original loop routing even when you set a custom
`counterterm_origin=(x, y, z)` for its radial directions.

The default local subtraction window follows the real part of each radial
pole `r_star`. The default `subtraction_width` is half the center-of-momentum
energy, `sqrt((p1 + p2)²) / 2`. With `subtraction_mask="disk"`, the half-width is
`sqrt(subtraction_width**2 - Im(r_star)**2)`. The window is empty when
`abs(Im(r_star)) >= subtraction_width`. The analytic addback is smeared with a
Gaussian in the radial coordinate, with standard deviation equal to
`subtraction_width` by default.

Use `counterterm_center="origin"` to center the radial window at
`counterterm_origin`, and `subtraction_mask="interval"` to keep the full
half-width at any pole imaginary part. Choose `integrated_mask="step"` for a
step mask. Set `integrated_width` to override the Gaussian standard deviation
or the step mask's half-width. Use `subtract=False` for the unsubtracted
integrand and `jit=False` to select the optimized interpreter explicitly.

Zero-width and massless propagators can be used for infrared-finite kinematics.
At the single point `counterterm_origin`, the callable uses the unsubtracted
value because the radial direction is undefined. Infrared-divergent kinematics
require a separate treatment.

The same callable works with the package's VEGAS integrator.

```python
from complex_triangle.context import spherical
from complex_triangle.integrator import ComplexIntegrator

result = ComplexIntegrator(3).integrate(integrand, spherical, 10, 3000)
print(result)
print(integrand.context.get_reference())
```

For explicit external four-momenta or custom symbolic expressions, use
`TriangleIntegrandContext` and `TriangleIntegrandEvaluator` from
`complex_triangle.context`. `IntegrandBuilder` exposes centered and sliver regions,
Gaussian and step masks, complex-distance bounds, and per-sample threshold
checks. `builder.components()` returns the three expressions for joint evaluation.

Expressions use native absolute values, conjugation and conditional branches.
On-shell energies use a shared, non-inlined `FunctionDefinition`, so pole
substitutions do not repeatedly expand the energy formula. Surfaces reuse
immutable symbolic vectors. Symbolica
optimizes expressions together, sharing repeated work; evaluators are cached
in memory by expression and parameter order. There is no generated C++/shared
library cache or working-directory-dependent compilation. Disabled terms are
conditional so an irrelevant singular counterterm does not contaminate an
unsubtracted evaluation. Complex fast-math is disabled to retain branch choices.

The complex VEGAS integrator trains on the magnitude by default and retains
separate real, imaginary and absolute estimates. Non-finite samples raise an
error instead of being silently discarded. Results expose `complex_result()`,
`err_abs()`, `relative_abs_err()` (relative to the integral of the magnitude),
and `rsd()`.

## Reference integrals

`complex_triangle.reference` uses [`symbolica.community.hepkit.oneloop`](https://symbolica.io/docs/python_api/community/hepkit/oneloop/)
from the published Symbolica package.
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
