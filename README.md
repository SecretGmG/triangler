# Triangler

Numerical scalar triangle integrals with complex masses, using the Cross-Free
Family representation and threshold subtraction. The study notebooks reproduce
the calculations for *Regularising complex-valued thresholds in numerical
integration of loop integrals*.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Install the published
Symbolica 3 wheel and all notebook dependencies:

```sh
bash scripts/bootstrap.sh
bash scripts/notebooks.sh notebooks/triangle.py
```

For a minimal installation without optional 3D visualization, use `uv sync`.
Python dependencies, including Symbolica, are locked in `uv.lock`. No separate
OneLOop checkout, Rust toolchain or local native build is required. The bootstrap
also removes the retired `oneloop-symbolica-host` distribution when upgrading an
existing environment, because it conflicts with the official Symbolica package.
Symbolica's normal licensing requirements apply.

Triangler uses Symbolica's optimized interpreter when executable JIT memory is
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

The optional `visualization` extra supplies PyVista for the 3D studies and is
installed by the bootstrap. For a minimal installation after bootstrapping, use
`uv sync`; numerical integrations and matplotlib plots do not require PyVista.

## Python API

```python
from triangler.context import TriangleIntegrandContext, TriangleIntegrandEvaluator, spherical
from triangler.integrand_builder import IntegrandBuilder
from triangler.integrator import ComplexIntegrator
from triangler.wrapped_eval import WrappedEvaluator

context = TriangleIntegrandContext(masses=[2 - 0.1j] * 3)
context.set_external_momenta(0.1, 0.2, 1.0)
builder = IntegrandBuilder()
evaluator = WrappedEvaluator(builder.unsubtracted(), builder.get_args())
triangle = TriangleIntegrandEvaluator(evaluator, context)
result = ComplexIntegrator(3).integrate(triangle.eval, spherical, 10, 3000)
print(result)
print(context.get_reference())
```

`builder.combined_result()` includes subtraction and the smeared integrated
counterterm. Builder options select centered/sliver regions, Gaussian/step
masks, complex-distance bounds and per-sample threshold checks.
`builder.components()` returns three expressions for joint evaluation.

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

`triangler.reference` uses [`symbolica.community.hepkit.oneloop`](https://symbolica.io/docs/python_api/community/hepkit/oneloop/)
from the published Symbolica package.
Inputs are squared real invariants and squared complex masses with nonpositive
imaginary parts. Coefficients are ordered finite, simple pole, double pole.
The conversion to this project's normalization is `-1/(16*pi**2)`.
A divergent reference raises an error instead of dropping its Laurent poles.
`triangle_expressions()` exposes the analytic coefficients as native Symbolica
expressions in the same kernel.

## Checks

```sh
uv run pytest
uv run ruff check src scripts notebooks tests
uv run ruff format --check src scripts notebooks tests
uv run marimo check --strict notebooks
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
