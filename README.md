# Triangler

Numerical scalar triangle integrals with complex masses, using the Cross-Free
Family representation and threshold subtraction. The study notebooks reproduce
the calculations for *Regularising complex-valued thresholds in numerical
integration of loop integrals*.

## Setup

Requires Python 3.12+, uv, a Rust toolchain supporting edition 2024, a C/C++
compiler and the usual native build tools for GMP/MPFR. From the repository root:

```sh
bash scripts/bootstrap.sh
uv run marimo edit notebooks/triangle.py
```

The bootstrap downloads pinned dependencies into ignored `.deps/`, applies
oneloopmaster's upstream development patches, and builds **one shared
Symbolica/oneloopmaster Python kernel**. First compilation takes several minutes.
Subsequent `uv sync --all-extras` calls reuse the build.
Python dependencies are locked in `uv.lock`; `native/Cargo.lock` fixes the host's
Rust dependencies, and the build enforces `--locked`.

The small local `native/oneloop-lazy-jit.patch` delays upstream's manual SymJIT
cache initialization until that backend is requested. This permits native C0
evaluation on machines that prohibit executable JIT memory, without changing
integral formulas. Triangler probes JIT availability and uses Symbolica's
optimized interpreter when it is unavailable. `WrappedEvaluator(..., jit=False)`
also selects that mode explicitly; `jit=True` requires executable memory.

This uses the **Symbolica 3 development line**, not the PyPI Symbolica 2.2 wheel.
The pinned development checkout still reports an internal package version of
2.2.0. Revisions, rather than that version label, identify this environment:

| Component | Pinned source |
| --- | --- |
| oneloopmaster | `5c7fd5d865601689bcd4644ad46a4736e8ba1ecd` |
| Symbolica development | `fb845d34bda8ccf1fedef6544d3aa46dc24944e3` + oneloopmaster's patch |
| SymJIT | 2.24.1 release archive + oneloopmaster's patch |

Do not install a separate `symbolica` or `symbolica-community` wheel into this
environment: the `oneloop-symbolica-host` distribution owns `symbolica.core`.
The bootstrap removes the old `symbolica` distribution when upgrading an
existing environment. Symbolica's normal licensing requirements apply.

Upstream build details: [Python host](https://github.com/alphal00p/oneloopmaster/tree/5c7fd5d865601689bcd4644ad46a4736e8ba1ecd/python),
[dependency patches](https://github.com/alphal00p/oneloopmaster/blob/5c7fd5d865601689bcd4644ad46a4736e8ba1ecd/patches/README.md).

## Notebooks

All notebooks are plain Python marimo apps; Jupyter is no longer required.

- `triangle.py`: interactive mass/width controls, integrand plot and integration.
- `small_width.py`, `threshold_masses.py`, `anomalous_thresholds.py`: original numerical scans.
- `gl_comp.py`: comparison study, including the previously local notebook.
- `e_surface.py`, `newton_method.py`, `thresh.py`: geometry and root studies.
- `presentation.py`: thesis explanations and animations.

Open any with `uv run marimo edit notebooks/<name>.py`. Original studies have a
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

`triangler.reference` uses `symbolica.community.oneloop` from oneloopmaster.
Inputs are squared real invariants and squared complex masses with nonpositive
imaginary parts. Coefficients are ordered finite, simple pole, double pole.
The conversion to this project's normalization is `-1/(16*pi**2)`.
A divergent reference raises an error instead of dropping its Laurent poles.
`triangle_expressions()` exposes the analytic coefficients as native Symbolica
expressions in the same kernel.

oneloopmaster is a development implementation with documented coverage limits;
it is not a claim of complete Fortran parity. Consult its
[native audit](https://github.com/alphal00p/oneloopmaster/blob/5c7fd5d865601689bcd4644ad46a4736e8ba1ecd/NATIVE_RELEASE_AUDIT.md)
when using exceptional kinematics. The old local `OneLOopBridge/` and
`evaluators/` directories are unused; they are not tracked dependencies.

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

Validated on the pinned shared kernel: **29 passed, 4 skipped**. The skips require
executable JIT memory, unavailable on the validation machine; interpreter
counterterm tests still run. All nine marimo apps start successfully, and both
unsubtracted and above-threshold subtracted integrals agree with oneloopmaster
within the tested Monte Carlo uncertainties. The homotopy example and original
`thresh.py` study were executed; full thesis scans/animations were not rerun.

## License and credits

Project code: MIT. Symbolica has its own license. oneloopmaster is based on
Andreas van Hameren's OneLOop algorithms; credit
[OneLOop (2011)](https://doi.org/10.1016/j.cpc.2011.06.011) when using these results.
