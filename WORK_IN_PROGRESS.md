# Modernization validation — 2026-09-17

Implementation and representative numerical validation are complete on branch
`modernize-symbolica-marimo`. This is not a rerun of all thesis scans.

## Requested scope and decisions

Modernize the repository: marimo instead of ipynb, rewrite expression generation
using modern Symbolica, replace OneLOopBridge with alphal00p/oneloopmaster,
streamline dependencies and package layout. The user specifically steered toward
**Symbolica 3 development**, rather than published Symbolica 2.2.

Pre-existing changes were present in `src/integrator.py`, `scripts/homotopy.py`,
`notebooks/threshold_masses.ipynb`, and untracked `notebooks/gl_comp.ipynb`.
Those inputs were incorporated into the migrated files, including the integrator's
absolute-value statistics. Notebook source was retained and formatted; stored
Jupyter outputs were stripped during migration. Old tracked notebooks remain
recoverable from Git history. The untracked comparison notebook's source is now
`notebooks/gl_comp.py`.

## Implemented

- Installable `src/triangler` package; direct dependencies and refreshed `uv.lock`.
- Eight migrated study apps plus new reactive `notebooks/triangle.py` explorer.
  Long original workflows execute sequentially behind a Run study button.
- Shared Symbolica/oneloopmaster Python host with pinned revisions and upstream
  patches in ignored `.deps/`; `scripts/bootstrap.sh` reproduces setup.
- Rust dependencies locked in `native/Cargo.lock`, with `--locked` builds.
- Native Symbolica conjugation, absolute value and conditionals; shared non-inlined
  on-shell `FunctionDefinition`; in-memory evaluators keyed by expressions and
  parameter order; bounded symbolic memoization and joint component evaluation.
- oneloopmaster numeric C0 and symbolic coefficients in `triangler.reference`.
- Immutable symbolic vectors, independent context defaults, strict sample/argument
  checks, non-finite integration errors instead of silently dropping samples,
  preserved plotting coefficients, plotting-axis and contour-grid fixes.
- Updated homotopy evaluator API and convergence handling.
- Regression tests and rewritten README.

## Build/runtime findings

1. Published Symbolica is 2.2.0, but oneloopmaster uses the development revision
   `fb845d34bda8ccf1fedef6544d3aa46dc24944e3`, still internally versioned 2.2.0.
   oneloopmaster is pinned at `5c7fd5d865601689bcd4644ad46a4736e8ba1ecd`.
2. Downloaded dependency trees need isolated Git roots before `git apply`;
   otherwise Git finds this parent repository and silently skips their patches.
   The bootstrap now handles this.
3. A full shared-host build succeeded, taking about 12 minutes. However, its
   import failed because SymJIT makes aligned **heap** allocations executable,
   which this machine denies. Anonymous mmap executable memory works, so a
   generic mmap capability probe is insufficient.
4. Added `native/oneloop-lazy-jit.patch` to postpone upstream manual JIT-cache
   initialization until explicitly requested. Native OneLOop formulas are unchanged.
   `triangler.runtime.jit_supported()` probes aligned heap memory in an isolated
   subprocess and returns False here. Wrapped evaluators and homotopy select the
   Symbolica interpreter automatically; explicit JIT tests skip when unsupported.
5. **The rebuild incorporating the lazy-JIT patch completed successfully before
   the second pause**, taking 11 minutes 43 seconds. The updated shared host and
   editable triangler package were both installed successfully. The earlier
   editable package had been empty because its build raced the source migration;
   the bootstrap now explicitly reinstalls triangler. The rebuilt environment
   now passes import and numerical validation (see below).
6. Do not edit `bootstrap.sh` while it runs: Bash may read a changed file offset.
   This caused an incidental `all: command not found` after an otherwise successful
   earlier sync. The saved script has no such command.

## Final validation

- Ruff lint and formatting pass for src/scripts/notebooks/tests.
- `git diff --check` passes.
- `marimo check --strict notebooks` passes outside the sandbox.
- All nine marimo app default-startup tests pass (long runs remain gated),
  including the reactive explorer's compiled integrand and native reference.
- The original `notebooks/thresh.py` study also executed completely through
  `app.run(defs={"run_study": SimpleNamespace(value=True)})` with the Agg backend.
  All four original configurations ran successfully; no figures were overwritten.
- Python lockfile check passed.
- The native bootstrap completed successfully on resume, including installation
  of the patched host and the editable project. No build remains running.
- **29 tests passed, 4 skipped** in the rebuilt environment. Skips are exclusively
  JIT-dependent checks because this machine prohibits executable heap memory.
- Unsubtracted and above-threshold subtracted numerical integrals agree with
  oneloopmaster within their tested Monte Carlo uncertainties. Analytic vacuum
  C0, native symbolic coefficients, NumPy CFF values, radial roots and finite-
  difference derivatives also pass.
- Interpreter tests cover centered, Gaussian-sliver and complex-distance
  counterterms, combined/component consistency and disabled singular terms.
- The homotopy example runs; two solutions satisfy the original square-root
  equation. Its report now excludes the other square-root branches introduced
  by polynomial lifting. Regression tests cover this and unfinished paths.
- Full thesis scans/animations have not been rerun.

## Reproduction and remaining limitations

1. **The native rebuild is complete.** All downloaded
   trees and build artifacts remain in `.deps/`. Use `bash scripts/bootstrap.sh`
   only if setup needs to be recreated. If uv reuses a stale host wheel after
   changing native sources, explicitly rebuild with
   `uv sync --all-extras --reinstall-package oneloop-symbolica-host --reinstall-package triangler`.
2. Run `.venv/bin/python -m pytest -q` outside the sandbox. Symbolica's restricted
   license-instance check failed inside the sandbox; do not run Symbolica tests
   concurrently. Do not change machine security or licensing settings.
3. Run the four skipped JIT checks on a machine that permits executable heap
   memory before relying on JIT-specific behavior; do not weaken system security.
4. Full thesis scans and animation exports remain optional, long-running
   scientific reproduction work. Existing studies retain sequential, gated cells
   to preserve their mutation order; the new explorer is reactive.

The marimo asynchronous CLI checker stalled inside the sandbox; it completed
outside it. Notebook default-startup tests worked inside the sandbox.
The ignored old `OneLOopBridge/` and `evaluators/` directories were left untouched.
