# Modernization checkpoint — 2026-09-17 (second pause)

Paused at the user's request. **This is a work-in-progress checkpoint, not a
numerically validated release.** Branch: `modernize-symbolica-marimo`.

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
   still needs its first import/numerical validation; do not assume those pass.
6. Do not edit `bootstrap.sh` while it runs: Bash may read a changed file offset.
   This caused an incidental `all: command not found` after an otherwise successful
   earlier sync. The saved script has no such command.

## Verified at pause

- Ruff lint and formatting pass for src/scripts/notebooks/tests.
- `git diff --check` passes.
- `marimo check --strict notebooks` passes outside the sandbox.
- Eight migrated notebook default-startup tests pass (long runs remain gated).
- The original `notebooks/thresh.py` study also executed completely through
  `app.run(defs={"run_study": SimpleNamespace(value=True)})` with the Agg backend.
  All four original configurations ran successfully; no figures were overwritten.
- Python lockfile check passed.
- The native bootstrap completed successfully on resume, including installation
  of the patched host and the editable project. No build remains running.
- Added an above-threshold subtracted integral/reference regression and a finite-
  difference check of the radial derivative. These tests have not run yet.
- **Numerical tests have not passed yet.** The previous full test attempt failed
  during collection due to the old host's JIT import failure and the initially
  empty package install. The rebuilt fixes above still need runtime verification.
- Full thesis scans/animations have not been rerun.

## Resume

1. **Start with the tests: the native rebuild is complete.** All downloaded
   trees and build artifacts remain in `.deps/`. Use `bash scripts/bootstrap.sh`
   only if setup needs to be recreated. If uv reuses a stale host wheel after
   changing native sources, explicitly rebuild with
   `uv sync --all-extras --reinstall-package oneloop-symbolica-host --reinstall-package triangler`.
2. Run `.venv/bin/python -m pytest -q` outside the sandbox. Symbolica's restricted
   license-instance check failed inside the sandbox; do not run Symbolica tests
   concurrently. Do not change machine security or licensing settings.
3. Resolve numerical/API failures, especially FunctionDefinition evaluation,
   lazy conditional handling of disabled singular counterterms, radial roots,
   analytic vacuum C0, numerical/reference agreement, and the new explorer startup.
   Check above-threshold counterterms in interpreter mode as well; current
   interpreter/JIT comparison tests skip when JIT is unavailable.
4. Validate at least a representative original study run and run the homotopy
   example. Review the converted study-cell structure for further improvements.
5. Rerun Ruff, marimo checks and lockfile checks, then update README/checkpoint
   with actual numerical test results and any remaining limitations.

The marimo asynchronous CLI checker stalled inside the sandbox; it completed
outside it. Notebook default-startup tests worked inside the sandbox.
The ignored old `OneLOopBridge/` and `evaluators/` directories were left untouched.
