"""Shape-aware access to Symbolica's numerical evaluation backends."""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from warnings import warn

import numpy as np
from symbolica import Expression

from .runtime import jit_supported
from .symbolic import function_definitions
from .symbolica_vectors import SymbolicaVec

EvaluationBackend = Literal["compiled", "jit", "interpreter"]


@lru_cache(maxsize=32)
def _build(expressions, parameters, jit):
    # Preserve complex branches and subnormal i0 prescriptions.
    return Expression.evaluator_multiple(
        expressions,
        parameters,
        functions=function_definitions(),
        n_cores=1,
        jit_compile=jit,
        jit_direct_translation=True,
        jit_optimization_level=2,
        jit_options={
            "fastmath": "false",
            "fast_complex": "false",
            "use_threads": "false",
            "use_simd": "true",
            "simd_branch": "false",
            "enable_simd512": "false",
        },
    )


def _compile_cpp(evaluator):
    with TemporaryDirectory(
        prefix="complex-triangle-", ignore_cleanup_errors=True
    ) as directory:
        build = Path(directory)
        return evaluator.compile(
            "integrand",
            str(build / "integrand.cpp"),
            str(build / "integrand.so"),
            "complex",
            inline_asm="none",
            native=False,
            compiler_flags=["-fno-fast-math"],
        )


def _try_backend(backend, operation, *args):
    try:
        return operation(*args)
    except BaseException as error:
        # Native Symbolica can report a Rust panic as a PyO3 BaseException.
        if not isinstance(error, Exception) and (
            type(error).__module__,
            type(error).__name__,
        ) != ("pyo3_runtime", "PanicException"):
            raise
        warn(
            f"{backend} evaluation unavailable ({error}). Using the interpreter.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


@lru_cache(maxsize=32)
def _select_backend(expressions, parameters, backend):
    if backend == "jit":
        if jit_supported():
            evaluator = _try_backend("jit", _build, expressions, parameters, True)
            if evaluator is not None:
                return evaluator, evaluator.evaluate_complex, "jit"
        else:
            warn(
                "JIT executable memory is unavailable. Using the interpreter.",
                RuntimeWarning,
                stacklevel=3,
            )

    evaluator = _build(expressions, parameters, False)
    if backend == "compiled":
        compiled = _try_backend("compiled", _compile_cpp, evaluator)
        if compiled is not None:
            return evaluator, compiled.evaluate, "compiled"

    return evaluator, evaluator.evaluate_complex, "interpreter"


class WrappedEvaluator:
    """Broadcast scalars/vectors and evaluate one or several expressions together.

    Shared subexpressions are optimized across outputs. Cached evaluators are
    keyed by expressions, ordered parameters, and the requested backend.
    """

    def __init__(
        self,
        expression,
        args,
        *,
        backend: EvaluationBackend | None = None,
        jit: bool | None = None,
    ):
        if backend is not None and jit is not None:
            raise ValueError("Pass either backend or jit.")
        if backend is None:
            backend = "compiled" if jit is None else "jit" if jit else "interpreter"
        if backend not in ("compiled", "jit", "interpreter"):
            raise ValueError("backend must be 'compiled', 'jit', or 'interpreter'.")

        self.expressions = (
            (expression,) if isinstance(expression, Expression) else tuple(expression)
        )
        if not self.expressions:
            raise ValueError("At least one output expression is required.")
        self.args = tuple(args)
        self._parameters = tuple(
            component
            for arg in self.args
            for component in (arg.values if isinstance(arg, SymbolicaVec) else (arg,))
        )
        if len(set(self._parameters)) != len(self._parameters):
            raise ValueError("Evaluator parameters must be unique.")
        self._use_backend(backend)

    def _use_backend(self, backend):
        self.evaluator, self._evaluate, self.backend = _select_backend(
            self.expressions, self._parameters, backend
        )

    @property
    def jit(self) -> bool:
        """Whether the active backend is Symbolica JIT."""
        return self.backend == "jit"

    def _flatten_vectors(self, args):
        columns = []
        for key, value in zip(self.args, args, strict=True):
            value = np.asarray(value)
            if isinstance(key, SymbolicaVec):
                if value.ndim == 0 or value.shape[-1] != len(key.values):
                    raise ValueError(
                        f"Expected a final vector axis of length {len(key.values)}."
                    )
                columns.extend(np.moveaxis(value, -1, 0))
            else:
                columns.append(value)
        if not columns:
            return np.empty((1, 0), dtype=np.complex128)
        return np.ascontiguousarray(
            np.stack(np.broadcast_arrays(*columns), axis=-1).reshape(-1, len(columns)),
            dtype=np.complex128,
        )

    def evaluate(self, args: Sequence):
        if len(args) != len(self.args):
            raise ValueError(f"Expected {len(self.args)} arguments, got {len(args)}.")
        values = self._flatten_vectors(args)
        if len(values) == 0:
            result = np.empty((0, len(self.expressions)), dtype=np.complex128)
        else:
            if self.backend == "interpreter":
                evaluated = self._evaluate(values)
            else:
                evaluated = _try_backend(self.backend, self._evaluate, values)
                if evaluated is None:
                    self._use_backend("interpreter")
                    evaluated = self._evaluate(values)
            result = np.asarray(evaluated, dtype=np.complex128).reshape(
                -1, len(self.expressions)
            )
        return result[:, 0] if len(self.expressions) == 1 else result
