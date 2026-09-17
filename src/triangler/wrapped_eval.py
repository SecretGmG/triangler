"""Shape-aware access to Symbolica's optimized, in-memory evaluators."""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from symbolica import Expression

from .runtime import jit_supported
from .symbolic import IMAG as IMAG
from .symbolic import REAL as REAL
from .symbolic import THETA as THETA
from .symbolic import function_definitions
from .symbolica_vectors import SymbolicaLorenzVec, SymbolicaVec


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


class WrappedEvaluator:
    """Broadcast scalars/vectors and evaluate one or several expressions together.

    Shared subexpressions are optimized across outputs. Cached evaluators are
    keyed by expressions and ordered parameters, never by a filename.
    """

    def __init__(
        self, expression, args, name="integrand", force_rebuild=False, *, jit=None
    ):
        self.expression = expression
        self.expressions = (
            (expression,) if isinstance(expression, Expression) else tuple(expression)
        )
        if not self.expressions:
            raise ValueError("At least one output expression is required.")
        self.args = tuple(args)
        if len(set(self.flat_args())) != len(self.flat_args()):
            raise ValueError("Evaluator parameters must be unique.")
        self.name = name
        self.jit = jit_supported() if jit is None else jit
        if self.jit and not jit_supported():
            raise RuntimeError("JIT executable memory is unavailable; use jit=False.")
        self.ensure_evaluator(force_rebuild)

    def flat_args(self):
        return [
            component
            for arg in self.args
            for component in (
                arg.values
                if isinstance(arg, (SymbolicaLorenzVec, SymbolicaVec))
                else (arg,)
            )
        ]

    def ensure_evaluator(self, force_rebuild=False):
        factory = _build.__wrapped__ if force_rebuild else _build
        self.evaluator = factory(self.expressions, tuple(self.flat_args()), self.jit)

    @staticmethod
    def flatten_vectors(args):
        columns = []
        for key, value in args.items():
            value = np.asarray(value)
            if isinstance(key, (SymbolicaLorenzVec, SymbolicaVec)):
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
        values = self.flatten_vectors(dict(zip(self.args, args, strict=True)))
        if len(values) == 0:
            result = np.empty((0, len(self.expressions)), dtype=np.complex128)
        else:
            result = np.asarray(
                self.evaluator.evaluate_complex(values), dtype=np.complex128
            )
            result = result.reshape(-1, len(self.expressions))
        return result[:, 0] if len(self.expressions) == 1 else result
