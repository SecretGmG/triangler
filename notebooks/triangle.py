import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from triangler.context import (
        TriangleIntegrandContext,
        TriangleIntegrandEvaluator,
        spherical,
    )
    from triangler.integrand_builder import IntegrandBuilder
    from triangler.integrator import ComplexIntegrator
    from triangler.wrapped_eval import WrappedEvaluator

    return (
        ComplexIntegrator,
        IntegrandBuilder,
        TriangleIntegrandContext,
        TriangleIntegrandEvaluator,
        WrappedEvaluator,
        mo,
        np,
        plt,
        spherical,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Complex triangle
    Explore the CFF integrand and threshold subtraction using Symbolica 3
    evaluators. The reference comes from Symbolica Community’s integrated OneLOop C0.

    The external invariants are $p_1^2=1$, $p_2^2=3$, $(p_1+p_2)^2=8$.
    """)
    return


@app.cell
def _(mo):
    mass = mo.ui.slider(0.2, 3.0, step=0.05, value=0.4, label="Mass")
    width = mo.ui.slider(-5, -1, step=0.25, value=-2, label="log₁₀(relative width)")
    radius = mo.ui.slider(0.2, 5.0, step=0.1, value=1.0, label="Subtraction radius")
    samples = mo.ui.number(
        start=100, stop=100000, step=100, value=2000, label="Samples per epoch"
    )
    integrate = mo.ui.run_button(label="Integrate (10 epochs)")
    mo.vstack([mass, width, radius, samples, integrate])
    return integrate, mass, radius, samples, width


@app.cell
def _(IntegrandBuilder, WrappedEvaluator):
    builder = IntegrandBuilder()
    builder.center_counterterm_region_at_origin = False
    builder.smooth_mask = True
    compiled = WrappedEvaluator(builder.combined_result(), builder.get_args())
    return (compiled,)


@app.cell
def _(
    TriangleIntegrandContext,
    TriangleIntegrandEvaluator,
    compiled,
    mass,
    radius,
    width,
):
    context = TriangleIntegrandContext(
        masses=[mass.value * (1 - 1j * 10**width.value)] * 3
    )
    context.set_external_momenta(1, 3, 8)
    context.subtraction_width = radius.value
    context.mask_width = radius.value
    triangle = TriangleIntegrandEvaluator(compiled, context)
    return (triangle,)


@app.cell
def _(np, plt, triangle):
    _z = np.linspace(-4, 4, 401)
    _points = np.column_stack([np.full_like(_z, 0.1), np.zeros_like(_z), _z])
    _values = triangle.eval(_points)
    _figure, _axis = plt.subplots()
    _axis.plot(_z, _values.real, label="Real")
    _axis.plot(_z, _values.imag, label="Imaginary")
    _axis.set(xlabel="k_z", ylabel="Subtracted integrand + smeared counterterm")
    _axis.legend()
    _figure
    return


@app.cell
def _(mo, triangle):
    reference = triangle.context.get_reference()
    mo.md(f"Symbolica Community OneLOop reference: **{reference:.8g}**")
    return (reference,)


@app.cell
def _(
    ComplexIntegrator,
    integrate,
    mo,
    reference,
    samples,
    spherical,
    triangle,
):
    mo.stop(not integrate.value)
    result = ComplexIntegrator(3).integrate(
        triangle.eval, spherical, 10, int(samples.value)
    )
    mo.md(f"""Numerical: {result.complex_result():.8g} ± {result.err_abs():.2g}

    Reference: {reference:.8g}

    Samples: {result.nr_iters():,}
    """)
    return


if __name__ == "__main__":
    app.run()
