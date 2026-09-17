import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Gl comp

    Run the study explicitly. Monte Carlo scans and animations can take several
    minutes. Settings and calculations below execute together so mutable contexts,
    random generators, and plotting state cannot run out of order.
    """)
    return


@app.cell
def _(mo):
    run_study = mo.ui.run_button(label="Run study")
    run_study
    return (run_study,)


@app.cell
def _(mo, run_study):
    mo.stop(not run_study.value)
    from pathlib import Path

    import triangler

    image_dir = Path(triangler.__file__).resolve().parents[2] / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / "gl_comp").mkdir(parents=True, exist_ok=True)

    # Study section 2
    import numpy as np
    from matplotlib import pyplot as plt

    # Study section 3
    from triangler.context import TriangleIntegrandContext, TriangleIntegrandEvaluator
    from triangler.integrand_builder import IntegrandBuilder
    from triangler.wrapped_eval import WrappedEvaluator

    ctx = TriangleIntegrandContext()

    ib = IntegrandBuilder()
    ib.center_counterterm_region_at_origin = False
    ib.use_complex_dist = True

    evaluator = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.combined_result(), ib.get_args(), "gl_comp"), ctx
    )

    # Study section 4
    ctx.set_external_momenta(16, 16, 100)
    print(ctx.p1, ctx.p2)

    mass = 1 - 1e-10j
    ctx.masses = [mass, mass, mass]  # type: ignore

    ctx.subtraction_width = 10
    ctx.mask_width = 10

    # Study section 5
    evaluator.plot_threshold_subtraction((-30, 30), (-30, 30), 2, 0)
    plt.savefig(f"{image_dir}/gl_comp/variable_subtraction.png", dpi=300)
    plt.show()

    # Study section 6
    from symbolica import RandomNumberGenerator

    rng = RandomNumberGenerator(0, 0)

    # Study section 7
    from triangler.context import spherical
    from triangler.integrator import ComplexIntegrator

    ci = ComplexIntegrator(3)
    ctx.combined_integrand()
    print("My result:")
    print(ci.integrate(evaluator.eval, spherical, 50, 2_000, rng))
    print(f"OneLOop result = {ctx.get_reference()}")

    # Study section 8
    momentum = np.array([-4.270233167322303, 1.3874828635700442, -1.9595917942265426])

    ctx.only_unsubtracted()
    print(evaluator.eval(np.array([0.1, 0.2, 0.3])))
    ctx.only_counterterm()
    print(evaluator.eval(momentum))

    # Study section 9
    ratio = 2.3455866796767623e-7 / (0e0 + 1.0185942519620534e-7j)
    print(ratio)

    # Study section 10
    for mass in [
        0.5,
        1,
        1.5,
        2,
        2.5,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        80,
        90,
        100,
    ]:
        ctx.masses = [mass, mass, mass]  # type: ignore
        print(
            f"p1={ctx.p1}, p2={ctx.p2}, masses = {mass}, OneLOop result = {ctx.get_reference()}"
        )
        print(ctx.get_reference())
    return


if __name__ == "__main__":
    app.run()
