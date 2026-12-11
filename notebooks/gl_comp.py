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
    # Subtraction comparison

    Compare subtraction and integration choices in the original comparison study, including numerical estimates and analytic references.

    Press **Run study** to execute the calculations. Settings are editable below.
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

    from complex_triangle import triangle_integrand

    image_dir = Path(__file__).resolve().parents[1] / "images" / "gl_comp"
    image_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from matplotlib import pyplot as plt

    evaluator = triangle_integrand(
        masses=[1 - 1e-10j] * 3,
        invariants=(16, 16, 100),
        subtraction_mask="disk",
        subtraction_width=10,
        integrated_mask="step",
    )
    ctx = evaluator.context

    evaluator.plot_threshold_subtraction((-30, 30), (-30, 30), 2, 0)
    plt.savefig(f"{image_dir}/variable_subtraction.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()

    from symbolica import RandomNumberGenerator

    rng = RandomNumberGenerator(0, 0)

    from complex_triangle.context import spherical
    from complex_triangle.integrator import ComplexIntegrator

    ci = ComplexIntegrator(3)
    ctx.combined_integrand()
    with mo.status.spinner(title="Integrating the subtracted triangle"):
        result = ci.integrate(evaluator, spherical, 50, 2_000, rng)
    reference = ctx.get_reference()
    mo.output.append(
        mo.md(f"""
        ## Integral comparison

        | Estimate | Real | Imaginary |
        | --- | ---: | ---: |
        | Numerical | {result.real_avg:.6g} ± {result.real_err:.2g} | {result.imag_avg:.6g} ± {result.imag_err:.2g} |
        | OneLOop | {reference.real:.6g} | {reference.imag:.6g} |

        {result.nr_iters():,} samples · Relative absolute error {result.relative_abs_err():.2%}
        """)
    )

    momentum = np.array([-4.270233167322303, 1.3874828635700442, -1.9595917942265426])

    ctx.only_unsubtracted()
    unsubtracted = complex(evaluator([0.1, 0.2, 0.3]))
    ctx.only_counterterm()
    counterterm = complex(evaluator(momentum))

    ratio = 2.3455866796767623e-7 / (0e0 + 1.0185942519620534e-7j)
    mo.output.append(
        mo.accordion(
            {
                "Pointwise diagnostics": mo.md(f"""
                - External four-momenta: `{ctx.p1}` and `{ctx.p2}`
                - Unsubtracted integrand at `[0.1, 0.2, 0.3]`: `{unsubtracted:.6g}`
                - Counterterm at `{momentum}`: `{counterterm:.6g}`
                - Stored comparison ratio: `{ratio:.6g}`
                """)
            }
        )
    )

    reference_rows = []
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
        reference = ctx.get_reference()
        reference_rows.append(
            {"Mass": mass, "Real": reference.real, "Imaginary": reference.imag}
        )
    mo.output.append(
        mo.ui.table(
            reference_rows,
            label="OneLOop reference by mass",
            selection=None,
            show_data_types=False,
            format_mapping={"Real": "{:.6g}".format, "Imaginary": "{:.6g}".format},
        )
    )
    return


if __name__ == "__main__":
    app.run()
