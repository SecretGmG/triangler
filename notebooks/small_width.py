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
    # Approaching zero width

    Compare centered, uncentered and variable subtraction as the imaginary part of the mass becomes small. The study plots integrands, numerical integrals and Monte Carlo uncertainties.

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

    image_dir = Path(__file__).resolve().parents[1] / "images" / "small_width"
    image_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from matplotlib import pyplot as plt

    masses = [0.4 * (1 - 0.01j)] * 3
    centered = triangle_integrand(
        masses,
        invariants=(1, 3, 8),
        counterterm_center="origin",
        subtraction_mask="interval",
        subtraction_width=2.5,
        integrated_mask="step",
    )
    uncentered = triangle_integrand(
        masses,
        invariants=(1, 3, 8),
        subtraction_mask="interval",
        subtraction_width=1,
        integrated_mask="step",
    )
    variable = triangle_integrand(
        masses,
        invariants=(1, 3, 8),
        subtraction_mask="disk",
        subtraction_width=1,
        integrated_mask="step",
    )

    mo.output.append(mo.md("## Integrand and counterterms"))

    centered.plot_threshold_subtraction((-3, 3), (-3, 3), 2, 0)
    plt.savefig(f"{image_dir}/centered_subtraction.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()

    uncentered.plot_threshold_subtraction((-3, 3), (-3, 3), 2, 0)
    plt.savefig(f"{image_dir}/uncentered_subtraction.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()

    variable.plot_threshold_subtraction((-3, 3), (-3, 3), 2, 0)
    plt.savefig(f"{image_dir}/variable_subtraction.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()

    from symbolica import RandomNumberGenerator

    rng = RandomNumberGenerator(0, 0)

    from complex_triangle.context import spherical
    from complex_triangle.integrator import ComplexIntegrator

    def integrate_over_masses(masses, triangle, title, epochs=100, steps=500):
        results = []
        for m in mo.status.progress_bar(masses, title=title, remove_on_exit=True):
            triangle.context.masses = [m, m, m]

            ci = ComplexIntegrator(3)
            results.append(ci.integrate(triangle, spherical, epochs, steps, rng))

        return results

    def reference_over_masses(masses):
        ctx = centered.context
        ref = []
        for m in masses:
            ctx.masses = [m, m, m]
            ref.append(ctx.get_reference())
        return np.array(ref)

    mass = 0.4
    sample_gammas = 0.1 * 0.0001 ** np.linspace(0, 1, 21)
    sample_masses = mass * (1 - 1j * sample_gammas)

    ref_gammas = 0.1 * 0.0001 ** np.linspace(0, 1, 50)
    ref_masses = mass * (1 - 1j * ref_gammas)

    mo.output.append(mo.md("## Width scan"))
    centered_res = integrate_over_masses(
        sample_masses, centered, "Centered subtraction"
    )
    uncentered_res = integrate_over_masses(
        sample_masses, uncentered, "Pole-centered interval"
    )
    variable_res = integrate_over_masses(sample_masses, variable, "Pole-centered disk")

    centered.context.only_unsubtracted()
    unsubtracted_res = integrate_over_masses(
        sample_masses, centered, "Unsubtracted integrand"
    )

    ref = reference_over_masses(ref_masses)
    ref_same_x = reference_over_masses(sample_masses)

    from complex_triangle.plot_util import plot_complex_integration_with_ref

    for name, results in (
        ("centered", centered_res),
        ("uncentered", uncentered_res),
        ("variable", variable_res),
        ("unsubtracted", unsubtracted_res),
    ):
        fig = plot_complex_integration_with_ref(
            results, ref_same_x, sample_gammas, ref, ref_gammas
        )
        axis = fig.axes[-1]
        axis.set(xscale="log", xlabel=r"$\gamma$")
        axis.invert_xaxis()
        fig.savefig(image_dir / f"integration_{name}.png", dpi=300)
        mo.output.append(fig)
        plt.close(fig)

    for results, label, marker in (
        (unsubtracted_res, "without subtraction", "o"),
        (centered_res, "centered", "x"),
        (uncentered_res, "sliver", "."),
    ):
        plt.scatter(
            sample_gammas, [r.rsd() for r in results], label=label, marker=marker
        )
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.yscale("log")
    plt.xlabel("$\\gamma$")
    plt.ylabel("RSD")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{image_dir}/rsd.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()
    return


if __name__ == "__main__":
    app.run()
