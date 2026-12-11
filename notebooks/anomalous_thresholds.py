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
    # Anomalous thresholds

    Scan challenging kinematics near anomalous thresholds and compare numerical integrals with the integrated OneLOop reference.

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

    image_dir = Path(__file__).resolve().parents[1] / "images" / "anomalous"
    image_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    import numpy as np

    # do this to trigger the banner here so it doesn't get in the way later
    import symbolica as sb

    from complex_triangle.context import (
        ThresholdFinder,
        TriangleIntegrandContext,
        TriangleIntegrandEvaluator,
        spherical,
    )
    from complex_triangle.integrand_builder import IntegrandBuilder
    from complex_triangle.integrator import ComplexIntegrator
    from complex_triangle.wrapped_eval import WrappedEvaluator

    rng = sb.RandomNumberGenerator(42, 0)

    ctx = TriangleIntegrandContext()

    ib = IntegrandBuilder()
    ib.center_counterterm_region_at_origin = False
    ib.smooth_mask = True

    ctx.subtraction_width = 10
    ctx.mask_width = 10

    full_integrand = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.combined_result(), ib.get_args()), ctx
    )

    IMAG = 0

    def set_anomalous_configuration(p2):
        s = 350**2  # GeV
        p12 = 120**2  # GeV
        top_mass = 172.52 - 1j * IMAG  # GeV
        bottom_mass = 4.18 - 1j * IMAG  # GeV
        ctx.masses = [top_mass, bottom_mass, top_mass]  # type : ignore
        ctx.set_external_momenta(p12, p2**2, s)

    finder = ThresholdFinder(ctx, (0, 1), (0, 2), 0, 1)
    AT = finder.find_threshold(set_anomalous_configuration, 190, 210)
    if AT is None:
        raise ValueError("No anomalous threshold was found between 190 and 210 GeV.")
    ORIGIN = finder.get_root_a()

    mo.output.append(
        mo.md(
            f"**Anomalous threshold** {AT:.6g} GeV  ·  "
            f"**Radial origin along z** {ORIGIN:.6g} GeV"
        )
    )

    ctx.origin = np.array([0, 0, 0, ORIGIN])
    set_anomalous_configuration(AT - 0.1)

    def plot_scan(samples, reference_grid, title, filename, *, rotation=0):
        ctx.combined_integrand()
        results = []
        for p2 in mo.status.progress_bar(samples, title=title, remove_on_exit=True):
            set_anomalous_configuration(p2)
            results.append(
                ComplexIntegrator(3).integrate(full_integrand, spherical, 50, 1000, rng)
            )

        reference = []
        for p2 in reference_grid:
            set_anomalous_configuration(p2)
            reference.append(ctx.get_reference())

        reference = np.array(reference)
        fig, ax = plt.subplots()
        for label, values, errors, exact in (
            (
                "Re",
                [r.real_avg for r in results],
                [r.real_err for r in results],
                reference.real,
            ),
            (
                "Im",
                [r.imag_avg for r in results],
                [r.imag_err for r in results],
                reference.imag,
            ),
        ):
            (line,) = ax.plot(
                reference_grid, exact, label=f"{label}(reference)", alpha=0.6
            )
            ax.errorbar(
                samples,
                values,
                errors,
                ls="",
                capsize=3,
                color=line.get_color(),
                label=f"{label}(computed)",
            )

        ax.set_xlabel(r"$\sqrt{p_2^2}$ [GeV]")
        ax.tick_params(axis="x", labelrotation=rotation)
        ax.grid(True)
        ax.legend()
        fig.savefig(image_dir / filename, dpi=300)
        mo.output.append(fig)
        plt.close(fig)

    full_integrand.plot_threshold_subtraction(
        (-100, 100), (-100, 100), x_axis=2, clip=99
    )

    mo.output.append(plt.gcf())
    plt.close()

    plot_scan(
        np.linspace(170, 210, 20),
        np.linspace(170, 210, 200),
        "Full threshold scan",
        f"integrated_imag{IMAG:.1f}.png",
    )

    plot_scan(
        np.linspace(AT - 4, AT + 4, 21),
        np.linspace(AT - 4, AT + 4, 201),
        "Scan near the anomalous threshold",
        "integrated_zoomed.png",
        rotation=45,
    )
    return


if __name__ == "__main__":
    app.run()
