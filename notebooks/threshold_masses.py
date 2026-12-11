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
    # Scanning across mass thresholds

    Compare global and per-sample threshold checks, variable subtraction and the unsubtracted integrand over a mass scan.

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

    image_dir = Path(__file__).resolve().parents[1] / "images" / "threshold_masses"
    image_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from matplotlib import pyplot as plt
    from symbolica import RandomNumberGenerator

    from complex_triangle.context import (
        TriangleIntegrandContext,
        TriangleIntegrandEvaluator,
        norm,
        spherical,
    )
    from complex_triangle.integrand_builder import IntegrandBuilder
    from complex_triangle.integrator import ComplexIntegrator
    from complex_triangle.plot_util import plot_complex_integration_with_ref
    from complex_triangle.wrapped_eval import WrappedEvaluator

    ctx = TriangleIntegrandContext()

    ib = IntegrandBuilder()
    ib.check_singularities_per_sample = True
    ib.center_counterterm_region_at_origin = False
    ib.smooth_mask = True

    ib_variable = IntegrandBuilder()
    ib_variable.check_singularities_per_sample = True
    ib_variable.center_counterterm_region_at_origin = False
    ib_variable.smooth_mask = True
    ib_variable.use_complex_dist = True

    real_dist = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.combined_result(), ib.get_args()), ctx
    )

    complex_dist = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib_variable.combined_result(), ib_variable.get_args()), ctx
    )

    def integrate_over_masses(masses, triangle, title, epochs=100, steps=500):
        results = []
        for m in mo.status.progress_bar(masses, title=title, remove_on_exit=True):
            ctx.masses = [m, m, m]

            ci = ComplexIntegrator(3)
            results.append(ci.integrate(triangle, spherical, epochs, steps, rng))

        return results

    def reference_over_masses(masses):
        ref = []
        for m in masses:
            ctx.masses = [m, m, m]
            ref.append(ctx.get_reference())
        return np.array(ref)

    ctx.set_external_momenta(1, 3, 8)
    ctx.subtraction_width = 0.5  # type: ignore
    ctx.mask_width = 0.5  # type: ignore

    qs, _ = ctx.get_ordered_qs_and_masses()

    threshold_masses = [
        norm((qs[i] - qs[j]) / 2) ** 0.5 for (i, j) in [(0, 1), (1, 2), (0, 2)]
    ]
    threshold_masses.sort()

    mo.output.append(
        mo.md(
            "**Threshold masses** "
            + ", ".join(f"{mass:.6g}" for mass in threshold_masses)
        )
    )

    ctx.max_eta_min = 1e10  # type: ignore

    m = threshold_masses[2] + 1e-5
    ctx.masses = [m, m, m]
    real_dist.plot_threshold_subtraction((-3, 3), (-3, 3), x_axis=2)

    mo.output.append(
        mo.md(
            f"Counterterms just above the largest threshold at mass `{m:.8g}`, "
            f"with subtraction and mask widths of `{ctx.subtraction_width:g}` "
            f"and `{ctx.mask_width:g}`."
        )
    )
    plt.savefig(f"{image_dir}/subtraction_of_imag_e_surf.png", dpi=300)
    mo.output.append(plt.gcf())
    plt.close()

    rng = RandomNumberGenerator(0, 0)

    def plot_thresholds(ax, thresholds):
        for index, threshold in enumerate(thresholds):
            ax.axvline(
                threshold,
                ls="--",
                c="black",
                label="Threshold mass" if index == 0 else None,
            )

    def scan_masses(samples, reference_grid, thresholds, *, zoomed=False):
        ctx.combined_integrand()
        ctx.max_eta_min = 0
        global_check = integrate_over_masses(samples, real_dist, "Global check")

        ctx.max_eta_min = 1e10
        per_sample = integrate_over_masses(samples, real_dist, "Per-sample check")
        disk = integrate_over_masses(samples, complex_dist, "Disk mask")

        ctx.only_unsubtracted()
        unsubtracted = integrate_over_masses(
            samples, real_dist, "Unsubtracted integrand"
        )

        reference = reference_over_masses(reference_grid)
        reference_at_samples = reference_over_masses(samples)
        suffix = "_zoomed" if zoomed else ""
        comparisons = (
            ("global_check", global_check, "Global check", "x"),
            ("per_sample_check", per_sample, "Per-sample check", "."),
            ("variable", disk, "Disk mask", "*"),
            ("unsubtracted", unsubtracted, "Unsubtracted", "o"),
        )

        for filename, results, label, _ in comparisons:
            fig = plot_complex_integration_with_ref(
                results, reference_at_samples, samples, reference, reference_grid
            )
            fig.suptitle(label)
            for ax in fig.get_axes():
                plot_thresholds(ax, thresholds)
                ax.legend()
            fig.get_axes()[-1].set_xlabel("m [GeV]")
            fig.savefig(image_dir / f"{filename}{suffix}.png", dpi=300)
            mo.output.append(fig)
            plt.close(fig)

        fig, ax = plt.subplots()
        for _, results, label, marker in comparisons:
            ax.scatter(samples, [r.rsd() for r in results], label=label, marker=marker)
        plot_thresholds(ax, thresholds)
        ax.set(xlabel="m [GeV]", ylabel="RSD", yscale="log")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(image_dir / f"rsd{suffix}.png", dpi=300)
        mo.output.append(fig)
        plt.close(fig)

    scan_masses(np.linspace(0.2, 2, 21), np.linspace(0.2, 2, 200), threshold_masses)

    center = threshold_masses[-1]
    delta = 2e-4
    scan_masses(
        np.linspace(center - delta, center + delta, 21),
        np.linspace(center - delta, center + delta, 200),
        [center],
        zoomed=True,
    )
    return


if __name__ == "__main__":
    app.run()
