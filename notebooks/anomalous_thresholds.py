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

    # Study section 2
    import matplotlib.pyplot as plt
    import numpy as np

    # do this to trigger the banner here so it doesn't get in the way later
    import symbolica as sb
    from tqdm.auto import tqdm

    from triangler.context import (
        ThresholdFinder,
        TriangleIntegrandContext,
        TriangleIntegrandEvaluator,
        spherical,
    )
    from triangler.integrand_builder import IntegrandBuilder
    from triangler.integrator import ComplexIntegrator
    from triangler.wrapped_eval import WrappedEvaluator

    rng = sb.RandomNumberGenerator(42, 0)

    # Study section 3
    ctx = TriangleIntegrandContext()

    ib = IntegrandBuilder()
    ib.check_singularities_per_sample = False
    ib.center_counterterm_region_at_origin = False
    ib.smooth_mask = True

    ctx.subtraction_width = 10
    ctx.mask_width = 10

    full_integrand = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.combined_result(), ib.get_args(), "full_integrand"), ctx
    )

    e_12 = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.e_surf(0, 1, ib.k), ib.get_args(), "e_12"), ctx
    )
    e_23 = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.e_surf(1, 2, ib.k), ib.get_args(), "e_23"), ctx
    )
    e_13 = TriangleIntegrandEvaluator(
        WrappedEvaluator(ib.e_surf(0, 2, ib.k), ib.get_args(), "e_13"), ctx
    )

    # Study section 4
    IMAG = 0

    def set_anomalous_configuration(p2):
        s = 350**2  # GeV
        p12 = 120**2  # GeV
        top_mass = 172.52 - 1j * IMAG  # GeV
        bottom_mass = 4.18 - 1j * IMAG  # GeV
        ctx.masses = [top_mass, bottom_mass, top_mass]  # type : ignore
        ctx.set_external_momenta(p12, p2**2, s)

    # Study section 5
    finder = ThresholdFinder(ctx, (0, 1), (0, 2), 0, 1)
    AT: float = 0
    AT = finder.find_threshold(set_anomalous_configuration, 190, 210)  # type: ignore
    ORIGIN = finder.get_root_a()

    print(f"threshold: {AT}")
    print(f"z-origin: {ORIGIN}")

    ctx.origin = np.array([0, 0, 0, ORIGIN])
    set_anomalous_configuration(AT - 0.1)

    # Study section 6
    def integrate_over_p2(p2s, triangle, epochs=50, iters=1000):
        results = []
        real_err = []
        imag_err = []
        convergence = []
        for p2 in tqdm(p2s):
            set_anomalous_configuration(p2=p2)
            ci = ComplexIntegrator(3)
            result = ci.integrate(triangle.eval, spherical, epochs, iters, rng)
            results.append(result.real_avg + 1j * result.imag_avg)
            real_err.append(result.real_err)
            imag_err.append(result.imag_err)
            convergence.append(result.rsd())

        return (
            np.array(results),
            np.array(real_err),
            np.array(imag_err),
            np.array(convergence),
        )

    def reference_over_p2(p2s):
        ref = []
        for p2 in p2s:
            set_anomalous_configuration(p2=p2)
            ref.append(ctx.get_reference())

        return np.array(ref)

    # Study section 7
    full_integrand.plot_threshold_subtraction(
        (-100, 100), (-100, 100), x_axis=2, clip=99
    )

    # Study section 8
    sample_p2 = np.linspace(170, 210, 20)
    reference_p2 = np.linspace(170, 210, 200)

    ctx.combined_integrand()
    combined_res = integrate_over_p2(sample_p2, full_integrand)

    ref = reference_over_p2(reference_p2)  # type: ignore

    # Study section 9
    plt.plot(reference_p2, ref.real, label="Re(reference)", alpha=0.6)  # type: ignore
    plt.plot(reference_p2, ref.imag, label="Im(reference)", alpha=0.6)  # type: ignore
    plt.errorbar(
        sample_p2,
        combined_res[0].real,  # type: ignore
        combined_res[1],
        ls="",
        capsize=3,
        label="Re(computed)",
    )
    plt.errorbar(
        sample_p2,
        combined_res[0].imag,  # type: ignore
        combined_res[2],
        ls="",
        capsize=3,
        label="Im(computed)",
    )
    plt.xlabel("$\\sqrt{p_2^2}$ [GeV]")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{image_dir}/anomalous/integrated_imag{IMAG:.1f}.png", dpi=300)
    plt.show()

    # Study section 10
    d = 4
    sample_p2 = np.linspace(AT - d, AT + d, 21)
    reference_p2 = np.linspace(AT - d, AT + d, 201)

    ctx.combined_integrand()
    combined_res = integrate_over_p2(sample_p2, full_integrand)

    ref = reference_over_p2(reference_p2)

    # Study section 11
    plt.plot(reference_p2, ref.real, label="Re(reference)", alpha=0.6)  # type: ignore
    plt.plot(reference_p2, ref.imag, label="Im(reference)", alpha=0.6)  # type: ignore
    plt.errorbar(
        sample_p2,
        combined_res[0].real,  # type: ignore
        combined_res[1],
        ls="",
        capsize=3,
        label="Re(computed)",
    )
    plt.errorbar(
        sample_p2,
        combined_res[0].imag,  # type: ignore
        combined_res[2],
        ls="",
        capsize=3,
        label="Im(computed)",
    )
    plt.grid(True)
    plt.legend()
    plt.xlabel("$\\sqrt{p_2^2}$ [GeV]")
    plt.savefig(f"{image_dir}/anomalous/integrated_zoomed.png", dpi=300)
    plt.xticks(rotation=45)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
