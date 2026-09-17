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
    # E surface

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

    # Study section 1

    # Study section 2
    import numpy as np
    import pyvista as pv

    from triangler.plot_util import get_contour

    # Study section 3
    def e_surf(m1, m2, q, k):
        return (
            np.sqrt(np.sum((k - q[1:]) ** 2, axis=-1) + m1**2)
            + np.sqrt(np.sum((k + q[1:]) ** 2, axis=-1) + m2**2)
            + 2 * q[0]
        )

    # Study section 4
    m = 1
    q = np.array([-2, 0, 0, -1])
    plotter = pv.Plotter(off_screen=True)
    lims = (-5, 5)
    plotter.add_mesh(
        get_contour(lims, lims, lims, lambda k: e_surf(m, m, q, k)),
        color="cyan",
        opacity=0.5,
        smooth_shading=True,
        label="E-surface",
    )

    v = q[1:] / q[0]

    direction = (
        ((q[0] ** 2 - np.sum(q[1:] ** 2) - m**2) / (1 - np.sum(v**2))) ** 0.5
        * v
        / np.linalg.norm(v)
    )

    plotter.add_mesh(
        pv.Arrow(
            start=np.zeros(3),
            direction=direction,
            tip_radius=0.05,
            shaft_radius=0.025,
            scale="auto",
        ),
        label="major axis",
        color="red",
    )

    plotter.show_grid()
    plotter.add_legend()
    plotter.view_vector(np.array([-1, -1, 0.25]))
    plotter.show(screenshot=f"{image_dir}/e_surf_example.png")
    mo.output.append(mo.image(image_dir / "e_surf_example.png"))
    return


if __name__ == "__main__":
    app.run()
