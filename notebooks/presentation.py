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
    # From loop integrals to threshold subtraction

    Walk through the thesis derivation, threshold geometry, counterterms and animations. This is the broadest tour of the method; rendering all animations can take several minutes.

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

    image_dir = Path(__file__).resolve().parents[1] / "images" / "presentation"
    image_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    import numpy as np
    import pyvista as pv
    from matplotlib.animation import FuncAnimation

    from complex_triangle.plot_util import get_contour, plot_complex_plane

    mo.output.append(
        mo.md(
            "# Bachelor thesis presentation\n\n## Regularizing complex-valued thresholds in numerical integration of loop integrals"
        )
    )

    mo.output.append(
        mo.md(
            "$$\n    I = \\int \\frac{d^4{k}}{{(2\\pi)}^4} \\frac{i}{D_1 \\, D_2 \\, D_3}\n$$\nwith\n$$\n    D_i = {(\\mathbf{k}-\\mathbf{q}_i)}^2-{(m_i - i\\epsilon)}^2\n$$\n\n## **Problem:** Not suited for numerical integration\n\n## **Solution:** Use CFF representation\n\n\n\n$$\n    I =  \\int d^3{k} \\; \\mathcal{I}_{CFF} \\\\\n    \\mathcal{I}_{CFF} = \\frac{1}{{(4\\pi)}^3} \\frac{1}{E_1E_2E_3} \\left(\n    \\frac{1}{\\eta_{21}^{++}\\eta_{31}^{++}}\n    + \\frac{1}{\\eta_{12}^{++}\\eta_{13}^{++}}\n    + \\frac{1}{\\eta_{12}^{++}\\eta_{32}^{++}}\n    + \\frac{1}{\\eta_{21}^{++}\\eta_{23}^{++}}\n    + \\frac{1}{\\eta_{13}^{++}\\eta_{23}^{++}}\n    + \\frac{1}{\\eta_{31}^{++}\\eta_{32}^{++}}\n    \\right)\n$$\n\n## choosing coordinates that simplify $\\eta$\n\n$$\n\\eta_{ij}^{++} =  \\sqrt{{(\\vec{k'} - \\vec{q})}^2 + m_i^2} + \\sqrt{{(\\vec{k'} + \\vec{q})}^2 + m_j^2} + 2q^0\n$$\n\n\n\n$$\n\\begin{align*}\n    \\vec{k'} & = \\vec{k} - \\frac{\\vec{q}_i}{2}(\\vec{q}_i + \\vec{q}_j) \\\\\n    \\mathbf{q}  & = \\frac{1}{2}\\left(\\mathbf{q}_i-\\mathbf{q}_j\\right) \n\\end{align*}\n$$"
        )
    )

    mo.output.append(
        mo.md("## Let us understand the geometry of $\\eta_{ij}^{++}$ better")
    )

    def e_surf(k, q, m1, m2):
        return (
            np.sqrt(np.sum((k - q[1:]) ** 2, axis=-1) + m1**2)
            + np.sqrt(np.sum((k + q[1:]) ** 2, axis=-1) + m2**2)
            - 2 * q[0]
        )

    q = np.array([1, 0, 0, 0.5])
    limits = (-1.2, 1.2)
    surf = get_contour(limits, limits, limits, lambda k: e_surf(k, q, 0.5, 0.5))

    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(surf, color="cyan", opacity=0.5, smooth_shading=True)

    arrow = pv.Arrow(start=(0, 0, 0), direction=q[1:] / q[0], scale=0.3)
    plotter.add_mesh(arrow, color="red")
    plotter.show_grid()
    plotter.show(auto_close=False)
    mo.output.append(mo.image(plotter.screenshot()))
    plotter.close()

    mo.output.append(
        mo.md(
            "## Threshold subtraction\n\nWe want to subtract the singularities.\nHow can this notion be analytically continued?\n\n**Idea:** Parameterize spherically and analytically continue in the radius.\n\nLets look at the following:\n\n## $$\\eta_{ij}^{++} (\\vec{k}' = \\hat{k} \\; k) \\qquad k \\in \\mathbb{C}$$"
        )
    )

    x = np.linspace(-2, 2, 300)
    y = np.linspace(-2, 2, 300)
    X, Y = np.meshgrid(x, y)

    xs = X + 1j * Y

    k_hat = np.array([0, 0, 1])
    fig, ax = plt.subplots()

    # Animation function
    def update(frame):
        m1 = frame
        m2 = frame
        y = 1 / e_surf(xs[..., None] * k_hat, q, m1, m2)
        ax.clear()
        plot_complex_plane(xs, y, ax=ax, cmap_factor=None)
        ax.set_xlabel("Re(k)")
        ax.set_ylabel("Im(k)")
        ax.set_title(f"mi = mj = {m1:.2f}")

    m_values = (
        np.linspace(0.5, 1, 30) - 0.01j
    )  # <=== show what happens with imaginary part

    ani = FuncAnimation(fig, update, frames=m_values, interval=200)  # type: ignore
    with mo.status.spinner(title="Rendering the energy-surface animation"):
        ani.save(image_dir / "animation.gif", writer="pillow")
        animation = mo.Html(ani.to_jshtml())
    mo.output.append(animation)
    plt.close()

    mo.output.append(
        mo.md(
            "## We need to solve the following:\n\n$$\n\\eta_{ij}^{++} (\\vec{k}' = \\hat{k} \\; k) = 0 \\qquad k \\in \\mathbb{C}\n$$\n\n### This can be done by some annoying algebraic manipulation, shown in the thesis to obtain a quadratic equation.\n**This approach only works for the triangle integral!**\n\n$$\n    \\alpha k^2 + \\beta k + \\gamma = 0\n$$\n$$\n\\begin{align*}\n    \\alpha & = 1-{(\\hat{\\mathbf{k}}\\cdot\\vec{v})}^2                                                                             \\\\\n    \\beta  & = 2(\\hat{\\mathbf{k}}\\cdot\\vec{k'_0})-2(\\hat{\\mathbf{k}}\\cdot\\vec{v})(\\vec{k'_0}\\cdot\\vec{v})-2\\Delta(\\hat{\\mathbf{k}}\\cdot\\vec{v}) \\\\\n    \\gamma & = \\vec{k'_0}^2 - {(\\vec{k'_0}\\cdot\\vec{v})}^2-2\\Delta(\\vec{k'_0}\\cdot\\vec{v}) - \\mathbf{q}^2+\\braket{m^2} - \\Delta^2\n\\end{align*}\n$$\nwith\n$$\n    \\vec{v} = \\frac{\\vec{q}}{q^0}\n    \\qquad\n    \\braket{m^2} = \\frac{m_i^2 + m_j^2}{2}\n    \\qquad\n    \\Delta = \\frac{m_i^2 - m_j^2}{4q^0}\n$$"
        )
    )

    mo.output.append(
        mo.md(
            "### We are now able to identify the complex-valued zeros of $\\eta_{ij}^{++}$ along any line."
        )
    )
    return


if __name__ == "__main__":
    app.run()
