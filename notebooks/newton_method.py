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
    # Finding threshold roots

    Explore radial threshold roots and Newton iteration in the complex plane. The full study exports a sequence of figures for an animation.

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

    image_dir = Path(__file__).resolve().parents[1] / "images" / "newton"
    image_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    import numpy as np

    def newton_fractal(
        func,
        dfunc,
        xlim=(-1.5, 1.5),
        ylim=(-1.5, 1.5),
        resolution=500,
        max_iter=50,
        tol=1e-6,
    ):
        """
        roots : ndarray of complex
            Array of discovered root values.
        root_index : ndarray of shape (resolution, resolution)
            Integer index mapping each pixel to a root (0..len(roots)-1).
        """
        re = np.linspace(xlim[0], xlim[1], resolution)
        im = np.linspace(ylim[0], ylim[1], resolution)
        Re, Im = np.meshgrid(re, im[::-1])  # flip im so image y axis is conventional
        z = Re + 1j * Im
        z = z.astype(np.complex128)

        # iteration trackers
        converged = np.zeros(z.shape, dtype=bool)

        # Newton iterations (vectorized)
        for _ in range(max_iter):
            # avoid division by zero: add tiny epsilon where derivative is zero
            derivative = dfunc(z) + 1e-12  # avoid div by 0
            # Newton step
            z_next = z - func(z) / derivative
            # check convergence using function value
            converged |= np.abs(func(z_next)) < tol
            z = z_next

        # After iterations, group final z into distinct roots
        flat_z = z.ravel()
        flat_converged = converged.ravel()
        root_list = []
        root_index_flat = np.full(flat_z.shape, -1, dtype=int)
        root_tol = 1e-3  # tolerance for considering two z values the same root
        for i, val in enumerate(flat_z):
            assigned = False
            if not flat_converged[i]:
                root_index_flat[i] = -1
            else:
                for r_idx, r in enumerate(root_list):
                    if np.abs(val - r) < root_tol:
                        root_index_flat[i] = r_idx
                        assigned = True
                        break
                if not assigned:
                    root_list.append(val)
                    root_index_flat[i] = len(root_list) - 1
        roots = np.array(root_list)
        root_index = root_index_flat.reshape(z.shape)
        return roots, root_index

    def e_surf(k_hats, qs, ms, Q, k):
        k = np.expand_dims(k, axis=-1)
        return (
            sum(
                np.sqrt(np.sum((k_hat * k + q) ** 2, axis=-1) + m**2)
                for q, m, k_hat in zip(qs, ms, k_hats)
            )
            + Q
        )

    def d_e_surf(k_hats, qs, ms, k):
        k = np.expand_dims(k, axis=-1)
        return sum(
            np.sum(k_hat * (k_hat * k + q), axis=-1)
            / np.sqrt(np.sum((k_hat * k + q) ** 2, axis=-1) + m**2)
            for q, m, k_hat in zip(qs, ms, k_hats)
        )

    from matplotlib.colors import hsv_to_rgb

    def make_image_data(k_hat, qs, ms, Q, xlim, ylim, res, max_iter):
        roots, root_index = newton_fractal(
            lambda k: e_surf(k_hat, qs, ms, Q, k),
            lambda k: d_e_surf(k_hat, qs, ms, k),
            xlim=xlim,
            ylim=ylim,
            resolution=res,
            max_iter=max_iter,
            tol=1e-12,
        )

        x = np.linspace(*xlim, res)  # type: ignore
        y = np.linspace(*ylim, res)  # type: ignore
        X, Y = np.meshgrid(x, y)
        xs = X + 1j * Y
        e_surface = 1 / e_surf(k_hat, qs, ms, Q, xs)

        mag = np.log(np.abs(e_surface) + 0.01)
        mag = (mag - mag.min()) / (mag.max() - mag.min())

        phase = np.angle(e_surface)
        phase = (phase + np.pi) / (2 * np.pi)

        hsv = np.zeros(e_surface.shape + (3,))
        hsv[..., 0] = phase
        hsv[..., 1] = 1
        hsv[..., 2] = mag

        img = hsv_to_rgb(hsv)
        return root_index, roots, img

    RES = 300
    N = 10
    xlim = (-N * 1.5, N * 2.5)
    ylim = (-N * 2, N * 2)
    k_hat = [np.array([1 / np.sqrt(N), 0, 0])] * N
    qs = [np.array([i - N // 2, 1, 0]) for i in range(N)]
    ms = [0.5 * i - 0.1j for i in range(1, N + 1)]

    Qs = np.linspace(-40, -20, 21)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))

    root_index0, roots0, img0 = make_image_data(
        k_hat, qs, ms, Qs[0], xlim, ylim, RES, 20
    )

    im_roots = axs[0].imshow(root_index0, extent=xlim + ylim, origin="lower")
    scat = axs[0].scatter(roots0.real, roots0.imag, c="white", s=10)

    im_img = axs[1].imshow(img0, extent=xlim + ylim, origin="lower")

    for ax in axs:
        ax.set_xlabel("Re")
        ax.set_ylabel("Im")

    title = fig.suptitle(f"Q = {Qs[0]:.2f}")
    fig.tight_layout()

    def update(i):
        root_index, roots, img = make_image_data(
            k_hat, qs, ms, Qs[i], xlim, ylim, RES, 20
        )

        im_roots.set_data(root_index)
        scat.set_offsets(np.c_[roots.real, roots.imag])  # type: ignore
        im_img.set_data(img)

        title.set_text(f"Q = {Qs[i]:.2f}")
        fig.savefig(f"{image_dir}/{i:03d}.png", dpi=300)
        return im_roots, scat, im_img, title

    from matplotlib.animation import FuncAnimation

    # takes ~13 min.

    ani = FuncAnimation(
        fig,
        update,
        frames=len(Qs),
        interval=200,
    )

    with mo.status.progress_bar(
        total=len(Qs), title="Rendering Newton fractal frames", remove_on_exit=True
    ) as progress:
        ani.save(
            f"{image_dir}/animation.gif",
            dpi=300,
            progress_callback=lambda frame, total: progress.update(),
        )
    mo.output.append(mo.md("Animation saved to `images/newton/animation.gif`."))
    return


if __name__ == "__main__":
    app.run()
