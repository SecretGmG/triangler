import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from .integrator import ComplexIntegrationResult


def plot_complex_plane(xs, ys, ax=None, cmap_factor=1):
    """
    Plot a complex -> complex function using HSV color encoding for phase and magnitude.
    xs is a 2D grid (from np.meshgrid) of complex-plane x-values, ys is the complex output.
    NaN or inf values in ys are shown as transparent.
    """

    if ax is None:
        ax = plt.gca()

    # Mask invalid data
    valid_mask = np.isfinite(ys)
    if not np.any(valid_mask):
        raise ValueError("All ys values are NaN or inf — nothing to plot.")

    # Compute phase and magnitude safely
    phase = np.angle(np.where(valid_mask, ys, 0))

    # HSV mapping
    hue = (phase + np.pi) / (2 * np.pi)
    value = np.abs(np.where(valid_mask, ys, 0))

    value = value / (value.max() or 1.0)
    if cmap_factor is not None:
        value = np.log1p(cmap_factor * value)
        value = value / (value.max() or 1.0)

    # HSV → RGB
    rgb = plt.cm.hsv(hue)  # type: ignore
    rgb[..., :3] *= value[..., None]

    # Add transparency for invalid values
    alpha = np.where(valid_mask, 1.0, 0.0)
    rgb[..., -1] = alpha

    # Compute plotting extents (robust to NaNs)
    x_real = np.real(xs)
    y_imag = np.imag(xs)
    x_min, x_max = np.nanmin(x_real), np.nanmax(x_real)
    y_min, y_max = np.nanmin(y_imag), np.nanmax(y_imag)

    # Plot
    ax.imshow(
        rgb,
        origin="lower",
        extent=[x_min, x_max, y_min, y_max],  # type: ignore
        interpolation="nearest",
        aspect="equal",  # maintain correct aspect ratio
    )


def plot_complex(xs, ys, ax=None):
    """
    Plot a real -> complex function
    """
    if ax is None:
        ax = plt.gca()
    ax.plot(xs, ys.real, label="re")
    ax.plot(xs, ys.imag, label="im")


def get_contour(x_lim, y_lim, z_lim, f, res=100):
    """
    Get a pyvista contour of a 3D function
    """

    import pyvista as pv

    x = np.linspace(x_lim[0], x_lim[1], res)
    y = np.linspace(y_lim[0], y_lim[1], res)
    z = np.linspace(z_lim[0], z_lim[1], res)
    xs = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    vals = f(xs)
    grid = pv.ImageData()  # type: ignore
    grid.dimensions = np.array(vals.shape)  # type: ignore
    grid.origin = (x[0], y[0], z[0])
    grid.spacing = (x[1] - x[0], y[1] - y[0], z[1] - z[0])
    grid.point_data["vals"] = vals.flatten(order="F")
    return grid.contour([0])  # type: ignore


def plot_complex_integration_with_ref(
    res: list[ComplexIntegrationResult],
    ref_same_x: ArrayLike,
    x_values,
    ref: ArrayLike,
    ref_x_values,
):
    """
    Plots the real and imaginary parts of a complex integration result on a single plot
    """
    reference = np.asarray(ref)
    reference_at_samples = np.asarray(ref_same_x)
    values = np.array([r.complex_result() for r in res])

    fig, axs = plt.subplots(
        4,
        1,
        sharex=True,
        figsize=(10, 10),
        gridspec_kw={"hspace": 0},
        height_ratios=[2, 1, 2, 1],
    )

    components = (
        (
            "Re",
            values.real,
            [r.real_err for r in res],
            reference.real,
            reference_at_samples.real,
        ),
        (
            "Im",
            values.imag,
            [r.imag_err for r in res],
            reference.imag,
            reference_at_samples.imag,
        ),
    )
    for (value_ax, error_ax), (part, avg, err, exact, exact_at_samples) in zip(
        axs.reshape(2, 2), components, strict=True
    ):
        value_ax.plot(ref_x_values, exact, label="Reference", c="k")
        value_ax.errorbar(x_values, avg, err, fmt="o", capsize=3, label="Numerical")
        value_ax.set_ylabel(f"{part}(value)")
        value_ax.legend()

        # Percent deviations are undefined where the reference component vanishes.
        nonzero = exact_at_samples != 0
        relative = np.full(avg.shape, np.nan)
        np.divide(
            100 * (avg - exact_at_samples),
            exact_at_samples,
            out=relative,
            where=nonzero,
        )
        relative_err = np.full(avg.shape, np.nan)
        np.divide(
            100 * np.asarray(err),
            np.abs(exact_at_samples),
            out=relative_err,
            where=nonzero,
        )
        error_ax.errorbar(x_values, relative, relative_err, fmt="o", capsize=3)
        error_ax.axhline(0, ls="--", c="black")
        error_ax.set_ylabel(f"{part}(Deviation) [%]")
    for ax in axs:
        ax.label_outer()
    fig.subplots_adjust(hspace=0)
    return fig
