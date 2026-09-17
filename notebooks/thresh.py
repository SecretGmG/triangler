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
    # Thresh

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

    def _run_study():
        from pathlib import Path

        import triangler

        image_dir = Path(triangler.__file__).resolve().parents[2] / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        # Study section 1
        import matplotlib.pyplot as plt
        import numpy as np

        mo.output.append(
            mo.md(
                "$$\n\\eta_{ij} = \\sqrt{(\\vec{k}-\\vec{q}_i)^2+m^2}+\\sqrt{(\\vec{k}-\\vec{q}_j)^2+m^2}+q^0_i-q^0_j\n$$"
            )
        )

        # Study section 3
        qs = None
        qt = None
        m = None

        def e(k, i):
            return np.sqrt((k - qs[i]) ** 2 + m**2)

        def elipt(k, i, j):
            return e(k, i) + e(k, j) + qt[i] - qt[j]

        def reparameterize(i, j):
            nonlocal qs, qt
            avg_s = (qs[i] + qs[j]) / 2
            avg_t = (qt[i] + qt[j]) / 2
            qs = qs - avg_s
            qt = qt - avg_t

        def get_zero(i, j):
            assert qs[i] == -qs[j] and qt[i] == -qt[j], "Not correctly reparameterized!"
            q_2 = qt[i] ** 2 - qs[i] ** 2
            return np.sqrt((q_2 - m**2) / (1 - qs[i] ** 2 / qt[i] ** 2))

        def get_derivative(i, j, r):
            return (r - qs[i]) / e(r, i) + (r - qs[j]) / e(r, j)

        def counter_term(i, j, k, rad):
            r = get_zero(i, j)
            der = get_derivative(i, j, r)
            return 1 / ((k - r) * der) * (np.abs(k.real - r.real) < rad) - 1 / (
                (k + r) * der
            ) * (np.abs(k.real + r.real) < rad)

        def counter_term_int(i, j, rad):
            r = get_zero(i, j)
            der = get_derivative(i, j, r)
            return 1j * (2 * np.atan(-r.imag / rad) - np.pi) / der

        mo.output.append(
            mo.md(
                "We want to find the 0\n$$\n\\eta_{ij} = \\sqrt{(\\vec{k}-\\vec{q}_i)^2+m^2}+\\sqrt{(\\vec{k}-\\vec{q}_j)^2+m^2}+q^0_i-q^0_j = 0\n$$\nConsider:\n$$\n\\sqrt{A}+\\sqrt{B} + C = 0\n$$\n$$\nA+B+2\\sqrt{AB} = C^2\n$$\n$$\n4AB = (C^2-(A+B))^2\n$$\nLet WLOG $q_i = -q_j = q$. and $\\vec{q}^2 + m^2 = Q$\nwe then have:\n$$\nA = \\vec{k}^2-2\\vec{k}\\vec{q}+Q\n$$\n$$\nB = \\vec{k}^2+2\\vec{k}\\vec{q}+Q\n$$\n$$\nC = 2 q^0\n$$\nInserting these into the result and dividing by 4 we get\n$$\n((\\vec{k}^2-2\\vec{k}\\vec{q}+Q))(\\vec{k}^2+2\\vec{k}\\vec{q}+Q)\n=\n(2{q^0}^2 - \\vec{k}^2 - Q)^2\n$$\n$$\n(\\vec{k}^2+Q)^2-4(\\vec{k}\\vec{q})^2 =(\\vec{k}^2+Q)^2 - 2(\\vec{k}^2+Q)(2{q^0}^2)+ 4{q^0}^4\n$$\nCanceling terms and again dividing by 4 we get\n$$\n(\\vec{k}\\vec{q})^2-(\\vec{k}^2+Q){q^0}^2+{q^0}^4 = 0\n$$\nLet's parameterize $\\vec{k} = r\\vec{\\sigma}$\n$$\nr^2 = (Q-{q^0}^2) \\frac{{q^0}^2}{(\\vec{\\sigma}\\vec{q})^2 - {q^0}^2}\n$$"
            )
        )

        # Study section 6
        def plot_counterterm(i, j, xs, rad):
            reparameterize(i, j)
            elipt_ = elipt(xs, i, j)
            elipt_inv = 1 / elipt_
            ct = counter_term(i, j, xs, rad)
            sum_ = elipt_inv - ct

            thresh_int = counter_term_int(i, j, rad)

            naive_int = sum(elipt_inv) * (xs[1] - xs[0])
            thresh_int = sum(sum_) * (xs[1] - xs[0]) + thresh_int

            print(f"q = ({qs[i]:.3f} {qt[i]:.3f})")
            print(f"m = ({m:.3f})")

            print(f"naive integral:      {naive_int:.3f}")
            print(f"threshold subtacted: {thresh_int:.3f}")

            plt.figure(figsize=(20, 4))

            plt.subplot(1, 4, 1)
            plt.title(f"$\\eta_{{{i}{j}}}$")
            plt.plot(xs, elipt_.real, label="re")
            plt.plot(xs, elipt_.imag, label="im")

            plt.subplot(1, 4, 2)
            plt.title(f"$1/\\eta_{{{i}{j}}}$")
            plt.plot(xs, elipt_inv.real, label="re")
            plt.plot(xs, elipt_inv.imag, label="im")

            plt.subplot(1, 4, 3)
            plt.title("counterterm")
            plt.plot(xs, ct.real, label="re")
            plt.plot(xs, ct.imag, label="im")

            plt.subplot(1, 4, 4)
            plt.title("sum")
            plt.plot(xs, sum_.real, label="re")
            plt.plot(xs, sum_.imag, label="im")

            plt.legend()
            plt.show()

        # Study section 7
        qs = np.array([-1, 2, 0]) + 0j
        qt = np.array([-0, 4, 0]) + 0j
        m = 1

        xs = np.linspace(-3, 3, 100)
        rad = 1000
        i = 0
        j = 1

        plot_counterterm(i, j, xs, rad)

        m = 1 + 0.01j
        plot_counterterm(i, j, xs, rad)

        m = 1 + 0.1j
        plot_counterterm(i, j, xs, rad)

        m = 1 + 0.2j
        plot_counterterm(i, j, xs, rad)

    _run_study()
    return


if __name__ == "__main__":
    app.run()
