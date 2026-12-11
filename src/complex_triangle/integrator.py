from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import symbolica


class ComplexIntegrator:
    """
    Integrator for complex functions

    keeps track of the real and imaginary parts separately
    """

    def __init__(self, n_dims):
        self.sampler = symbolica.NumericalIntegrator.continuous(n_dims=n_dims)
        self.real_integral = symbolica.NumericalIntegrator.continuous(n_dims=n_dims)
        self.imag_integral = symbolica.NumericalIntegrator.continuous(n_dims=n_dims)
        self.abs_integral = symbolica.NumericalIntegrator.continuous(n_dims=n_dims)

    @staticmethod
    def samples_to_np(samples: list[symbolica.Sample]):
        return np.array(list(map(lambda s: s.c, samples)))

    def integrate(
        self,
        integrand: Callable,
        parametrization: Callable,
        n_epochs: int = 100,
        samples_per_epoch: int = 1_000,
        rng=None,
        learning_weight=1.5,
        weighter=None,
    ):
        """
        integrates a complex function

        integrand: the function to integrate
        parametrization: a function that maps samples to points and jacobians
        n_epochs: the number of epochs to train for
        samples_per_epoch: the number of samples to generate per epoch
        rng: the random number generator to use
        learning_weight: the learning weight to use
        weighter: the weighter to use, defaults to np.abs

        returns a ComplexIntegrationResult
        """
        if rng is None:
            rng = symbolica.RandomNumberGenerator(0, 0)

        if weighter is None:
            weighter = np.abs

        if n_epochs <= 0 or samples_per_epoch <= 0:
            raise ValueError("Epoch and sample counts must be positive.")

        for _ in range(n_epochs):
            samples = self.sampler.sample(samples_per_epoch, rng)
            xs = ComplexIntegrator.samples_to_np(samples)

            points, jacs = parametrization(xs)

            values = np.asarray(integrand(points) * jacs, dtype=complex)
            if values.shape != (len(samples),):
                raise ValueError(
                    "The integrand and Jacobian must yield one value per sample."
                )
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(
                    "Non-finite integration samples; refusing to bias the estimate by discarding them."
                )
            training = np.asarray(weighter(values))
            if (
                training.shape != values.shape
                or np.iscomplexobj(training)
                or not np.all(np.isfinite(training))
                or np.any(training < 0)
            ):
                raise ValueError(
                    "Training weights must be finite, nonnegative, and have one entry per sample."
                )

            self.real_integral.add_training_samples(samples, values.real)
            self.imag_integral.add_training_samples(samples, values.imag)
            self.abs_integral.add_training_samples(samples, np.abs(values))
            self.sampler.add_training_samples(samples, training)

            self.sampler.update(0, learning_weight)

        return ComplexIntegrationResult.from_live_estimates(
            real_live_estimate=self.real_integral.get_live_estimate(),
            imag_live_estimate=self.imag_integral.get_live_estimate(),
            abs_live_estimate=self.abs_integral.get_live_estimate(),
        )


@dataclass(frozen=True)
class ComplexIntegrationResult:
    real_avg: float
    imag_avg: float
    real_err: float
    imag_err: float
    abs_avg: float
    abs_err: float
    iters: int

    @staticmethod
    def from_live_estimates(real_live_estimate, imag_live_estimate, abs_live_estimate):
        real_avg, real_err, *_ = real_live_estimate
        imag_avg, imag_err, *_ = imag_live_estimate
        abs_avg, abs_err, *_ = abs_live_estimate

        iters = real_live_estimate[5]

        return ComplexIntegrationResult(
            real_avg=real_avg,
            imag_avg=imag_avg,
            real_err=real_err,
            imag_err=imag_err,
            abs_avg=abs_avg,
            abs_err=abs_err,
            iters=iters,
        )

    def complex_result(self):
        return self.real_avg + self.imag_avg * 1j

    def err_abs(self):
        return np.sqrt(self.real_err**2 + self.imag_err**2)

    def relative_abs_err(self):
        if self.abs_avg == 0:
            return 0.0 if self.err_abs() == 0 else float("inf")
        return self.err_abs() / self.abs_avg

    def nr_iters(self):
        return self.iters

    def rsd(self):
        return self.relative_abs_err() * np.sqrt(self.nr_iters())

    def __repr__(self):
        rae = self.relative_abs_err() * 100
        rsd = self.rsd()
        iters = self.nr_iters()

        return (
            f"ComplexIntegratorResult:\n"
            f"value = ({self.real_avg:.6e}±{self.real_err:.6e}) + i({self.imag_avg:.6e}±{self.imag_err:.6e})\n"
            f"relative absolute error = {rae:.2g}% , rsd={rsd:.3f}, n_samples={iters}"
        )
