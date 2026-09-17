from functools import lru_cache

import numpy as np
from symbolica import Expression, N, S

from .symbolic import IMAG, ON_SHELL, REAL, THETA, function_definitions
from .symbolica_vectors import SymbolicaLorenzVec, SymbolicaVec

HALF = N(1) / N(2)
EPS = N(np.finfo(np.float64).smallest_subnormal)
I_EPS = Expression.I * EPS


def exp_mask(x, center, width):
    mask = Expression.EXP(-((center - x) ** N(2)) / width ** N(2))
    norm = sqrt(Expression.PI) * width * (center ** N(2) + width ** N(2) / N(2))
    return mask / norm


def theta_mask(x, center, width):
    mask = THETA(width - c_abs(x - center))
    norm = ((center + width) ** N(3) - (center - width) ** N(3)) / N(3)
    return mask / norm


def sqrt(e: Expression):
    """
    returns the square root of e
    """
    return e**HALF


def c_abs(e: Expression):
    """
    returns the absolute value of the complex number e
    """
    return e.abs()


class IntegrandBuilder:
    """
    provides functions for building the integrand, the counterterm of the integrand and the radially integrated counterterm expressions
    """

    #### Build options ####
    # True: check singularities per sample, False: don't check singularities
    check_singularities_per_sample = False
    # True: subtract sphere centered at origin, False: subtract sliver at e-surface
    center_counterterm_region_at_origin = True
    # True: use exponential mask, False: use theta mask
    smooth_mask = False
    # True: use complex distance for counterterm bounds, False: use real distance
    use_complex_dist = False

    #### kinematics ####
    qs: list[SymbolicaLorenzVec] = [
        SymbolicaLorenzVec.from_name(f"q{i}") for i in range(3)
    ]
    k: SymbolicaVec = SymbolicaVec.from_name("k")
    masses = [S(f"m{i}") for i in range(3)]

    # control parameters for the combined integrand
    a = S("a")
    b = S("b")
    c = S("c")

    # hyperparameters
    subtraction_radius: Expression = S("lambda")
    max_imag_root = S("max_imag_root_part")
    max_eta_min = S("max_eta_min")
    mask_width = S("mask_width")

    # commonly used shorthands
    r = k.squared() ** HALF
    k_hat: SymbolicaVec = k.normalized()

    # indices for the counterterm
    # this only works by assuming that q0_0 < q1_0 < q2_0
    # if this where not the case, other indices have to be used here
    counterterm_eta_indices = [
        (0, 1),
        (1, 2),
        (0, 2),
    ]
    part_indices = [
        (1, 0, 2, 0),
        (0, 1, 0, 2),
        (0, 1, 2, 1),
        (1, 0, 1, 2),
        (0, 2, 1, 2),
        (2, 0, 2, 1),
    ]

    def get_args(self):
        """
        returns all the arguments of the integrand as a list
        [a, b, c, radius, max_imag_root, max_eta_min, mask_width,
         m0, m1, m2, q0(4), q1(4), q2(4), k(3)]
        where:
         - radius is the radius of the threshold subtraction region
         - a, b, c are the factors of the integral, the counterterm and the radially integrated counterterm
         - m0, m1, m2 are the internal masses
         - q0, q1, q2 are the internal 4-momenta offsets
         - k is the argument of the integrand (3-momentum)
        """
        return (
            [
                self.a,
                self.b,
                self.c,
                self.subtraction_radius,
                self.max_imag_root,
                self.max_eta_min,
                self.mask_width,
            ]
            + self.masses
            + self.qs
            + [self.k]
        )

    @lru_cache(maxsize=512)
    def ose(self, i: int, k: SymbolicaVec):
        """
        returns  the onshell energy of particle i
        """
        temp = k - self.qs[i].spatial()
        return ON_SHELL(self.masses[i], *temp.values)

    @staticmethod
    def function_definitions():
        """Supply these definitions when compiling expressions without WrappedEvaluator."""
        return function_definitions()

    def prefactor(self, k: SymbolicaVec):
        """
        returns the prefactor of the integrand
        """
        return (4 * Expression.PI) ** N(-3) / (
            self.ose(0, k) * self.ose(1, k) * self.ose(2, k)
        )

    @lru_cache(maxsize=512)
    def e_surf(self, i, j, k):
        """
        returns the e-surface (i,j) value at k
        """
        return self.ose(i, k) + self.ose(j, k) + self.qs[i].t() - self.qs[j].t()

    def unsubtracted(self):
        """
        returns the unsubtracted integrand at self.k
        """
        integrand = N(0)
        for i, j, k, ell in self.part_indices:
            integrand += 1 / (self.e_surf(i, j, self.k) * self.e_surf(k, ell, self.k))
        return integrand * self.prefactor(self.k)

    @lru_cache(maxsize=128)
    def eta_radius_roots(self, i, j):
        """
        returns the location of the roots of the e-surface (i,j) when parameterized hemispherically with the direction vector self.k_hat
        """
        q: SymbolicaLorenzVec = (self.qs[i] - self.qs[j]) * HALF
        v: SymbolicaVec = q.spatial() * (N(1) / q.t())
        k_0_p = -(self.qs[i] + self.qs[j]).spatial() * HALF

        k_hat_v = self.k_hat * v
        delta = (self.masses[i] ** N(2) - self.masses[j] ** N(2)) / (N(4) * q.t())
        m_2_avg = (self.masses[i] ** N(2) + self.masses[j] ** N(2)) / N(2)

        a = N(1) - k_hat_v ** N(2)

        b = N(2) * ((self.k_hat * k_0_p) - k_hat_v * (k_0_p * v) + delta * k_hat_v)

        c = (
            k_0_p.squared()
            - (k_0_p * v) ** N(2)
            + 2 * delta * (k_0_p * v)
            - q.squared()
            + m_2_avg
            - delta**2
        )

        d = b ** N(2) - N(4) * a * c

        return [
            (-b + sqrt(d)) / (N(2) * a) + I_EPS,  # needed for correct branch choice
            (-b - sqrt(d)) / (N(2) * a) - I_EPS,  # needed for correct branch choice
        ]

    def ddk_eta(self, i, j, k):
        """
        returns the partial derivative of the e-surface (i,j) with respect to k along the direction k_hat
        """
        d1 = self.k_hat * (k - self.qs[i].spatial()) / self.ose(i, k)
        d2 = self.k_hat * (k - self.qs[j].spatial()) / self.ose(j, k)
        return d1 + d2

    def eta_min(self, i, j):
        """
        returns the minimum of the e-surface (i,j) over R³
        """
        q: SymbolicaLorenzVec = (self.qs[i] - self.qs[j]) * HALF
        q_min = (
            (self.masses[j] - self.masses[i])
            / (self.masses[i] + self.masses[j])
            * q.spatial()
        )
        return (
            sqrt((q_min - q.spatial()).squared() + self.masses[i] ** N(2))
            + sqrt((q_min + q.spatial()).squared() + self.masses[j] ** N(2))
            + N(2) * q.t()
        )

    def e_surf_counterterm(self, i, j) -> list[tuple[Expression, Expression]]:
        """
        returns the counterterm for the e-surface (i,j) when parameterized around the origin
        """
        poles = self.eta_radius_roots(i, j)

        out = []

        for r_star in poles:
            k_star = r_star * self.k_hat

            selector = N(1)
            if self.check_singularities_per_sample:
                selector = selector * THETA(N(1e-8) - c_abs(self.e_surf(i, j, k_star)))

            selector = selector * THETA(self.max_imag_root - c_abs(IMAG(r_star)))
            selector = selector * THETA(self.max_eta_min - self.eta_min(i, j))

            factor = selector * (
                self.collect_other_etas(i, j, k_star)
                * self.prefactor(k_star)
                / self.ddk_eta(i, j, k_star)
            )
            out.append((factor, r_star))

        return out

    def collect_other_indices(self, i, j):
        """
        returns the indices of the e-surfaces that appear as factors of the e-surface (i,j)
        """
        order = j - i
        return [(i, (i - order) % 3), ((j + order) % 3, j)]

    def collect_other_etas(self, i, j, k):
        """
        collects the factors of the e-surface (i,j)
        """
        other_etas = N(0)
        for i, j in self.collect_other_indices(i, j):
            other_etas += 1 / (self.e_surf(i, j, k))
        return other_etas

    def combined_counterterms(self):
        """
        returns the counterterm of the integrand at self.k
        """
        ct = N(0)
        for i, j in self.counterterm_eta_indices:
            for factor, r_star in self.e_surf_counterterm(i, j):
                if self.center_counterterm_region_at_origin:
                    selector = THETA(self.subtraction_radius - self.r)
                else:
                    if self.use_complex_dist:
                        selector = THETA(
                            self.subtraction_radius - c_abs(self.r - r_star)
                        )
                    else:
                        selector = THETA(
                            self.subtraction_radius - c_abs(self.r - REAL(r_star))
                        )
                ct += selector * factor * (r_star / self.r) ** N(2) / (self.r - r_star)
        return ct

    def integrated_counterterm(self):
        """
        returns the radially integrated counterterm along the direction self.k_hat
        """
        ct = N(0)
        for i, j in self.counterterm_eta_indices:
            values = self.e_surf_counterterm(i, j)
            for factor, r_star in values:
                if self.use_complex_dist:
                    thresh = THETA(
                        self.subtraction_radius**2 - IMAG(r_star) ** 2
                    ) * sqrt(self.subtraction_radius**2 - IMAG(r_star) ** 2)
                else:
                    thresh = self.subtraction_radius

                if self.center_counterterm_region_at_origin:
                    integrated = Expression.LOG(thresh - r_star) - Expression.LOG(
                        -thresh - r_star
                    )

                    center = N(0)
                else:
                    real_r_star = REAL(r_star)
                    upper = real_r_star + thresh
                    lower = real_r_star - thresh
                    integrated = Expression.LOG(upper - r_star) - Expression.LOG(
                        lower - r_star
                    )

                    center = real_r_star

                if self.smooth_mask:
                    mask = exp_mask(self.r, center, self.mask_width)
                else:
                    mask = theta_mask(self.r, center, self.mask_width)

                ct += factor * r_star ** N(2) * integrated * mask
        return ct

    def combined_result(self):
        """
        returns the combined result
            a * unsubtracted() - b * ct() + c * integrated_counterterm()

        integrating this over R³ with a = b = c = 1 gives the result of the  triangle integral

        changing the values of a, b, c allows for disabling subtraction and looking at the different contributions separately
        """
        unsubtracted, counterterm, integrated = self.components()
        return (
            Expression.IF(self.a, self.a * unsubtracted, 0)
            - Expression.IF(self.b, self.b * counterterm, 0)
            + Expression.IF(self.c, self.c * integrated, 0)
        )

    def components(self):
        """Outputs suitable for joint optimization and component diagnostics."""
        return (
            self.unsubtracted(),
            self.combined_counterterms(),
            self.integrated_counterterm(),
        )
