from functools import lru_cache

import numpy as np
from symbolica import Expression, N, S

from .symbolic import IMAG, ON_SHELL, REAL, THETA, function_definitions
from .symbolica_vectors import SymbolicaLorenzVec, SymbolicaVec

HALF = N(1) / N(2)
EPS = N(np.finfo(np.float64).smallest_subnormal)
I_EPS = Expression.I * EPS


def exp_mask(x, center, width):
    mask = (-((center - x) ** 2) / width**2).exp()
    norm = Expression.PI.sqrt() * width * (center**2 + width**2 / 2)
    return mask / norm


def theta_mask(x, center, width):
    mask = THETA(width - (x - center).abs())
    norm = 2 * width * (center**2 + width**2 / 3)
    return mask / norm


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
    r = k.squared().sqrt()
    k_hat: SymbolicaVec = k.normalized()

    # The context sorts the offsets by increasing energy.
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

        root = d.sqrt()
        return [
            (-b + root) / (2 * a) + I_EPS,
            (-b - root) / (2 * a) - I_EPS,
        ]

    def ddk_eta(self, i, j, k):
        """
        returns the partial derivative of the e-surface (i,j) with respect to k along the direction k_hat
        """
        d1 = self.k_hat * (k - self.qs[i].spatial()) / self.ose(i, k)
        d2 = self.k_hat * (k - self.qs[j].spatial()) / self.ose(j, k)
        return d1 + d2

    def eta_min(self, i, j):
        """Return the minimum for real masses, continued to complex masses."""
        q = self.qs[i] - self.qs[j]
        return (
            q.spatial().squared() + (self.masses[i] + self.masses[j]) ** 2
        ).sqrt() + q.t()

    def _surface_selector(self, i, j):
        # Equal-energy pairs have no isolated threshold pole to subtract.
        energy_gap = self.qs[j].t() - self.qs[i].t()
        return Expression.IF(
            THETA(energy_gap), THETA(self.max_eta_min - self.eta_min(i, j)), 0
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
                selector = THETA(N(1e-8) - self.e_surf(i, j, k_star).abs())

            selector *= THETA(self.max_imag_root - IMAG(r_star).abs())

            factor = Expression.IF(
                selector,
                self.collect_other_etas(i, j, k_star)
                * self.prefactor(k_star)
                / self.ddk_eta(i, j, k_star),
                0,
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

    def _subtraction_center(self, r_star):
        """Return the center of the disk or real interval."""
        center = N(0) if self.center_counterterm_region_at_origin else REAL(r_star)
        if self.use_complex_dist:
            center += Expression.I * IMAG(r_star)
        return center

    def combined_counterterms(self):
        """
        returns the counterterm of the integrand at self.k
        """
        ct = N(0)
        for i, j in self.counterterm_eta_indices:
            surface = N(0)
            for factor, r_star in self.e_surf_counterterm(i, j):
                center = self._subtraction_center(r_star)
                distance = (
                    self.r
                    if self.center_counterterm_region_at_origin
                    and not self.use_complex_dist
                    else (self.r - center).abs()
                )
                surface += Expression.IF(
                    THETA(self.subtraction_radius - distance),
                    factor * (r_star / self.r) ** N(2) / (self.r - r_star),
                    0,
                )
            ct += Expression.IF(self._surface_selector(i, j), surface, 0)
        # The radial direction is undefined at this single point.
        return Expression.IF(self.r, ct, 0)

    def integrated_counterterm(self):
        """
        returns the radially integrated counterterm along the direction self.k_hat
        """
        ct = N(0)
        for i, j in self.counterterm_eta_indices:
            surface = N(0)
            for factor, r_star in self.e_surf_counterterm(i, j):
                window_center = self._subtraction_center(r_star)
                center = REAL(window_center)
                half_width_squared = (
                    self.subtraction_radius**2 - IMAG(window_center) ** 2
                )
                half_width = (
                    half_width_squared.sqrt()
                    if self.use_complex_dist
                    else self.subtraction_radius
                )
                offset = center - r_star
                integrated = (offset + half_width).log() - (offset - half_width).log()

                if self.smooth_mask:
                    mask = exp_mask(self.r, center, self.mask_width)
                else:
                    mask = theta_mask(self.r, center, self.mask_width)

                surface += Expression.IF(
                    THETA(half_width_squared),
                    factor * r_star ** N(2) * integrated * mask,
                    0,
                )
            ct += Expression.IF(self._surface_selector(i, j), surface, 0)
        return Expression.IF(self.r, ct, 0)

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
