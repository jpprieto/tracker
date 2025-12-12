#!/usr/bin/env python3
"""
MLG MODEL v4.0 - Maxian, Longhini, Glotzer (2025)
A Minimal Mathematical Model for Polarity Establishment and Cytokinesis

Journal of Cell Science (2025) 138, jcs264093
https://doi.org/10.1242/jcs.264093
"""

import copy
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


# =============================================================================
# NUMPY COMPATIBILITY LAYER
# =============================================================================

def integrate_trapz(y: np.ndarray, x: np.ndarray = None) -> float:
    """Backwards/forwards compatible trapezoidal rule."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x) if x is not None else np.trapezoid(y)
    return np.trapz(y, x) if x is not None else np.trapz(y)


class SimulationMode(Enum):
    POLARIZATION = "polarization"
    CYTOKINESIS = "cytokinesis"


PAPER_PARAMETERS = {
    "L": 134.0,
    "a_major": 27.0,
    "a_minor": 15.0,
    "k_off_M": 1.0 / 15.0,
    "k_off_E_cyto": 1.0 / 3.0,
    "k_off_E_polar": 0.40,
    "D": 0.1,
    "ell": 13.0,
    "sigma_0_hat": 0.6,
    "K_EM": 9.0,
    "K_fb": 3.6,
    "k_nonlin": 2,
    "K_ME": 2.5,
    "K_AE": 1.3,
    "A_sat": 0.25,
    "E_bound_frac": 0.10,
    "M_bound_frac": 0.30,
    "kappa_inac": 0.01,
    "centrosome_dist_polar": 1.9,
    "sigma_c_polar": 0.175,
    "C0_over_D_polar": 1.0 / 32.0,
    "sigma_c_cyto": 0.7,
    "C0_over_D_cyto": 1.0,
}


@dataclass
class GeometryParams:
    L: float = 134.0
    a_major: float = 27.0
    a_minor: float = 15.0
    N_cortex: int = 200

    @property
    def dx(self) -> float:
        return 1.0 / (self.N_cortex - 1)

    @property
    def aspect_ratio(self) -> float:
        return self.a_major / self.a_minor

    def theta_to_arclength(self, theta: np.ndarray) -> np.ndarray:
        dx_dtheta = -self.a_major * np.sin(theta)
        dy_dtheta = self.a_minor * np.cos(theta)
        ds_dtheta = np.sqrt(dx_dtheta ** 2 + dy_dtheta ** 2)

        arclength = np.zeros_like(theta)
        for i in range(1, len(theta)):
            arclength[i] = (
                arclength[i - 1]
                + 0.5 * (ds_dtheta[i] + ds_dtheta[i - 1]) * (theta[i] - theta[i - 1])
            )

        if arclength[-1] > 0:
            arclength = arclength / arclength[-1]

        return arclength

    def arclength_to_xy(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        theta_fine = np.linspace(0, 2 * np.pi, 1000)
        s_fine = self.theta_to_arclength(theta_fine)
        theta_interp = interp1d(
            s_fine, theta_fine, kind="linear", bounds_error=False, fill_value=(0, 2 * np.pi)
        )
        theta = theta_interp(s)
        x = self.a_major * np.cos(theta)
        y = self.a_minor * np.sin(theta)
        return x, y

    @classmethod
    def from_paper(cls, N_cortex: int = 200) -> "GeometryParams":
        return cls(
            L=PAPER_PARAMETERS["L"],
            a_major=PAPER_PARAMETERS["a_major"],
            a_minor=PAPER_PARAMETERS["a_minor"],
            N_cortex=N_cortex,
        )


@dataclass
class TimescaleParams:
    k_off_M: float = 1.0 / 15.0
    k_off_E: float = 1.0 / 3.0

    @property
    def tau_M(self) -> float:
        return 1.0 / self.k_off_M

    @property
    def tau_E(self) -> float:
        return 1.0 / self.k_off_E

    @property
    def K_off_E(self) -> float:
        return self.k_off_E / self.k_off_M

    def dimensional_time(self, t_hat: float) -> float:
        return t_hat * self.tau_M

    def dimensionless_time(self, t_sec: float) -> float:
        return t_sec / self.tau_M

    @classmethod
    def for_polarization(cls) -> "TimescaleParams":
        return cls(k_off_M=PAPER_PARAMETERS["k_off_M"], k_off_E=PAPER_PARAMETERS["k_off_E_polar"])

    @classmethod
    def for_cytokinesis(cls) -> "TimescaleParams":
        return cls(k_off_M=PAPER_PARAMETERS["k_off_M"], k_off_E=PAPER_PARAMETERS["k_off_E_cyto"])


@dataclass
class DiffusionParams:
    D: float = 0.1

    def dimensionless(self, L: float, k_off_M: float) -> float:
        return self.D / (L ** 2 * k_off_M)

    @classmethod
    def from_paper(cls) -> "DiffusionParams":
        return cls(D=PAPER_PARAMETERS["D"])


@dataclass
class MechanicsParams:
    ell: float = 13.0
    sigma_0_hat: float = 0.6

    def ell_hat(self, L: float) -> float:
        return self.ell / L

    @classmethod
    def from_paper(cls) -> "MechanicsParams":
        return cls(ell=PAPER_PARAMETERS["ell"], sigma_0_hat=PAPER_PARAMETERS["sigma_0_hat"])


@dataclass
class CortexKinetics:
    K_EM: float = 9.0
    K_fb: float = 3.6
    k: int = 2
    K_ME: float = 2.5
    K_AE: float = 1.3
    A_sat: float = 0.25
    E_bound_frac: float = 0.10
    M_bound_frac: float = 0.30
    K_on_E: float = field(init=False, default=None)

    def compute_K_on_E(self, K_off_E: float) -> float:
        E_frac = self.E_bound_frac
        M_frac = self.M_bound_frac
        myosin_factor = 1.0 + self.K_ME * M_frac
        E_c = 1.0 - E_frac
        self.K_on_E = K_off_E * E_frac / (myosin_factor * E_c)
        return self.K_on_E

    def validate_steady_state(self, K_off_E: float) -> Dict[str, float]:
        E = self.E_bound_frac
        M = self.M_bound_frac
        E_c = 1.0 - E
        M_c = 1.0 - M
        binding_E = self.K_on_E * (1 + self.K_ME * M) * E_c
        unbinding_E = K_off_E * E
        binding_M = self.K_EM * E * M_c
        unbinding_M = M + self.K_fb * M ** self.k
        return {
            "ECT2_binding": binding_E,
            "ECT2_unbinding": unbinding_E,
            "ECT2_balance": binding_E - unbinding_E,
            "Myosin_binding": binding_M,
            "Myosin_unbinding": unbinding_M,
            "Myosin_balance": binding_M - unbinding_M,
        }

    @classmethod
    def from_paper(cls, k: int = 2) -> "CortexKinetics":
        if k == 2:
            return cls(
                K_EM=9.0,
                K_fb=3.6,
                k=2,
                K_ME=2.5,
                K_AE=1.3,
                A_sat=0.25,
                E_bound_frac=0.10,
                M_bound_frac=0.30,
            )
        if k == 3:
            return cls(
                K_EM=6.5,
                K_fb=5.25,
                k=3,
                K_ME=1.5,
                K_AE=1.3,
                A_sat=0.25,
                E_bound_frac=0.10,
                M_bound_frac=0.30,
            )
        raise ValueError(f"Paper only uses k=2 or k=3, got k={k}")


@dataclass
class CentrosomeConfig:
    positions: np.ndarray = None
    sigma_c: float = 0.7
    C0_over_D: float = 1.0
    kappa_inac: float = 0.01

    def __post_init__(self):
        if self.positions is None:
            self.positions = np.array([[0.0, 0.0]])
        else:
            self.positions = np.atleast_2d(self.positions)

    @property
    def decay_length(self) -> float:
        return 1.0 / np.sqrt(self.kappa_inac) if self.kappa_inac > 0 else np.inf

    @classmethod
    def for_polarization(cls, dist_from_cortex: float = 1.9, a_major: float = 27.0) -> "CentrosomeConfig":
        x_pos = a_major - dist_from_cortex
        positions = np.array([[x_pos, 0.0], [x_pos, 0.0]])
        return cls(
            positions=positions,
            sigma_c=PAPER_PARAMETERS["sigma_c_polar"],
            C0_over_D=PAPER_PARAMETERS["C0_over_D_polar"],
            kappa_inac=PAPER_PARAMETERS["kappa_inac"],
        )

    @classmethod
    def for_cytokinesis(cls, ant_x: float = -12.0, post_x: float = 12.0) -> "CentrosomeConfig":
        positions = np.array([[ant_x, 0.0], [post_x, 0.0]])
        return cls(
            positions=positions,
            sigma_c=PAPER_PARAMETERS["sigma_c_cyto"],
            C0_over_D=PAPER_PARAMETERS["C0_over_D_cyto"],
            kappa_inac=PAPER_PARAMETERS["kappa_inac"],
        )

    @classmethod
    def from_figure_3A(cls, dist_um: float, a_major: float = 27.0) -> "CentrosomeConfig":
        return cls.for_polarization(dist_from_cortex=dist_um, a_major=a_major)


@dataclass
class MLGParameters:
    geometry: GeometryParams = field(default_factory=GeometryParams.from_paper)
    timescales: TimescaleParams = field(default_factory=TimescaleParams.for_polarization)
    diffusion: DiffusionParams = field(default_factory=DiffusionParams.from_paper)
    mechanics: MechanicsParams = field(default_factory=MechanicsParams.from_paper)
    cortex: CortexKinetics = field(default_factory=lambda: CortexKinetics.from_paper(k=2))
    centrosomes: CentrosomeConfig = field(default_factory=lambda: CentrosomeConfig.for_polarization())
    D_hat: float = field(init=False, default=None)
    ell_hat: float = field(init=False, default=None)

    def __post_init__(self):
        self._compute_dimensionless()
        self._compute_binding_rates()

    def _compute_dimensionless(self):
        L = self.geometry.L
        k_off_M = self.timescales.k_off_M
        self.D_hat = self.diffusion.dimensionless(L, k_off_M)
        self.ell_hat = self.mechanics.ell_hat(L)

    def _compute_binding_rates(self):
        K_off_E = self.timescales.K_off_E
        self.cortex.compute_K_on_E(K_off_E)

    @classmethod
    def for_polarization(cls, centrosome_dist: float = 1.9) -> "MLGParameters":
        geom = GeometryParams.from_paper()
        return cls(
            geometry=geom,
            timescales=TimescaleParams.for_polarization(),
            diffusion=DiffusionParams.from_paper(),
            mechanics=MechanicsParams.from_paper(),
            cortex=CortexKinetics.from_paper(k=2),
            centrosomes=CentrosomeConfig.for_polarization(dist_from_cortex=centrosome_dist, a_major=geom.a_major),
        )

    @classmethod
    def for_cytokinesis(cls, ant_x: float = -12.0, post_x: float = 12.0) -> "MLGParameters":
        return cls(
            geometry=GeometryParams.from_paper(),
            timescales=TimescaleParams.for_cytokinesis(),
            diffusion=DiffusionParams.from_paper(),
            mechanics=MechanicsParams.from_paper(),
            cortex=CortexKinetics.from_paper(k=2),
            centrosomes=CentrosomeConfig.for_cytokinesis(ant_x=ant_x, post_x=post_x),
        )

    @classmethod
    def from_figure_3(cls, centrosome_dist_um: float) -> "MLGParameters":
        return cls.for_polarization(centrosome_dist=centrosome_dist_um)

    def with_centrosome_dist(self, dist_um: float) -> "MLGParameters":
        new_params = copy.deepcopy(self)
        new_params.centrosomes = CentrosomeConfig.for_polarization(dist_from_cortex=dist_um, a_major=self.geometry.a_major)
        return new_params

    def summary(self) -> str:
        validation = self.cortex.validate_steady_state(self.timescales.K_off_E)
        lines = [
            "=" * 70,
            "MLG MODEL v4.0 PARAMETERS (with paper references)",
            "=" * 70,
            "",
            "GEOMETRY:",
            f"  Perimeter L = {self.geometry.L} μm",
            f"  Ellipse: {self.geometry.a_major} × {self.geometry.a_minor} μm",
            f"  N_cortex = {self.geometry.N_cortex} points",
            "",
            "TIMESCALES:",
            f"  Myosin lifetime τ_M = {self.timescales.tau_M:.1f} s",
            f"  ECT-2 lifetime τ_E = {self.timescales.tau_E:.2f} s",
            f"  K^E_off (dimensionless) = {self.timescales.K_off_E:.2f}",
            "",
            "DIFFUSION:",
            f"  D = {self.diffusion.D} μm²/s",
            f"  D̂ (dimensionless) = {self.D_hat:.2e}",
            "",
            "MECHANICS:",
            f"  ℓ = {self.mechanics.ell} μm",
            f"  ℓ̂ (dimensionless) = {self.ell_hat:.3f}",
            f"  σ̂₀ = {self.mechanics.sigma_0_hat}",
            "",
            "CORTEX KINETICS:",
            f"  K_EM = {self.cortex.K_EM} (ECT-2 → Myosin)",
            f"  K_fb = {self.cortex.K_fb}, k = {self.cortex.k}",
            f"  K_ME = {self.cortex.K_ME} (Myosin → ECT-2 indirect)",
            f"  K_AE = {self.cortex.K_AE} (AIR-1 inhibition)",
            f"  A_sat = {self.cortex.A_sat}",
            f"  K^E_on = {self.cortex.K_on_E:.4f} (computed)",
            "",
            "STEADY STATE VALIDATION:",
            f"  ECT-2 balance: {validation['ECT2_balance']:.2e} (should be ~0)",
            f"  Myosin balance: {validation['Myosin_balance']:.2e} (should be ~0)",
            "",
            "CENTROSOMES:",
            f"  Positions: {self.centrosomes.positions}",
            f"  σ_c = {self.centrosomes.sigma_c} μm",
            f"  C₀/D = {self.centrosomes.C0_over_D}",
            f"  κ_inac = {self.centrosomes.kappa_inac} μm⁻²",
            f"  Decay length λ = {self.centrosomes.decay_length:.1f} μm",
            "",
            "=" * 70,
        ]
        return "\n".join(lines)


class AIR1Solver:
    def __init__(self, params: MLGParameters, N_mesh: int = 80):
        self.params = params
        self.a_major = params.geometry.a_major
        self.a_minor = params.geometry.a_minor
        self.N_cortex = params.geometry.N_cortex
        self.N_mesh = N_mesh
        self._setup_cortex_boundary()

    def _setup_cortex_boundary(self):
        theta = np.linspace(0, 2 * np.pi, self.N_cortex, endpoint=False)
        self.theta = theta
        self.x_cortex = self.a_major * np.cos(theta)
        self.y_cortex = self.a_minor * np.sin(theta)
        dx_dtheta = -self.a_major * np.sin(theta)
        dy_dtheta = self.a_minor * np.cos(theta)
        ds = np.sqrt(dx_dtheta ** 2 + dy_dtheta ** 2)
        dtheta = theta[1] - theta[0]
        arclength_cumulative = np.cumsum(ds) * dtheta
        self.arclength = arclength_cumulative / arclength_cumulative[-1]

    def solve(self, centrosome_config: CentrosomeConfig = None, method: str = "fem", max_iter: int = 5000, tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
        if centrosome_config is None:
            centrosome_config = self.params.centrosomes
        positions = centrosome_config.positions
        if positions is None or len(positions) == 0:
            return self.arclength.copy(), np.zeros(self.N_cortex)
        if method == "fem":
            return self._solve_fem(centrosome_config, max_iter, tol)
        return self._solve_analytical(centrosome_config)

    def _solve_fem(self, centrosome_config: CentrosomeConfig, max_iter: int = 5000, tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
        N = self.N_mesh
        x_range = self.a_major * 1.05
        y_range = self.a_minor * 1.05
        x = np.linspace(-x_range, x_range, N)
        y = np.linspace(-y_range, y_range, N)
        dx = x[1] - x[0]
        X, Y = np.meshgrid(x, y)
        mask = (X / self.a_major) ** 2 + (Y / self.a_minor) ** 2 <= 1.0
        source = np.zeros_like(X)
        sigma_c = centrosome_config.sigma_c
        C0_over_D = centrosome_config.C0_over_D
        for pos in centrosome_config.positions:
            r2 = (X - pos[0]) ** 2 + (Y - pos[1]) ** 2
            source += C0_over_D / (2 * np.pi * sigma_c ** 2) * np.exp(-r2 / (2 * sigma_c ** 2))
        a = np.zeros_like(X)
        kappa = centrosome_config.kappa_inac
        omega = 1.6
        for _ in range(max_iter):
            a_old = a.copy()
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    if not mask[i, j]:
                        continue
                    a_ip = a[i + 1, j] if mask[i + 1, j] else a[i, j]
                    a_im = a[i - 1, j] if mask[i - 1, j] else a[i, j]
                    a_jp = a[i, j + 1] if mask[i, j + 1] else a[i, j]
                    a_jm = a[i, j - 1] if mask[i, j - 1] else a[i, j]
                    laplacian_neighbors = (a_ip + a_im + a_jp + a_jm) / dx ** 2
                    denom = 4.0 / dx ** 2 + kappa
                    a_new = (laplacian_neighbors + source[i, j]) / denom
                    a[i, j] = (1 - omega) * a[i, j] + omega * a_new
            change = np.max(np.abs((a - a_old) * mask))
            if change < tol:
                break
        interp = RegularGridInterpolator((y, x), a, method="linear", bounds_error=False, fill_value=0)
        points = np.column_stack([self.y_cortex, self.x_cortex])
        A_boundary = interp(points)
        A_boundary = np.maximum(A_boundary, 0)
        if np.max(A_boundary) > 0:
            A_boundary = A_boundary / np.max(A_boundary)
        return self.arclength.copy(), A_boundary

    def _solve_analytical(self, centrosome_config: CentrosomeConfig) -> Tuple[np.ndarray, np.ndarray]:
        decay_length = centrosome_config.decay_length
        sigma_c = centrosome_config.sigma_c
        C0_over_D = centrosome_config.C0_over_D
        A = np.zeros(self.N_cortex)
        for pos in centrosome_config.positions:
            dist = np.sqrt((self.x_cortex - pos[0]) ** 2 + (self.y_cortex - pos[1]) ** 2)
            dist = np.maximum(dist, sigma_c)
            contribution = C0_over_D * np.exp(-dist / decay_length) / np.sqrt(dist + 0.1)
            A += contribution
        if np.max(A) > 0:
            A = A / np.max(A)
        return self.arclength.copy(), A


class CortexModel:
    def __init__(self, params: MLGParameters):
        self.params = params
        self.N = params.geometry.N_cortex
        self.dx = params.geometry.dx
        self.x = np.linspace(0, 1, self.N, endpoint=False)
        self._build_operators()
        self.A = np.zeros(self.N)
        self.E = None
        self.M = None
        self.v = None

    def _build_operators(self):
        N = self.N
        dx = 1.0 / N
        D1 = np.zeros((N, N))
        for i in range(N):
            D1[i, (i + 1) % N] = 1.0
            D1[i, (i - 1) % N] = -1.0
        self.D1 = D1 / (2 * dx)
        D2 = np.zeros((N, N))
        for i in range(N):
            D2[i, (i + 1) % N] = 1.0
            D2[i, i] = -2.0
            D2[i, (i - 1) % N] = 1.0
        self.D2 = D2 / dx ** 2
        ell_hat = self.params.ell_hat
        self.vel_operator = np.eye(N) - ell_hat ** 2 * self.D2
        self.vel_operator_sparse = csr_matrix(self.vel_operator)

    def set_air1_profile(self, A: np.ndarray):
        if len(A) != self.N:
            x_old = np.linspace(0, 1, len(A))
            A = np.interp(self.x, x_old, A, period=1)
        self.A = A.copy()

    def initialize(self, mode: str = "uniform", perturbation: float = 0.01, seed: int = None):
        if seed is not None:
            np.random.seed(seed)
        E_frac = self.params.cortex.E_bound_frac
        M_frac = self.params.cortex.M_bound_frac
        if mode == "uniform":
            self.E = np.ones(self.N) * E_frac
            self.M = np.ones(self.N) * M_frac
        elif mode == "perturbed":
            self.E = E_frac * (1 + perturbation * (np.random.rand(self.N) - 0.5))
            self.M = M_frac * (1 + perturbation * (np.random.rand(self.N) - 0.5))
        elif mode == "air1_driven":
            air1_effect = 1 - 0.5 * perturbation * self.A / (self.A.max() + 1e-10)
            self.E = E_frac * air1_effect
            self.M = M_frac * air1_effect
            self.E = self.E * E_frac / np.mean(self.E)
            self.M = self.M * M_frac / np.mean(self.M)
        else:
            raise ValueError(f"Unknown initialization mode: {mode}")
        self.E = np.maximum(self.E, 1e-10)
        self.M = np.maximum(self.M, 1e-10)
        self.v = np.zeros(self.N)
        self.solve_velocity()

    def solve_velocity(self):
        ell_hat = self.params.ell_hat
        rhs = ell_hat * self.D1 @ self.M
        self.v = spsolve(self.vel_operator_sparse, rhs)
        return self.v

    def compute_cytoplasmic_pools(self) -> Tuple[float, float]:
        dx = 1.0 / self.N
        E_c = max(0, 1 - np.sum(self.E) * dx)
        M_c = max(0, 1 - np.sum(self.M) * dx)
        return E_c, M_c

    def compute_rhs(self, E: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        E = np.maximum(E, 0)
        M = np.maximum(M, 0)
        self.E = E
        self.M = M
        self.solve_velocity()
        v = self.v
        E_c, M_c = self.compute_cytoplasmic_pools()
        p = self.params
        D_hat = p.D_hat
        sigma_0 = p.mechanics.sigma_0_hat
        K_on_E = p.cortex.K_on_E
        K_off_E = p.timescales.K_off_E
        K_ME = p.cortex.K_ME
        K_AE = p.cortex.K_AE
        A_sat = p.cortex.A_sat
        K_EM = p.cortex.K_EM
        K_fb = p.cortex.K_fb
        k = p.cortex.k
        A = self.A
        dE_dx = self.D1 @ E
        dv_dx = self.D1 @ v
        advection_E = -sigma_0 * (v * dE_dx + E * dv_dx)
        diffusion_E = D_hat * (self.D2 @ E)
        binding_E = K_on_E * (1 + K_ME * M) * E_c
        air1_factor = 1 + K_AE * A / (A_sat + A + 1e-10)
        unbinding_E = -K_off_E * air1_factor * E
        dE_dt = advection_E + diffusion_E + binding_E + unbinding_E
        dM_dx = self.D1 @ M
        advection_M = -sigma_0 * (v * dM_dx + M * dv_dx)
        diffusion_M = D_hat * (self.D2 @ M)
        binding_M = K_EM * E * M_c
        unbinding_M = -M
        feedback_M = -K_fb * M ** k
        dM_dt = advection_M + diffusion_M + binding_M + unbinding_M + feedback_M
        return dE_dt, dM_dt

    def step_euler(self, dt: float):
        dE_dt, dM_dt = self.compute_rhs(self.E, self.M)
        self.E = np.maximum(self.E + dt * dE_dt, 0)
        self.M = np.maximum(self.M + dt * dM_dt, 0)
        self.solve_velocity()

    def step_rk4(self, dt: float):
        E0, M0 = self.E.copy(), self.M.copy()
        dE1, dM1 = self.compute_rhs(E0, M0)
        E1 = np.maximum(E0 + 0.5 * dt * dE1, 0)
        M1 = np.maximum(M0 + 0.5 * dt * dM1, 0)
        dE2, dM2 = self.compute_rhs(E1, M1)
        E2 = np.maximum(E0 + 0.5 * dt * dE2, 0)
        M2 = np.maximum(M0 + 0.5 * dt * dM2, 0)
        dE3, dM3 = self.compute_rhs(E2, M2)
        E3 = np.maximum(E0 + dt * dE3, 0)
        M3 = np.maximum(M0 + dt * dM3, 0)
        dE4, dM4 = self.compute_rhs(E3, M3)
        self.E = np.maximum(E0 + (dt / 6) * (dE1 + 2 * dE2 + 2 * dE3 + dE4), 0)
        self.M = np.maximum(M0 + (dt / 6) * (dM1 + 2 * dM2 + 2 * dM3 + dM4), 0)
        self.solve_velocity()


class CoordinateTransform:
    @staticmethod
    def full_to_half(x_hat: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        N = len(x_hat)
        N_half = N // 2
        xi_first = -2 * x_hat[:N_half]
        y_first = y[:N_half]
        xi_second = -2 * (1 - x_hat[N_half:])
        y_second = y[N_half:]
        xi = np.linspace(-1, 0, N_half)
        y_avg = 0.5 * (
            np.interp(-xi, -xi_first[::-1], y_first[::-1]) + np.interp(-xi, -xi_second, y_second)
        )
        return xi, y_avg

    @staticmethod
    def half_to_display(xi: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return xi, y


class MLGModel:
    def __init__(self, params: MLGParameters = None):
        if params is None:
            params = MLGParameters.for_polarization()
        self.params = params
        self.air1_solver = AIR1Solver(params)
        self.cortex = CortexModel(params)
        self._clear_history()
        self._update_air1()

    def _clear_history(self):
        self.history = {"t": [], "E": [], "M": [], "v": [], "A": [], "E_c": [], "M_c": []}

    def _update_air1(self, method: str = "fem"):
        arclength, A = self.air1_solver.solve(self.params.centrosomes, method=method)
        self.cortex.set_air1_profile(A)
        self.arclength = arclength

    def set_centrosome_positions(self, positions: np.ndarray, sigma_c: float = None, C0_over_D: float = None):
        self.params.centrosomes.positions = np.atleast_2d(positions)
        if sigma_c is not None:
            self.params.centrosomes.sigma_c = sigma_c
        if C0_over_D is not None:
            self.params.centrosomes.C0_over_D = C0_over_D
        self._update_air1()

    def set_centrosome_distance(self, dist_um: float):
        a_major = self.params.geometry.a_major
        x_pos = a_major - dist_um
        positions = np.array([[x_pos, 0.0], [x_pos, 0.0]])
        self.set_centrosome_positions(positions)

    def initialize(self, mode: str = "air1_driven", perturbation: float = 0.01, seed: int = 42):
        self.cortex.initialize(mode=mode, perturbation=perturbation, seed=seed)
        self._clear_history()

    def simulate(self, T: float, dt: float = 0.01, save_interval: int = 10, method: str = "rk4", verbose: bool = False) -> Dict:
        n_steps = int(T / dt)
        step_func = self.cortex.step_rk4 if method == "rk4" else self.cortex.step_euler
        if verbose:
            print(f"Running simulation: T={T} ({T * self.params.timescales.tau_M / 60:.1f} min)")
        for i in range(n_steps):
            if i % save_interval == 0:
                t = i * dt
                E_c, M_c = self.cortex.compute_cytoplasmic_pools()
                self.history["t"].append(t)
                self.history["E"].append(self.cortex.E.copy())
                self.history["M"].append(self.cortex.M.copy())
                self.history["v"].append(self.cortex.v.copy())
                self.history["A"].append(self.cortex.A.copy())
                self.history["E_c"].append(E_c)
                self.history["M_c"].append(M_c)
                if verbose and i % (save_interval * 100) == 0:
                    t_min = t * self.params.timescales.tau_M / 60
                    print(f"  t = {t:.2f} ({t_min:.2f} min)")
            step_func(dt)
        t = n_steps * dt
        E_c, M_c = self.cortex.compute_cytoplasmic_pools()
        self.history["t"].append(t)
        self.history["E"].append(self.cortex.E.copy())
        self.history["M"].append(self.cortex.M.copy())
        self.history["v"].append(self.cortex.v.copy())
        self.history["A"].append(self.cortex.A.copy())
        self.history["E_c"].append(E_c)
        self.history["M_c"].append(M_c)
        for key in self.history:
            self.history[key] = np.array(self.history[key])
        return self.history

    def compute_asymmetry_metrics(self) -> Dict:
        E_final = self.history["E"][-1]
        M_final = self.history["M"][-1]
        x = self.cortex.x
        post_mask = (x < 0.10) | (x > 0.90)
        ant_mask = (x > 0.40) & (x < 0.60)
        E_post = np.mean(E_final[post_mask])
        E_ant = np.mean(E_final[ant_mask])
        M_post = np.mean(M_final[post_mask])
        M_ant = np.mean(M_final[ant_mask])
        return {
            "E_anterior": E_ant,
            "E_posterior": E_post,
            "E_AP_ratio": E_ant / (E_post + 1e-10),
            "M_anterior": M_ant,
            "M_posterior": M_post,
            "M_AP_ratio": M_ant / (M_post + 1e-10),
        }

    def compute_flow_metrics(self) -> Dict:
        v_final = self.history["v"][-1]
        tau_M = self.params.timescales.tau_M
        L = self.params.geometry.L
        sigma_0 = self.params.mechanics.sigma_0_hat
        v_physical = v_final * sigma_0 * L * (1 / tau_M) * 60
        return {
            "v_max_dimless": np.max(np.abs(v_final)),
            "v_max_um_per_min": np.max(np.abs(v_physical)),
            "v_mean_dimless": np.mean(v_final),
            "v_physical": v_physical,
        }

    def get_half_perimeter_profiles(self) -> Dict:
        x = self.cortex.x
        E = self.history["E"][-1]
        M = self.history["M"][-1]
        v = self.history["v"][-1]
        A = self.cortex.A
        xi, E_half = CoordinateTransform.full_to_half(x, E)
        _, M_half = CoordinateTransform.full_to_half(x, M)
        _, v_half = CoordinateTransform.full_to_half(x, v)
        _, A_half = CoordinateTransform.full_to_half(x, A)
        return {"xi": xi, "E": E_half, "M": M_half, "v": v_half, "A": A_half}


def plot_results_paper_style(model: MLGModel, figsize: Tuple[int, int] = (14, 10), save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    x = model.cortex.x
    t = model.history["t"]
    E_hist = np.array(model.history["E"])
    M_hist = np.array(model.history["M"])
    v_hist = np.array(model.history["v"])
    tau_M = model.params.timescales.tau_M
    t_real = t * tau_M / 60
    N_times = len(t)
    N_half = len(x) // 2
    xi = np.linspace(-1, 0, N_half)
    E_half_hist = np.zeros((N_times, N_half))
    M_half_hist = np.zeros((N_times, N_half))
    v_half_hist = np.zeros((N_times, N_half))
    for i in range(N_times):
        _, E_half_hist[i] = CoordinateTransform.full_to_half(x, E_hist[i])
        _, M_half_hist[i] = CoordinateTransform.full_to_half(x, M_hist[i])
        _, v_half_hist[i] = CoordinateTransform.full_to_half(x, v_hist[i])
    ax = axes[0, 0]
    im = ax.imshow(
        E_half_hist,
        aspect="auto",
        extent=[xi[0], xi[-1], t_real[-1], t_real[0]],
        cmap="viridis",
        interpolation="bilinear",
    )
    ax.set_xlabel("Relative distance from posterior", fontsize=11)
    ax.set_ylabel("Time (min)", fontsize=11)
    ax.set_title("A. ECT-2 Spatiotemporal Dynamics", fontsize=12, fontweight="bold")
    ax.text(-0.95, 0.5, "A", color="white", fontsize=10, transform=ax.transAxes)
    ax.text(-0.05, 0.5, "P", color="white", fontsize=10, transform=ax.transAxes)
    plt.colorbar(im, ax=ax, label="ECT-2 Concentration")
    ax = axes[0, 1]
    ax.plot(xi, E_half_hist[-1], "b-", linewidth=2, label="ECT-2")
    ax.plot(xi, M_half_hist[-1], "r-", linewidth=2, label="Myosin")
    ax.axvline(-0.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.5)
    ax.set_xlabel("Relative distance from posterior", fontsize=11)
    ax.set_ylabel("Concentration (dimensionless)", fontsize=11)
    ax.set_title("B. Final Spatial Profiles", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_xlim([-1, 0])
    ax.text(0.02, 0.95, "A", fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax.text(0.95, 0.95, "P", fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax = axes[1, 0]
    im = ax.imshow(
        M_half_hist,
        aspect="auto",
        extent=[xi[0], xi[-1], t_real[-1], t_real[0]],
        cmap="Reds",
        interpolation="bilinear",
    )
    ax.set_xlabel("Relative distance from posterior", fontsize=11)
    ax.set_ylabel("Time (min)", fontsize=11)
    ax.set_title("C. Myosin Accumulation", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Myosin Concentration")
    ax = axes[1, 1]
    n_times = len(t)
    time_indices = [0, n_times // 4, n_times // 2, 3 * n_times // 4, -1]
    colors = plt.cm.Blues(np.linspace(0.3, 1, len(time_indices)))
    for i, ti in enumerate(time_indices):
        t_min = t_real[ti]
        ax.plot(xi, v_half_hist[ti], color=colors[i], linewidth=2, label=f"t = {t_min:.1f} min", alpha=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Relative distance from posterior", fontsize=11)
    ax.set_ylabel("Flow Velocity (dimensionless)", fontsize=11)
    ax.set_title("D. Cortical Flow Development", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(alpha=0.3)
    ax.set_xlim([-1, 0])
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_results_full_perimeter(model: MLGModel, figsize: Tuple[int, int] = (14, 10), save_path: str = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    x = model.cortex.x
    t = model.history["t"]
    E_hist = np.array(model.history["E"])
    M_hist = np.array(model.history["M"])
    v_hist = np.array(model.history["v"])
    tau_M = model.params.timescales.tau_M
    t_real = t * tau_M / 60
    x_rel = x - 0.5
    ax = axes[0, 0]
    im = ax.imshow(
        E_hist,
        aspect="auto",
        extent=[x_rel[0], x_rel[-1], t_real[-1], t_real[0]],
        cmap="viridis",
        interpolation="bilinear",
    )
    ax.set_xlabel("Position (rel. to anterior)", fontsize=11)
    ax.set_ylabel("Time (min)", fontsize=11)
    ax.set_title("A. ECT-2 (Full Perimeter)", fontsize=12, fontweight="bold")
    ax.axvline(0, color="white", linestyle="--", alpha=0.5, linewidth=1)
    ax.text(-0.45, 0.05, "P", color="white", fontsize=10, transform=ax.transData)
    ax.text(0, 0.05, "A", color="white", fontsize=10, transform=ax.transData)
    ax.text(0.45, 0.05, "P", color="white", fontsize=10, transform=ax.transData)
    plt.colorbar(im, ax=ax, label="ECT-2")
    ax = axes[0, 1]
    ax.plot(x_rel, E_hist[-1], "b-", linewidth=2, label="ECT-2")
    ax.plot(x_rel, M_hist[-1], "r-", linewidth=2, label="Myosin")
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Position (rel. to anterior)", fontsize=11)
    ax.set_ylabel("Concentration", fontsize=11)
    ax.set_title("B. Final Profiles (Full Perimeter)", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    ax = axes[1, 0]
    im = ax.imshow(
        M_hist,
        aspect="auto",
        extent=[x_rel[0], x_rel[-1], t_real[-1], t_real[0]],
        cmap="Reds",
        interpolation="bilinear",
    )
    ax.set_xlabel("Position (rel. to anterior)", fontsize=11)
    ax.set_ylabel("Time (min)", fontsize=11)
    ax.set_title("C. Myosin (Full Perimeter)", fontsize=12, fontweight="bold")
    ax.axvline(0, color="white", linestyle="--", alpha=0.5, linewidth=1)
    plt.colorbar(im, ax=ax, label="Myosin")
    ax = axes[1, 1]
    time_indices = [0, len(t) // 4, len(t) // 2, 3 * len(t) // 4, -1]
    colors = plt.cm.Blues(np.linspace(0.3, 1, len(time_indices)))
    for i, ti in enumerate(time_indices):
        ax.plot(x_rel, v_hist[ti], color=colors[i], linewidth=2, label=f"t = {t_real[ti]:.1f} min")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Position (rel. to anterior)", fontsize=11)
    ax.set_ylabel("Velocity", fontsize=11)
    ax.set_title("D. Flow Velocity", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_air1_profile(model: MLGModel, ax=None, style: str = "paper") -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    if style == "paper":
        profiles = model.get_half_perimeter_profiles()
        x = profiles["xi"]
        A = profiles["A"]
        xlabel = "Relative distance from posterior"
        ax.text(0.02, 0.9, "A", fontsize=10, fontweight="bold", transform=ax.transAxes)
        ax.text(0.95, 0.9, "P", fontsize=10, fontweight="bold", transform=ax.transAxes)
    else:
        x = model.cortex.x - 0.5
        A = model.cortex.A
        xlabel = "Position (rel. to anterior)"
        ax.text(0.02, 0.9, "P", fontsize=10, fontweight="bold", transform=ax.transAxes)
        ax.text(0.48, 0.9, "A", fontsize=10, fontweight="bold", transform=ax.transAxes)
        ax.text(0.95, 0.9, "P", fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax.fill_between(x, A, alpha=0.3, color="green")
    ax.plot(x, A, "g-", linewidth=2, label="AIR-1")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("AIR-1 Activity (normalized)")
    ax.set_title("AIR-1 Profile at Cortex")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    return ax


def plot_comparison_with_paper(model: MLGModel, figsize: Tuple[int, int] = (12, 8), save_path: str = None) -> plt.Figure:
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    profiles = model.get_half_perimeter_profiles()
    xi = profiles["xi"]
    ax1 = fig.add_subplot(gs[0, 0])
    plot_air1_profile(model, ax=ax1, style="paper")
    ax1.set_title("AIR-1 Signal", fontsize=11, fontweight="bold")
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(xi, profiles["E"], "b-", linewidth=2)
    ax2.set_xlabel("Rel. dist. from posterior")
    ax2.set_ylabel("ECT-2 Concentration")
    ax2.set_title("ECT-2 Profile", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.set_xlim([-1, 0])
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(xi, profiles["M"], "r-", linewidth=2)
    ax3.set_xlabel("Rel. dist. from posterior")
    ax3.set_ylabel("Myosin Concentration")
    ax3.set_title("Myosin Profile", fontsize=11, fontweight="bold")
    ax3.grid(alpha=0.3)
    ax3.set_xlim([-1, 0])
    ax4 = fig.add_subplot(gs[1, 0])
    flow_metrics = model.compute_flow_metrics()
    ax4.plot(xi, profiles["v"], "k-", linewidth=2)
    ax4.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax4.set_xlabel("Rel. dist. from posterior")
    ax4.set_ylabel("Velocity (dimensionless)")
    ax4.set_title(f"Flow (max: {flow_metrics['v_max_um_per_min']:.1f} μm/min)", fontsize=11, fontweight="bold")
    ax4.grid(alpha=0.3)
    ax4.set_xlim([-1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    metrics = model.compute_asymmetry_metrics()
    categories = ["ECT-2", "Myosin"]
    ant_values = [metrics["E_anterior"], metrics["M_anterior"]]
    post_values = [metrics["E_posterior"], metrics["M_posterior"]]
    x_pos = np.arange(len(categories))
    width = 0.35
    ax5.bar(x_pos - width / 2, ant_values, width, label="Anterior", color="steelblue")
    ax5.bar(x_pos + width / 2, post_values, width, label="Posterior", color="coral")
    ax5.set_ylabel("Concentration")
    ax5.set_title("A/P Distribution", fontsize=11, fontweight="bold")
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(categories)
    ax5.legend(frameon=False)
    ax5.grid(alpha=0.3, axis="y")
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    tau_M = model.params.timescales.tau_M
    T_dimless = model.history["t"][-1]
    T_real = T_dimless * tau_M / 60
    summary_text = f"""
    SIMULATION SUMMARY
    ==================

    Simulation time: {T_dimless:.1f} (τ_M) = {T_real:.1f} min

    A/P Asymmetry Ratios:
      ECT-2:  {metrics['E_AP_ratio']:.3f}
      Myosin: {metrics['M_AP_ratio']:.3f}

    Flow Metrics:
      Max velocity: {flow_metrics['v_max_um_per_min']:.2f} μm/min
      (Paper target: ≤10 μm/min)

    Centrosome distance: {model.params.geometry.a_major - model.params.centrosomes.positions[0,0]:.1f} μm

    K_on^E = {model.params.cortex.K_on_E:.4f}
    """
    ax6.text(
        0.1,
        0.95,
        summary_text,
        transform=ax6.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    plt.suptitle("MLG Model v4.0 - Validation Summary", fontsize=14, fontweight="bold")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def validate_parameters(params: MLGParameters, verbose: bool = True) -> Dict:
    results = {}
    D_hat_expected = 4.6e-5
    D_hat_actual = params.D_hat
    results["D_hat"] = {
        "expected": D_hat_expected,
        "actual": D_hat_actual,
        "match": abs(D_hat_actual - D_hat_expected) / D_hat_expected < 0.1,
    }
    ell_hat_expected = 0.1
    ell_hat_actual = params.ell_hat
    results["ell_hat"] = {
        "expected": ell_hat_expected,
        "actual": ell_hat_actual,
        "match": abs(ell_hat_actual - ell_hat_expected) / ell_hat_expected < 0.05,
    }
    K_off_E_expected = 6.0
    K_off_E_actual = params.timescales.K_off_E
    results["K_off_E"] = {
        "expected": K_off_E_expected,
        "actual": K_off_E_actual,
        "match": abs(K_off_E_actual - K_off_E_expected) / K_off_E_expected < 0.05,
    }
    validation = params.cortex.validate_steady_state(params.timescales.K_off_E)
    results["steady_state"] = {
        "ECT2_balance": validation["ECT2_balance"],
        "Myosin_balance": validation["Myosin_balance"],
        "match": abs(validation["ECT2_balance"]) < 0.01 and abs(validation["Myosin_balance"]) < 0.01,
    }
    if verbose:
        print("\n" + "=" * 50)
        print("PARAMETER VALIDATION")
        print("=" * 50)
        for key, val in results.items():
            status = "✓" if val.get("match", False) else "✗"
            if "expected" in val:
                print(f"{status} {key}: expected={val['expected']:.4e}, actual={val['actual']:.4e}")
            else:
                print(f"{status} {key}: ECT2_balance={val['ECT2_balance']:.2e}, Myosin_balance={val['Myosin_balance']:.2e}")
        print("=" * 50)
    return results


def replicate_figure_3(distances: List[float] = [1.9, 5.0, 10.0], T: float = 40, dt: float = 0.005, save_figures: bool = True, output_dir: str = ".") -> Dict:
    results = {}
    print("\n" + "=" * 70)
    print("REPLICATING FIGURE 3 - Centrosome Distance Effect on Polarization")
    print("=" * 70)
    for dist in distances:
        print(f"\n{'='*60}")
        print(f"Simulating: centrosome distance = {dist} μm")
        print('='*60)
        params = MLGParameters.from_figure_3(centrosome_dist_um=dist)
        validate_parameters(params, verbose=False)
        model = MLGModel(params)
        model.initialize(mode="air1_driven", perturbation=0.02, seed=42)
        print(f"\nRunning simulation (T={T}, ~{T*15/60:.1f} min)...")
        history = model.simulate(T=T, dt=dt, save_interval=20, verbose=True)
        asymmetry = model.compute_asymmetry_metrics()
        flow = model.compute_flow_metrics()
        print(f"\nResults for d = {dist} μm:")
        print(f"  ECT-2 A/P ratio: {asymmetry['E_AP_ratio']:.3f}")
        print(f"  Myosin A/P ratio: {asymmetry['M_AP_ratio']:.3f}")
        print(f"  Max flow: {flow['v_max_um_per_min']:.2f} μm/min")
        results[dist] = {"model": model, "params": params, "history": history, "asymmetry": asymmetry, "flow": flow}
        if save_figures:
            fig = plot_results_paper_style(model)
            path = f"{output_dir}/mlg_v4_dist_{dist}um_paper.png"
            plt.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            fig = plot_comparison_with_paper(model)
            path = f"{output_dir}/mlg_v4_dist_{dist}um_validation.png"
            plt.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
    return results


if __name__ == "__main__":
    print("=" * 70)
    print("MLG MODEL v4.0 - C. elegans Cortical Polarity Dynamics")
    print("Implementation following Maxian, Longhini, Glotzer (2025)")
    print("Journal of Cell Science 138, jcs264093")
    print("")
    print("Architecture: Juan Pablo Prieto (University of Chicago)")
    print("Implementation: Claude Opus 4.5 (Anthropic) - December 11, 2025")
    print("=" * 70)
    params = MLGParameters.from_figure_3(centrosome_dist_um=1.9)
    print(params.summary())
    validate_parameters(params)
    model = MLGModel(params)
    print("\nAIR-1 profile computed (FEM method):")
    A = model.cortex.A
    print(f"  Range: [{A.min():.4f}, {A.max():.4f}]")
    N = len(A)
    A_post = A[0]
    A_ant = A[N // 2]
    if A_ant > 1e-10:
        print(f"  Posterior/Anterior AIR-1 ratio: {A_post/A_ant:.2f}")
    else:
        print(f"  Strong asymmetry: Posterior AIR-1 >> Anterior")
    print("\nInitializing cortex state (AIR-1 driven)...")
    model.initialize(mode="air1_driven", perturbation=0.02, seed=42)
    print("\nRunning simulation (T = 40 dimensionless ≈ 10 min)...")
    history = model.simulate(T=40, dt=0.005, save_interval=20, verbose=True)
    print(f"  Saved {len(history['t'])} timepoints")
    asymmetry = model.compute_asymmetry_metrics()
    flow = model.compute_flow_metrics()
    print("\n" + "=" * 50)
    print("FINAL METRICS")
    print("=" * 50)
    print(f"\nECT-2:")
    print(f"  Anterior: {asymmetry['E_anterior']:.4f}")
    print(f"  Posterior: {asymmetry['E_posterior']:.4f}")
    print(f"  A/P Ratio: {asymmetry['E_AP_ratio']:.3f}")
    print(f"\nMyosin:")
    print(f"  Anterior: {asymmetry['M_anterior']:.4f}")
    print(f"  Posterior: {asymmetry['M_posterior']:.4f}")
    print(f"  A/P Ratio: {asymmetry['M_AP_ratio']:.3f}")
    print(f"\nFlow:")
    print(f"  Max velocity: {flow['v_max_um_per_min']:.2f} μm/min")
    print(f"  (Paper target: ≤10 μm/min)")
    print("=" * 50)
    if asymmetry["E_AP_ratio"] > 1.1:
        print("\n✓ Model shows polarization (ECT-2 A/P > 1.1)")
    else:
        print("\n⚠ Weak polarization. This may indicate parameter issues.")
    if flow["v_max_um_per_min"] <= 12:
        print("✓ Flow velocity in physiological range (≤12 μm/min)")
    else:
        print("⚠ Flow velocity exceeds physiological range")
    print("\nGenerating figures...")
    fig1 = plot_results_paper_style(model, save_path="mlg_v4_results_paper.png")
    fig2 = plot_results_full_perimeter(model, save_path="mlg_v4_results_full.png")
    fig3, ax = plt.subplots(figsize=(8, 4))
    plot_air1_profile(model, ax=ax, style="paper")
    plt.savefig("mlg_v4_air1_profile.png", dpi=300, bbox_inches="tight")
    fig4 = plot_comparison_with_paper(model, save_path="mlg_v4_validation.png")
    plt.show()
    print("\n" + "=" * 70)
    print("Simulation complete!")
    print("=" * 70)
