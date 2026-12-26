"""Practical Drift-Diffusion Solver

Layer 3: Production-useful semiconductor device analysis

This module provides 1D drift-diffusion simulation for semiconductor devices.
It's designed for EARLY-STAGE production design exploration, not final verification.

**Use Cases (Production-Relevant):**
✓ Initial PN junction design and doping optimization
✓ Diode I-V characteristic estimation
✓ Built-in potential and depletion width calculations
✓ Doping profile exploration before detailed TCAD
✓ Quick design iterations and trade-off analysis
✓ Sanity checking before expensive simulation

**When to Use Triality Layer 3:**
- Early design phase: exploring concepts
- Quick iterations: testing doping profiles
- Learning: understanding device physics
- Sanity checks: "does this make physical sense?"

**When to Upgrade to Full TCAD:**
- Final verification before tapeout
- Nanoscale devices (<100nm)
- Advanced mobility models needed
- High-frequency / transient analysis
- Process variation analysis
- 2D/3D effects are significant

**Accuracy Expectations:**
- PN junction: ±20% for depletion width, built-in potential
- Diode I-V: Qualitatively correct, ~30-50% quantitative error
- Good for relative comparisons (doping A vs. doping B)
- NOT accurate enough for final specifications

**Physics Model (1D):**
Solves coupled Poisson + continuity equations:

Poisson: d²V/dx² = -q(p - n + Nd - Na)/ε
Electron: dJn/dx = 0  (steady state)
Hole: dJp/dx = 0
Current: Jn = -qμn·n·dV/dx + qDn·dn/dx
         Jp = -qμp·p·dV/dx - qDp·dp/dx

Solved by Newton iteration on the potential, with both continuity equations
(Scharfetter-Gummel fluxes) solved exactly at every step.

With simplifications:
- Boltzmann statistics (not Fermi-Dirac)
- Constant mobility (not field-dependent)
- No generation-recombination unless an SRH model is passed to solve()
- Temperature enters through n_i and kT/q; mobility is not scaled
- Classical transport only

**Workflow Integration:**
```
Concept → Triality Layer 3 → Validate trends → Full TCAD → Tapeout
         (minutes, explore)   (hours, verify)
```

Layer 3 gets you 80% of the way for 5% of the effort.
Then use full TCAD for the final 20%.
"""

import numpy as np
from scipy.linalg import solve_banded
from typing import Tuple, Optional, Callable
from dataclasses import dataclass

# Physical constants
q = 1.602e-19      # Elementary charge [C]
k_B = 1.381e-23    # Boltzmann constant [J/K]
eps_0 = 8.854e-12  # Permittivity of free space [F/m]
T = 300            # Temperature [K]
V_T = k_B * T / q  # Thermal voltage ~26 mV


def _intrinsic_concentration(n_i_300: float, E_g: float, temperature: float) -> float:
    """n_i(T) = n_i(300K) * (T/300)^(3/2) * exp(-Eg/2k * (1/T - 1/300)), Eg in eV."""
    exponent = -E_g * q / (2 * k_B) * (1.0 / temperature - 1.0 / 300.0)
    return n_i_300 * (temperature / 300.0) ** 1.5 * np.exp(exponent)


def _bernoulli(u: np.ndarray) -> np.ndarray:
    """Bernoulli function B(u) = u / (exp(u) - 1), stable for all u."""
    u = np.clip(np.asarray(u, dtype=float), -500.0, 500.0)
    small = np.abs(u) < 1e-5
    safe = np.where(small, 1.0, u)
    return np.where(small, 1.0 - u / 2 + u * u / 12, safe / np.expm1(safe))


def _bernoulli_slope(u: np.ndarray) -> np.ndarray:
    """dB/du of the Bernoulli function."""
    u = np.clip(np.asarray(u, dtype=float), -500.0, 500.0)
    small = np.abs(u) < 1e-3
    B = _bernoulli(u)
    safe = np.where(small, 1.0, u)
    return np.where(small, -0.5 + u / 6, B * (1 - B - safe) / safe)


def _solve_carrier(from_right, from_left, loss, gain, contact) -> np.ndarray:
    """
    Solve f[i] - f[i-1] - loss[i]*c[i] + gain[i] = 0 with fixed end values,
    where f[i] = from_right[i]*c[i+1] - from_left[i]*c[i].

    Carrier densities span more than ten decades, and ordinary elimination loses
    the small ones to rounding. This elimination only adds, multiplies and
    divides positive numbers, so every density stays positive and accurate.
    """
    n = len(loss)
    right, left = from_right.tolist(), from_left.tolist()
    loss, gain = loss.tolist(), gain.tolist()
    c = [0.0] * n
    c[0], c[-1] = float(contact[0]), float(contact[1])
    diag, source = [0.0] * n, [0.0] * n
    excess, carried = right[0], left[0] * c[0]
    for i in range(1, n - 1):
        excess += loss[i]
        diag[i] = left[i] + excess
        source[i] = gain[i] + carried
        excess = right[i] * (excess / diag[i])
        carried = left[i] * (source[i] / diag[i])
    for i in range(n - 2, 0, -1):
        c[i] = (right[i] * c[i + 1] + source[i]) / diag[i]
    return np.array(c)


@dataclass
class SemiconductorMaterial:
    """Material properties for semiconductor"""
    name: str
    eps_r: float           # Relative permittivity
    n_i: float             # Intrinsic carrier concentration [cm^-3]
    mu_n: float            # Electron mobility [cm^2/(V·s)]
    mu_p: float            # Hole mobility [cm^2/(V·s)]
    temperature: float = 300.0  # Lattice temperature [K]

    @staticmethod
    def Silicon(temperature: float = 300):
        """Silicon material properties

        Args:
            temperature: Temperature in Kelvin (default 300K)

        Returns:
            SemiconductorMaterial for Silicon
        """
        # Temperature-dependent intrinsic carrier concentration
        n_i = _intrinsic_concentration(1.5e10, 1.12, temperature)

        return SemiconductorMaterial(
            name='Silicon',
            eps_r=11.7,
            n_i=n_i,         # cm^-3, temperature-dependent
            mu_n=1400,       # cm^2/(V·s)
            mu_p=450,
            temperature=temperature,
        )

    @staticmethod
    def GaAs(temperature: float = 300):
        """GaAs (Gallium Arsenide) material properties

        Args:
            temperature: Temperature in Kelvin (default 300K)

        Returns:
            SemiconductorMaterial for GaAs
        """
        # Temperature-dependent intrinsic carrier concentration
        n_i = _intrinsic_concentration(2.1e6, 1.42, temperature)  # much lower than Si

        return SemiconductorMaterial(
            name='GaAs',
            eps_r=12.9,
            n_i=n_i,         # cm^-3
            mu_n=8500,       # cm^2/(V·s) - much higher than Si
            mu_p=400,
            temperature=temperature,
        )

    @property
    def V_T(self):
        """Thermal voltage kT/q at the material temperature [V]"""
        return k_B * self.temperature / q

    @property
    def D_n(self):
        """Electron diffusion coefficient [cm^2/s]"""
        return self.mu_n * self.V_T

    @property
    def D_p(self):
        """Hole diffusion coefficient [cm^2/s]"""
        return self.mu_p * self.V_T


class DriftDiffusion1D:
    """
    1D Drift-Diffusion Solver for semiconductor devices.

    Solves Poisson + continuity equations in 1D using finite differences.
    Good for PN junctions, diodes, and initial design exploration.

    Example:
        >>> # Create PN junction
        >>> solver = DriftDiffusion1D(length=2e-4, n_points=200)  # 2 microns
        >>> solver.set_material(SemiconductorMaterial.Silicon())
        >>>
        >>> # Define doping: N-type left, P-type right
        >>> solver.set_doping(
        ...     N_d=lambda x: 1e17 if x < 1e-4 else 0,  # N: 10^17 cm^-3
        ...     N_a=lambda x: 0 if x < 1e-4 else 1e16,  # P: 10^16 cm^-3
        ... )
        >>>
        >>> # Solve at equilibrium (0V bias)
        >>> result = solver.solve(applied_voltage=0.0)
        >>>
        >>> # Get built-in potential
        >>> V_bi = result.built_in_potential()
        >>> print(f"Built-in potential: {V_bi:.3f} V")
    """

    def __init__(self, length: float, n_points: int = 200):
        """
        Initialize 1D drift-diffusion solver.

        Args:
            length: Device length [cm]
            n_points: Number of grid points
        """
        self.length = length
        self.n_points = n_points

        # Grid
        self.x = np.linspace(0, length, n_points)
        self.dx = self.x[1] - self.x[0]

        # Material (default Silicon)
        self.material = SemiconductorMaterial.Silicon()

        # Doping profiles (default undoped)
        self.N_d = np.zeros(n_points)  # Donor concentration
        self.N_a = np.zeros(n_points)  # Acceptor concentration

        # Solution arrays
        self.V = None      # Electrostatic potential
        self.n = None      # Electron concentration
        self.p = None      # Hole concentration

    def set_material(self, material: SemiconductorMaterial):
        """Set semiconductor material"""
        self.material = material

    def set_doping(self, N_d: Callable[[float], float], N_a: Callable[[float], float]):
        """
        Set doping profiles.

        Args:
            N_d: Donor doping function(x) -> concentration [cm^-3]
            N_a: Acceptor doping function(x) -> concentration [cm^-3]
        """
        for i, x in enumerate(self.x):
            self.N_d[i] = N_d(x)
            self.N_a[i] = N_a(x)

    #: Largest bias step taken when ramping to the requested voltage [V]
    BIAS_STEP = 0.1

    def solve(self, applied_voltage: float = 0.0, max_iterations: int = 100,
              tolerance: float = 1e-6, under_relaxation: float = 0.3,
              verbose: bool = False, srh=None, field_mobility=None) -> 'DD1DResult':
        """
        Solve the coupled Poisson and carrier continuity equations.

        The bias is ramped from equilibrium. At each step a Newton iteration
        updates the potential, with the carriers that satisfy the continuity
        equations recomputed for every trial potential.

        Args:
            applied_voltage: Applied voltage [V] (positive = forward bias)
            max_iterations: Maximum Newton iterations per bias step
            tolerance: Convergence tolerance [V]
            under_relaxation: Accepted for backwards compatibility. The
                Newton iteration does not need it.
            verbose: Print iteration info
            srh: Optional ShockleyReadHall recombination model
            field_mobility: Optional FieldDependentMobility model

        Returns:
            DD1DResult with solution
        """
        n_i = self.material.n_i
        V_t = self.material.V_T
        N_net = self.N_d - self.N_a

        # Equilibrium: charge neutrality at every point is the starting guess
        psi = V_t * np.arcsinh(N_net / (2 * n_i))
        V = psi - psi[0]                       # left contact is the reference
        n = n_i * np.exp(psi / V_t)
        p = n_i * np.exp(-psi / V_t)
        V_right_eq = V[-1]

        # The driven contact is the right one, except for a P-left / N-right
        # diode, where forward bias means lowering the right contact.
        drive = -1.0 if N_net[0] < 0 < N_net[-1] else 1.0

        n_steps = max(1, int(np.ceil(abs(applied_voltage) / self.BIAS_STEP - 1e-9)))
        biases = [0.0]
        if applied_voltage != 0.0:
            biases += list(applied_voltage * np.arange(1, n_steps + 1) / n_steps)

        converged, iterations, residual = True, 0, 0.0
        n, p, J_n, J_p, _, _ = self._solve_continuity(V, n, p, srh, field_mobility)
        for bias in biases:
            target = tolerance if bias == biases[-1] else max(tolerance, 1e-2)
            # Start from the last solution, with the change spread along its barrier
            change = V_right_eq + drive * bias - V[-1]
            if abs(V[-1]) > 5 * V_t:
                V = V * (1 + change / V[-1])
            else:
                V = V + change * self.x / self.length
            step_converged = False
            for _ in range(max_iterations):
                n, p, J_n, J_p, dn_dV, dp_dV = self._solve_continuity(V, n, p, srh, field_mobility)
                step = self._poisson_step(V, n, p, dn_dV, dp_dV)
                residual = float(np.max(np.abs(step)))
                V = V + step * min(1.0, 4 * V_t / max(residual, 1e-30))
                iterations += 1
                if residual < target:
                    step_converged = True
                    break
            n, p, J_n, J_p, _, _ = self._solve_continuity(V, n, p, srh, field_mobility)
            converged = converged and step_converged
            if verbose:
                print(f"  V = {bias:+.3f} V: residual {residual:.2e} V, "
                      f"J = {-drive * np.mean(J_n + J_p):.3e} A/cm^2")

        self.V, self.n, self.p = V, n, p

        # Report current as positive when it leaves the driven contact, so that
        # a forward-biased diode has positive current whichever way it faces.
        def at_nodes(J):
            return -drive * np.concatenate(([J[0]], 0.5 * (J[1:] + J[:-1]), [J[-1]]))

        return DD1DResult(
            x=self.x,
            V=V,
            n=n,
            p=p,
            N_d=self.N_d,
            N_a=self.N_a,
            material=self.material,
            applied_voltage=applied_voltage,
            converged=converged,
            iterations=iterations,
            residual=residual,
            J_n=at_nodes(J_n),
            J_p=at_nodes(J_p),
        )

    def _poisson_step(self, V: np.ndarray, n: np.ndarray, p: np.ndarray,
                      dn_dV: np.ndarray, dp_dV: np.ndarray) -> np.ndarray:
        """
        One Newton step for eps * d2V/dx2 = -q (p - n + N_d - N_a).

        dn_dV and dp_dV hold the response of the carriers to the potential.
        Lengths are in cm, so eps_0 [F/m] is converted to F/cm.
        """
        N = self.n_points
        a = self.material.eps_r * eps_0 * 1e-2 / (q * self.dx ** 2)
        F = np.zeros(N)
        F[1:-1] = a * (V[2:] - 2 * V[1:-1] + V[:-2]) + (p - n + self.N_d - self.N_a)[1:-1]

        jac = dp_dV - dn_dV
        k = np.arange(1, N - 1)
        jac[k, k] -= 2 * a
        jac[k, k - 1] += a
        jac[k, k + 1] += a
        jac[[0, -1]] = 0.0                     # contact potentials are fixed
        jac[0, 0] = jac[-1, -1] = 1.0
        scale = np.max(np.abs(jac), axis=1)
        return np.linalg.solve(jac / scale[:, None], -F / scale)

    def _solve_continuity(self, V: np.ndarray, n_old: np.ndarray, p_old: np.ndarray,
                          srh=None, field_mobility=None):
        """
        Solve dJ_n/dx = qR and dJ_p/dx = -qR with Scharfetter-Gummel fluxes.

        Ohmic contacts hold both carriers at their equilibrium values.

        Returns:
            (n, p, J_n, J_p, dn_dV, dp_dV): carriers at the nodes [cm^-3],
            current densities between the nodes along +x [A/cm^2], and the
            carrier response to the potential at every node [cm^-3/V]
        """
        m, dx, n_i, V_t = self.material, self.dx, self.material.n_i, self.material.V_T
        N_net = self.N_d - self.N_a
        u = np.diff(V) / V_t
        B_plus, B_minus = _bernoulli(u), _bernoulli(-u)

        mu_n = np.full(self.n_points - 1, float(m.mu_n))
        mu_p = np.full(self.n_points - 1, float(m.mu_p))
        if field_mobility is not None:
            E = np.abs(np.diff(V)) / dx
            mu_n = field_mobility.mobility_n(E, m.mu_n)
            mu_p = field_mobility.mobility_p(E, m.mu_p)
        g_n, g_p = mu_n * V_t / dx, mu_p * V_t / dx      # D/dx [cm/s]

        # SRH: R = (n p - n_i^2) / tau, linear in the carrier being solved for
        rate = np.zeros(self.n_points)
        if srh is not None:
            n_1 = n_i * np.exp(srh.E_trap / V_t)
            p_1 = n_i * np.exp(-srh.E_trap / V_t)
            rate = dx / (srh.tau_p * (n_old + n_1) + srh.tau_n * (p_old + p_1))

        n_contact = n_i * np.exp(np.arcsinh(N_net[[0, -1]] / (2 * n_i)))
        p_contact = n_i * np.exp(-np.arcsinh(N_net[[0, -1]] / (2 * n_i)))

        dB_plus, dB_minus = _bernoulli_slope(u), _bernoulli_slope(-u)
        nodes = np.arange(1, self.n_points - 1)

        def solve(from_right, from_left, d_right, d_left, other, contact):
            """
            Net flux into node i is f[i] - f[i-1] with
            f[i] = from_right[i]*c[i+1] - from_left[i]*c[i]; d_right and d_left
            are the slopes of those coefficients in u.
            """
            loss = rate * other
            c = _solve_carrier(from_right, from_left, loss, rate * n_i ** 2, contact)

            bands = np.zeros((3, self.n_points))
            bands[1] = 1.0
            bands[0, 2:] = from_right[1:]
            bands[2, :-2] = from_left[:-1]
            bands[1, 1:-1] = -(from_left[1:] + from_right[:-1]) - loss[1:-1]

            slope = (d_right * c[1:] - d_left * c[:-1]) / V_t      # df/d(V[i+1]-V[i])
            d_rhs = np.zeros((self.n_points, self.n_points))
            d_rhs[nodes, nodes + 1] = -slope[1:]
            d_rhs[nodes, nodes] = slope[1:] + slope[:-1]
            d_rhs[nodes, nodes - 1] = -slope[:-1]
            return c, solve_banded((1, 1), bands, d_rhs)

        n, dn_dV = solve(g_n * B_plus, g_n * B_minus, g_n * dB_plus, -g_n * dB_minus, p_old, n_contact)
        p, dp_dV = solve(g_p * B_minus, g_p * B_plus, -g_p * dB_minus, g_p * dB_plus, n, p_contact)

        # Differencing drift against diffusion loses the tiny reverse currents to
        # rounding. With w = n*exp(-V/V_T) each electron flux is (w[i+1] - w[i])/r[i],
        # so summing r*f over the device gives the current from the contacts alone.
        # Holes are the same with w = p*exp(V/V_T).
        v = V / V_t
        ends = np.arcsinh(N_net[[0, -1]] / (2 * n_i))
        R = rate * (n * p - n_i ** 2)

        def current(log_r, log_w0, log_w1, source):
            top = np.max(log_r)
            r = np.exp(log_r - top)
            if log_w1 >= log_w0:
                rise = -np.exp(log_w1 - top) * np.expm1(log_w0 - log_w1)
            else:
                rise = np.exp(log_w0 - top) * np.expm1(log_w1 - log_w0)
            gained = np.concatenate(([0.0], np.cumsum(source[1:-1])))
            return q * ((rise - np.sum(r * gained)) / np.sum(r) + gained)

        log_ni = np.log(n_i)
        J_n = current(-np.log(g_n * B_plus) - v[1:],
                      log_ni + ends[0] - v[0], log_ni + ends[1] - v[-1], R)
        J_p = -current(-np.log(g_p * B_plus) + v[:-1],
                       log_ni - ends[0] + v[0], log_ni - ends[1] + v[-1], R)
        return n, p, J_n, J_p, dn_dV, dp_dV


@dataclass
class DD1DResult:
    """Results from 1D drift-diffusion simulation"""
    x: np.ndarray              # Position [cm]
    V: np.ndarray              # Potential [V]
    n: np.ndarray              # Electron concentration [cm^-3]
    p: np.ndarray              # Hole concentration [cm^-3]
    N_d: np.ndarray            # Donor doping [cm^-3]
    N_a: np.ndarray            # Acceptor doping [cm^-3]
    material: SemiconductorMaterial
    applied_voltage: float      # Applied voltage [V]
    converged: bool = True     # Whether solver converged
    iterations: int = 0        # Number of iterations taken
    residual: float = 0.0      # Final residual
    J_n: Optional[np.ndarray] = None  # Electron current density [A/cm^2], positive in forward bias
    J_p: Optional[np.ndarray] = None  # Hole current density [A/cm^2], positive in forward bias

    def built_in_potential(self) -> float:
        """Calculate built-in potential from doping levels [V].

        Uses Vbi = V_T * ln(N_d * N_a / n_i^2), which is a material/doping
        property independent of applied bias.
        """
        # Use peak donor and acceptor concentrations
        N_d_max = np.max(self.N_d)
        N_a_max = np.max(self.N_a)
        n_i = self.material.n_i
        if N_d_max > 0 and N_a_max > 0 and n_i > 0:
            return self.material.V_T * np.log(N_d_max * N_a_max / n_i ** 2)
        return np.max(self.V) - np.min(self.V)  # fallback

    def depletion_width(self, threshold: Optional[float] = None) -> float:
        """
        Estimate depletion region width [cm].

        Args:
            threshold: If given, measure the span where both carriers are
                below this concentration [cm^-3]. By default the uncovered
                doping charge is integrated, which matches the width used in
                the depletion approximation.

        Returns:
            Depletion width [cm]
        """
        dx = self.x[1] - self.x[0]
        if threshold is None:
            doping = np.maximum(np.abs(self.N_d - self.N_a), self.material.n_i)
            uncovered = np.clip(1.0 - (self.n + self.p) / doping, 0.0, 1.0)
            return float(np.sum(uncovered) * dx)

        depleted = (self.n < threshold) & (self.p < threshold)
        if not np.any(depleted):
            return 0.0
        indices = np.where(depleted)[0]
        return (indices[-1] - indices[0]) * dx

    def electric_field(self) -> np.ndarray:
        """Calculate electric field E = -dV/dx [V/cm]"""
        dx = self.x[1] - self.x[0]
        E = -np.gradient(self.V, dx)
        return E

    def max_field(self) -> float:
        """Maximum electric field magnitude [V/cm]"""
        E = self.electric_field()
        return np.max(np.abs(E))

    def junction_position(self) -> Optional[float]:
        """Find metallurgical junction position [cm]"""
        N_net = self.N_d - self.N_a

        # Find where doping type changes
        sign_changes = np.where(np.diff(np.sign(N_net)))[0]

        if len(sign_changes) > 0:
            # Return position of first sign change
            idx = sign_changes[0]
            return self.x[idx]
        else:
            return None

    def current_density(self) -> float:
        """
        Calculate total current density [A/cm²]

        Positive for a forward-biased diode. In steady state the total current
        is the same everywhere, so the mean only removes rounding noise.
        """
        if self.J_n is not None and self.J_p is not None:
            return float(np.mean(self.J_n + self.J_p))

        # Results built by other solvers may not carry currents
        dx = self.x[1] - self.x[0]
        E = self.electric_field()
        J_n = q * self.material.mu_n * self.n * E + q * self.material.D_n * np.gradient(self.n, dx)
        J_p = q * self.material.mu_p * self.p * E - q * self.material.D_p * np.gradient(self.p, dx)
        return float(np.mean(J_n + J_p))


class PNJunctionAnalyzer:
    """Analyze PN junction characteristics"""

    @staticmethod
    def compute_iv(solver: DriftDiffusion1D,
                   voltage_range: Tuple[float, float] = (-0.5, 0.8),
                   n_points: int = 20,
                   verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute I-V characteristic.

        Args:
            solver: Configured DriftDiffusion1D solver
            voltage_range: (V_min, V_max) [V]
            n_points: Number of voltage points
            verbose: Print progress

        Returns:
            (voltages, currents) arrays
        """
        voltages = np.linspace(voltage_range[0], voltage_range[1], n_points)
        currents = np.zeros(n_points)

        for i, V_app in enumerate(voltages):
            if verbose and i % 5 == 0:
                print(f"Computing I-V: V = {V_app:.3f} V ({i+1}/{n_points})")

            result = solver.solve(applied_voltage=V_app, verbose=False)

            currents[i] = result.current_density()

        return voltages, currents


def create_pn_junction(N_d_level: float = 1e17,
                      N_a_level: float = 1e16,
                      junction_pos: float = 1e-4,
                      total_length: float = 2e-4) -> DriftDiffusion1D:
    """
    Create a PN junction solver with step doping profile.

    Args:
        N_d_level: N-type doping level [cm^-3]
        N_a_level: P-type doping level [cm^-3]
        junction_pos: Junction position [cm]
        total_length: Total device length [cm]

    Returns:
        Configured DriftDiffusion1D solver
    """
    solver = DriftDiffusion1D(length=total_length, n_points=200)
    solver.set_material(SemiconductorMaterial.Silicon())

    # Step junction
    solver.set_doping(
        N_d=lambda x: N_d_level if x < junction_pos else 0,
        N_a=lambda x: 0 if x < junction_pos else N_a_level,
    )

    return solver
