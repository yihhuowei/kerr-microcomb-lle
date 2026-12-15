"""Normalized Lugiato-Lefever equation (LLE) in the mode domain.

    d a_mu / dt = -(1 + i*zeta + i*Dint(mu)) a_mu + i FT[|psi|^2 psi]_mu + f * delta_{mu,0}

with psi(theta) = sum_mu a_mu exp(i mu theta). Time is in units of 2/kappa (twice the photon
lifetime), zeta = 2(omega_0 - omega_pump)/kappa is the normalized detuning, f^2 the
normalized pump power (f^2 = 1 is the parametric threshold), and
Dint(mu) = d2 mu^2 + d3 mu^3 the normalized integrated dispersion (d2 > 0: anomalous).

Integrator: Strang splitting. The linear part including the pump is solved exactly per
mode; the Kerr part is solved exactly in the angle domain (psi -> psi exp(i |psi|^2 h)).
Arrays may carry a leading batch axis so several independent runs advance at once.
"""
import numpy as np


class LLE:
    def __init__(self, n_modes=512, d2=0.04, d3=0.0, f2=8.0):
        self.N = n_modes
        self.mu = np.fft.fftfreq(n_modes, 1.0 / n_modes)  # integer mode numbers, FFT order
        self.d2, self.d3 = d2, d3
        self.f = np.sqrt(np.asarray(f2, dtype=float))  # scalar, or one value per batch row
        self.dint = d2 * self.mu**2 + d3 * self.mu**3
        self.theta = 2 * np.pi * np.arange(n_modes) / n_modes

    # -- conversions -------------------------------------------------------------
    def to_modes(self, psi):
        return np.fft.fft(psi, axis=-1) / self.N

    def to_field(self, a):
        return np.fft.ifft(a, axis=-1) * self.N

    # -- integrator --------------------------------------------------------------
    def _linear(self, a, zeta, h):
        L = -(1.0 + 1j * (np.asarray(zeta)[..., None] + self.dint))
        E = np.exp(L * h)
        out = a * E
        out[..., 0] += self.f * (E[..., 0] - 1.0) / L[..., 0]
        return out

    def step(self, psi, zeta, h):
        a = self._linear(self.to_modes(psi), zeta, h / 2)
        psi = self.to_field(a)
        psi = psi * np.exp(1j * np.abs(psi) ** 2 * h)
        a = self._linear(self.to_modes(psi), zeta, h / 2)
        return self.to_field(a)

    def evolve(self, psi, zeta_of_t, t_end, h=2e-3, record_every=50, callback=None):
        """Integrate from t=0 to t_end with detuning zeta_of_t(t) (scalar or batch array)."""
        n_steps = int(round(t_end / h))
        rec_t, rec_p = [], []
        for k in range(n_steps):
            t = k * h
            psi = self.step(psi, zeta_of_t(t + h / 2), h)
            if k % record_every == 0:
                rec_t.append(t + h)
                rec_p.append(np.mean(np.abs(psi) ** 2, axis=-1))
                if callback is not None:
                    callback(t + h, psi)
        return psi, np.array(rec_t), np.array(rec_p)

    # -- analytic helpers ----------------------------------------------------------
    def homogeneous_states(self, zeta):
        """Intracavity powers Y=|psi|^2 of flat CW solutions: f^2 = Y(1 + (zeta - Y)^2)."""
        roots = np.roots([1.0, -2 * zeta, 1 + zeta**2, -self.f**2])
        return np.sort(roots[np.abs(roots.imag) < 1e-9].real)

    def soliton_ansatz(self, zeta, center=np.pi, n=1):
        """Lower CW branch + n bright sech pulses (Herr et al. 2014 approximation)."""
        y_bg = self.homogeneous_states(zeta)[0]
        bg = self.f / (1 + 1j * (zeta - y_bg))
        width = np.sqrt(self.d2 / zeta)
        psi = np.full(self.N, bg, dtype=complex)
        for c in np.linspace(center, center + 2 * np.pi, n, endpoint=False):
            d = np.angle(np.exp(1j * (self.theta - c)))
            psi = psi + np.sqrt(2 * zeta) / np.cosh(d / width)
        return psi


def soliton_upper_detuning(f2):
    """Approximate maximum detuning of soliton existence, zeta_max = pi^2 f^2 / 8."""
    return np.pi**2 * f2 / 8


def count_pulses(psi, rel=0.5):
    """Number of distinct bright peaks above `rel` of the maximum (periodic in theta)."""
    p = np.abs(psi) ** 2
    if p.max() < 3 * np.median(p):
        return 0
    above = p > rel * p.max()
    return int(np.sum(above & ~np.roll(above, 1)))
