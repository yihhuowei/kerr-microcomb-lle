"""Sweep third-order dispersion at fixed pump and detuning."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run_all import dispersive_wave


def sweep():
    rows = []
    print("     d3   Dint zero   no drift        v   with drift   peak    shift    linear    v/d3")
    for d3 in (-0.0008, -0.0012, -0.0016, -0.0020):
        model, _, result = dispersive_wave(d3=d3, f2=8.0, zeta=6.0)
        zero = result["dint_zero_crossing"]
        mu0 = result["mu_dw_predicted_no_drift"]
        v = result["drift_velocity_rad_per_unit_time"]
        mu = result["mu_dw_predicted_with_drift"]
        peak = result["mu_dw_measured"]
        # First order in v about v=0: drop v * (mu - mu0), which is second order.
        slope = 2 * model.d2 * mu0 + 3 * d3 * mu0**2
        linear = v * mu0 / slope
        print(f"{d3:7.4f}   {zero:9.3f}   {mu0:8.3f}  {v:7.4f}   {mu:10.3f}"
              f"   {peak:4d}   {mu-mu0:6.3f}   {linear:7.3f}   {v/d3:6.2f}", flush=True)
        rows.append((d3, zero, mu0, v, mu, peak))
    return np.array(rows).T


def plot(d3, zero, mu0, v, mu, peak):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    x = 1000 * np.abs(d3)
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.plot(x, zero, "s:", color="#657485", label=r"$D_{int}=0$")
    ax.plot(x, mu0, "^--", color="#b25922", label="No drift")
    ax.plot(x, mu, "-", lw=2, color="#007679", label="Measured drift included")
    ax.scatter(x, peak, s=85, facecolors="none", edgecolors="#16274b",
               linewidths=1.6, zorder=3, label="Simulated peak")
    ax.set(xticks=x, xlabel=r"$|d_3|$ ($10^{-3}$)", ylabel=r"Mode $\mu$",
           title="Dispersive-wave position")
    ax.legend(frameon=False)
    save(fig, ax, out / "dw_position.png")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(-x, v, "o-", color="#007679", lw=2, label="Measured drift")
    ax.plot(-x, d3 * (v[1] / d3[1]), "--", color="#b25922",
            label=r"Constant $v/d_3$ anchored at $d_3=-0.0012$")
    ax.set(xticks=-x, xlabel=r"$d_3$ ($10^{-3}$)", ylabel=r"Drift $v$ (rad per time unit)",
           title="Soliton drift versus third-order dispersion")
    ax.legend(frameon=False)
    save(fig, ax, out / "dw_drift.png")


def save(fig, ax, path):
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*sweep())
