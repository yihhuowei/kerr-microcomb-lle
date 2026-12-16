"""Measure the sweep-rate dependence of the last detected soliton."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_all import existence_boundary
from microcomb.lle import soliton_upper_detuning

RATES = np.array([0.08, 0.04, 0.02, 0.01])


def sweep():
    results = []
    for r in RATES:
        f2, last, _, _ = existence_boundary((3.0, 8.0), rate=r, start_frac=0.9)
        reference = soliton_upper_detuning(f2)
        for power, z, error in zip(f2, last, last / reference - 1):
            print(f"r={r:.2f}  f²={power:g}  last={z:.8f}  relative difference={error:+.3%}",
                  flush=True)
        results.append(last)
    return f2, np.array(results)


def plot(f2, last):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.1), sharey="row", sharex="col",
                             layout="constrained")
    for row, power in enumerate(f2):
        y = last[:, row]
        reference = soliton_upper_detuning(power)
        axes[row, 0].set_ylabel(rf"$f^2={power:g}$" + "\nLoss detuning")
        for col, (x, label) in enumerate([(RATES, "$r$"), (RATES**(2/3), "$r^{2/3}$")]):
            ax = axes[row, col]
            slope, intercept = np.polyfit(x, y, 1)
            rmse = np.sqrt(np.mean((y - slope*x - intercept)**2))
            print(f"f²={power:g}  fit in {label}: intercept={intercept:.6f}  "
                  f"offset={intercept/reference-1:+.3%}  RMSE={rmse:.6f}")
            ax.axhline(reference, color="#65717c", ls=":", label=r"$\pi^2 f^2/8$")
            ax.plot(x, slope*x + intercept, color="#136386", label="Linear fit")
            ax.plot([0, x.min()], [intercept, slope*x.min()+intercept],
                    "--", color="#136386")
            ax.scatter(x, y, s=36, color="#136386", zorder=3, label="Simulation")
            ax.scatter(0, intercept, marker="D", color="#c54b26", zorder=4, label="Zero-rate fit")
            ax.text(.05, .93, f"Intercept {intercept:.4f}\nRMSE {rmse:.4f}",
                    transform=ax.transAxes, va="top", color="#283f4e")
            ax.set_xlim(-.045*x.max(), 1.05*x.max())
            ax.grid(alpha=.16)
            ax.ticklabel_format(useOffset=False)
            if row == 0:
                ax.set_title(f"Fit against {label}")
            else:
                ax.set_xlabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=4, frameon=False)
    fig.savefig(ROOT / "figures" / "sweep_rate.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*sweep())
