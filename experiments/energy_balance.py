"""Compare steady soliton phases with the sech prediction and track damped oscillations."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microcomb.lle import LLE


def main():
    model = LLE(f2=8.0)
    print("zeta   loss       drive      rel. error   peak phase   sech phase   difference")
    for zeta in (6.0, 8.0, 9.5, 5.0):
        psi, _, _ = model.evolve(model.soliton_ansatz(zeta), lambda t: zeta, 40.0)
        loss = np.mean(np.abs(psi) ** 2)
        drive = model.f * psi.real.mean()
        error = abs(loss - drive) / loss
        row = f"{zeta:4.1f}   {loss:.6f}   {drive:.6f}   {error:.3e}"
        if zeta == 5.0:
            print(row)
            plot_transient(model, psi, zeta)
            continue
        peak = np.angle(psi[np.argmax(np.abs(psi))], deg=True)
        # The sech pulse loses 4 sqrt(d2*zeta) and gains pi*f*sqrt(2*d2)*cos(phi).
        phase = np.degrees(np.arccos(2 * np.sqrt(2 * zeta) / (np.pi * model.f)))
        print(f"{row}    {peak:7.3f}°     {phase:7.3f}°    {peak-phase:+7.3f}°")


def plot_transient(model, psi, zeta):
    times, peaks = [], []

    def record(t, field):
        times.append(40 + t)
        peaks.append(np.max(np.abs(field) ** 2))

    model.evolve(psi, lambda t: zeta, 160.0, record_every=5, callback=record)
    # Uniform sampling gives eight consecutive 20-unit windows starting at t=40.
    span = np.ptp(np.reshape(peaks, (8, -1)), axis=1)
    ends = np.arange(60, 201, 20)
    print("Window end:", ends)
    print("Peak-to-peak power:", span)
    print("Successive ratios:", span[1:] / span[:-1])

    fig, (ax, decay) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    fig.suptitle(r"Damped oscillations at fixed detuning  ($\zeta=5$, $f^2=8$)")
    ax.plot(times, peaks, color="#126885", lw=1.6)
    ax.set(xlim=(40, 60), xlabel="Normalized time $t$", ylabel=r"Peak power $\max_\theta |\psi|^2$")
    decay.semilogy(ends, span, "o-", color="#af5124")
    decay.set(xticks=ends, xlabel="End of 20-unit window", ylabel="Peak-to-peak power (log scale)")
    for panel in (ax, decay):
        panel.grid(alpha=0.2)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures" / "transient.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
