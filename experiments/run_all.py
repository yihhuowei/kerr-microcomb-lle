"""Regenerate every figure and number in the README (about 3-5 minutes on a laptop CPU)."""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from microcomb.lle import LLE, count_pulses, soliton_upper_detuning

OUT = {}
N, D2 = 512, 0.04


def sweep_experiment(n_runs=12, f2=8.0, z0=-3.0, z1=11.0, rate=0.05, seed=0):
    """Laser detuning scan from blue to red: chaotic MI comb -> soliton steps."""
    rng = np.random.default_rng(seed)
    m = LLE(N, D2, f2=f2)
    psi = 1e-3 * (rng.standard_normal((n_runs, N)) + 1j * rng.standard_normal((n_runs, N)))
    t_end = (z1 - z0) / rate
    zeta = lambda t: z0 + rate * t
    snap = {}

    def cb(t, field):
        z = zeta(t)
        if 8.0 <= z and "z8" not in snap:
            snap["z8"] = field.copy()

    psi, t, p = m.evolve(psi, zeta, t_end, h=2e-3, record_every=25, callback=cb)
    counts = [count_pulses(x) for x in snap["z8"]]
    return zeta(t), p, counts, snap["z8"], m


def single_soliton(f2=8.0, zeta=6.0):
    m = LLE(N, D2, f2=f2)
    psi, _, _ = m.evolve(m.soliton_ansatz(zeta), lambda t: zeta, 60.0)
    a = m.to_modes(psi)
    # sech fit in the angle domain: |psi - bg| ~ A sech(theta / w)
    bg = m.f / (1 + 1j * (zeta - m.homogeneous_states(zeta)[0]))
    d = np.angle(np.exp(1j * (m.theta - m.theta[np.argmax(np.abs(psi))])))
    A_meas = np.abs(psi - bg).max()
    half = np.abs(psi - bg) > A_meas / np.cosh(1.0)
    w_meas = (d[half].max() - d[half].min()) / 2
    return m, psi, a, dict(zeta=zeta, f2=f2, peak_amp_measured=float(A_meas), peak_amp_ansatz=float(np.sqrt(2 * zeta)),
                           width_measured=float(w_meas), width_ansatz=float(np.sqrt(D2 / zeta)))


def existence_boundary(f2_list=(3.0, 4.0, 6.0, 8.0, 10.0), rate=0.02, start_frac=0.75):
    """Start from one soliton well inside the soliton step and raise the detuning slowly
    until the soliton disappears. Each pump power starts at start_frac * pi^2 f^2 / 8 so it
    begins on a stable single soliton (low detuning at high pump is chaotic/breathing)."""
    f2 = np.array(f2_list)
    z_start = start_frac * soliton_upper_detuning(f2)
    psi = np.stack([LLE(N, D2, f2=f).soliton_ansatz(z) for f, z in zip(f2, z_start)])
    m = LLE(N, D2, f2=f2)
    span = 0.75 * soliton_upper_detuning(f2.max())
    zeta = lambda t: z_start + rate * t
    last = np.full(len(f2), np.nan)
    hist_z, hist_c = [], []

    def cb(t, field):
        c = np.array([count_pulses(x) for x in field])
        alive = c >= 1
        last[alive] = zeta(t)[alive]
        hist_z.append(zeta(t))
        hist_c.append(c)

    m.evolve(psi, zeta, span / rate, h=2e-3, record_every=100, callback=cb)
    hz, hc = np.array(hist_z), np.array(hist_c)
    # largest pulse count seen before the decay itself (the last 0.1 of detuning before loss
    # is excluded: while a soliton dies the field ripples and the counter sees many small peaks)
    max_count = np.array([hc[hz[:, k] < last[k] - 0.1, k].max() for k in range(len(f2))])
    return f2, last, z_start, max_count


def dispersive_wave(d3=-0.0012, f2=8.0, zeta=6.0):
    m = LLE(N, D2, d3=d3, f2=f2)
    psi = m.soliton_ansatz(zeta)
    psi, _, _ = m.evolve(psi, lambda t: zeta, 80.0)
    track = []

    def cb(t, field):
        track.append((t, m.theta[np.argmax(np.abs(field))]))

    psi, _, _ = m.evolve(psi, lambda t: zeta, 40.0, record_every=250, callback=cb)
    tt, th = np.array(track).T
    v = np.polyfit(tt, np.unwrap(th), 1)[0]
    a = m.to_modes(psi)
    mu = m.mu
    P = 10 * np.log10(np.abs(a) ** 2 + 1e-30)
    region = (mu > 15) & (mu < 120)
    idx = np.where(region)[0]
    # dispersive wave = strongest local maximum of the spectrum in the tail region
    loc = [i for i in idx if P[i] > P[(i - 1) % N] and P[i] > P[(i + 1) % N]]
    mu_dw = int(mu[max(loc, key=lambda i: P[i])])
    g = lambda x, vv: zeta + D2 * x**2 + d3 * x**3 - vv * x
    pred_v = brentq(lambda x: g(x, v), 20, 200)
    pred_0 = brentq(lambda x: g(x, 0.0), 20, 200)
    zero_cross = -D2 / d3
    return m, a, dict(d3=d3, zeta=zeta, f2=f2, drift_velocity_rad_per_unit_time=float(v), mu_dw_measured=mu_dw,
                      mu_dw_predicted_with_drift=float(pred_v), mu_dw_predicted_no_drift=float(pred_0),
                      dint_zero_crossing=float(zero_cross))


def main():
    t0 = time.time()
    z, p, counts, fields8, m = sweep_experiment()
    OUT["sweep"] = {"f2": 8.0, "d2": D2, "n_modes": N, "n_runs": len(counts), "soliton_counts_at_zeta_8": counts,
                    "zeta_max_theory": soliton_upper_detuning(8.0)}
    print("sweep", counts, f"{time.time()-t0:.0f}s")
    ms, psi1, a1, info1 = single_soliton()
    OUT["single_soliton"] = info1
    print("single", info1, f"{time.time()-t0:.0f}s")
    f2s, last, zst, maxc = existence_boundary()
    OUT["existence"] = {"f2": f2s.tolist(), "zeta_start": zst.tolist(), "max_soliton_count_seen": maxc.tolist(),
                        "zeta_lost_simulated": last.tolist(),
                        "zeta_max_pi2f2_over_8": [soliton_upper_detuning(f) for f in f2s]}
    print("existence", OUT["existence"], f"{time.time()-t0:.0f}s")
    md, ad, infod = dispersive_wave()
    OUT["dispersive_wave"] = infod
    print("dw", infod, f"{time.time()-t0:.0f}s")
    OUT["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "results" / "summary.json").write_text(json.dumps(OUT, indent=2))

    # Figure 1: detuning sweep
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    for r in range(p.shape[1]):
        ax[0].plot(z, p[:, r], lw=0.6, alpha=0.8)
    zz = np.linspace(-3, 11, 300)
    upper = [LLE(N, D2, f2=8.0).homogeneous_states(x)[-1] for x in zz]
    ax[0].plot(zz, upper, "k--", lw=1, label="flat CW solution (upper branch)")
    ax[0].axvline(soliton_upper_detuning(8.0), color="gray", ls=":", label=r"$\pi^2 f^2/8$")
    ax[0].set(xlabel=r"normalized detuning $\zeta$", ylabel=r"mean intracavity power $\langle|\psi|^2\rangle$",
              title=f"{len(counts)} laser scans, $f^2$ = 8: chaotic comb, then soliton steps")
    ax[0].legend(fontsize=8)
    ax[0].set_ylim(0, 8)
    vals, cnt = np.unique(counts, return_counts=True)
    ax[1].bar(vals, cnt)
    ax[1].set(xlabel=r"number of solitons at $\zeta$ = 8", ylabel="scans", title="Soliton number is random from scan to scan")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "detuning_sweep.png", dpi=150)

    # Figure 2: single soliton
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    th = ms.theta - np.pi
    shift = np.argmax(np.abs(psi1)) - N // 2
    ax[0].plot(th, np.roll(np.abs(psi1) ** 2, -shift), label="simulation")
    ax[0].plot(th, np.abs(ms.soliton_ansatz(6.0)) ** 2, "--", label="sech ansatz")
    ax[0].set(xlim=(-0.6, 0.6), xlabel=r"$\theta$ (rad)", ylabel=r"$|\psi|^2$", title=r"Single soliton, $\zeta$ = 6, $f^2$ = 8")
    ax[0].legend(fontsize=8)
    order = np.argsort(ms.mu)
    w = np.sqrt(D2 / 6.0)
    env = (np.sqrt(12.0) * w / 2) / np.cosh(np.pi * ms.mu * w / 2)
    ax[1].stem(ms.mu[order], 10 * np.log10(np.abs(a1[order]) ** 2 + 1e-30), bottom=-120, markerfmt=" ", basefmt=" ")
    ax[1].plot(ms.mu[order], 10 * np.log10(env[order] ** 2), "r--", label=r"sech$^2$ envelope")
    ax[1].set(xlim=(-120, 120), ylim=(-100, 5), xlabel=r"mode number $\mu$", ylabel="comb line power (dB)", title="Comb spectrum")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "single_soliton.png", dpi=150)

    # Figure 3: existence boundary + dispersive wave
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ff = np.linspace(2, 11, 50)
    ax[0].plot(ff, soliton_upper_detuning(ff), "k--", label=r"$\zeta_{max}=\pi^2 f^2/8$")
    ax[0].plot(f2s, last, "o", ms=8, label="simulation: soliton lost")
    ax[0].set(xlabel=r"pump power $f^2$", ylabel=r"detuning $\zeta$", title="Upper edge of the soliton step")
    ax[0].legend(fontsize=8)
    order = np.argsort(md.mu)
    P = 10 * np.log10(np.abs(ad[order]) ** 2 + 1e-30)
    ax[1].stem(md.mu[order], P, bottom=-120, markerfmt=" ", basefmt=" ")
    ax[1].axvline(infod["mu_dw_predicted_with_drift"], color="r", ls="--", label="phase matching (with soliton drift)")
    ax[1].axvline(infod["dint_zero_crossing"], color="gray", ls=":", label=r"$D_{int}=0$ crossing")
    ax[1].set(xlim=(-150, 150), ylim=(-110, 5), xlabel=r"mode number $\mu$", ylabel="dB",
              title=rf"Third-order dispersion $d_3$ = {infod['d3']}: dispersive wave")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "existence_and_dispersive_wave.png", dpi=150)
    print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
