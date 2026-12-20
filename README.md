# Kerr soliton microcombs from the Lugiato–Lefever equation

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

A from-scratch split-step solver for the normalized Lugiato–Lefever equation (LLE), used to reproduce three textbook features of dissipative Kerr soliton microcombs and to check each one against an analytic prediction:

1. **Soliton steps** when the pump laser is tuned from blue to red across a resonance (Herr et al., Nat. Photon. 2014).
2. **The upper edge of the soliton step**, $\zeta_{max}\approx\pi^2 f^2/8$.
3. **Dispersive-wave emission** when third-order dispersion is added, and where in the spectrum the wave appears. This is the effect used for frequency-agile spectral endpoints in optical frequency division (Vahala group, *Nat. Photon.* 2025).

$$\frac{\partial a_\mu}{\partial t}=-\bigl(1+i\zeta+iD_{int}(\mu)\bigr)a_\mu+i\,\mathcal F\!\left[|\psi|^2\psi\right]_\mu+f\,\delta_{\mu0},\qquad D_{int}(\mu)=d_2\mu^2+d_3\mu^3$$

Time is in units of $2/\kappa$, $\zeta$ is the normalized pump detuning, $f^2$ is the pump power relative to the parametric threshold, and $\psi(\theta)=\sum_\mu a_\mu e^{i\mu\theta}$ is the intracavity field. All runs use 512 modes and $d_2=0.04$.

## Results

All numbers come from [`results/summary.json`](results/summary.json), produced by `experiments/run_all.py`.

### 1. Laser scans produce soliton steps

![sweep](figures/detuning_sweep.png)

Twelve scans from vacuum noise, $f^2=8$, $\zeta$ swept from −3 to 11 at 0.05 per time unit. Each scan follows the flat CW branch, breaks into Turing rolls near $\zeta\approx0.3$, and turns chaotic around $\zeta\approx2.5$. It then drops onto a flat **soliton step** whose height is set by the number of solitons. At $\zeta=8$ the scans held **0, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5** solitons. Which state you land in depends on the noise, which is why single-soliton generation in experiments needs tricks such as backward tuning or auxiliary-laser heating. Every surviving step ends near $\pi^2f^2/8=9.87$.

### 2. Single soliton and its comb spectrum

![soliton](figures/single_soliton.png)

Starting from the sech ansatz at $\zeta=6$ and integrating for 60 time units relaxes it to the exact stationary soliton. The approximate ansatz $\sqrt{2\zeta}\,\mathrm{sech}(\theta\sqrt{\zeta/d_2})$ gets the shape right but is not exact. The simulated peak amplitude above the background is 3.97 (ansatz: 3.46), and the half-width is 0.074 rad (ansatz: 0.082). The spectrum follows the expected $\mathrm{sech}^2$ envelope over about 80 dB, with the pump line standing above it at $\mu=0$.

### 3. Where does the soliton step end?

| $f^2$ | 3 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| $\pi^2f^2/8$ | 3.70 | 4.93 | 7.40 | 9.87 | 12.34 |
| simulated loss detuning | 3.84 | 5.06 | 7.53 | 9.99 | 12.45 |

The table uses a sweep rate of 0.02 and starts at 75% of the predicted edge $\pi^2 f^2/8$. To isolate the effect of sweep rate, we repeated the scan at $r=0.08, 0.04, 0.02, 0.01$ from 90% of that edge and recorded the last detuning with a detectable pulse. Near a saddle-node, recovery slows down, so the field can linger near the vanished steady state while detuning keeps rising. The [slow-passage model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6836434/) predicts a delay proportional to $r^{-1/3}$ in time, hence $r^{2/3}$ in detuning.

![Last detected pulse versus sweep rate and its two-thirds power, extrapolated to zero for two pump powers](figures/sweep_rate.png)

At $f^2=3$, fitting a line in $r^{2/3}$ reduces the RMS residual from 0.0102 to 0.0009 and moves the zero-rate intercept from 3.760 to 3.695, close to the predicted 3.701. At $f^2=8$, the fits are nearly tied (0.0052 vs 0.0049), and their intercepts of 9.910 and 9.844 straddle the prediction of 9.870. Both scans suggest that finite sweep rate accounts for most of the excess at $r=0.02$, weakening the case for attributing it mainly to the large-detuning approximation. Four rates and a pulse detector sampled every $0.2r$ in detuning leave the small static offset uncertain, especially at higher power.

At fixed $f^2=8$, the relative mismatch between $\langle |\psi|^2\rangle$ and $f\,\mathrm{Re}\langle\psi\rangle$ at $t=40$ is below $10^{-4}$ for $\zeta=6,8$. At $\zeta=5$ it is 3.56%. The field is still evolving at that instant. Running `python experiments/energy_balance.py` continues the trajectory to $t=200$ and prints the range of peak power in each 20-unit window. This range falls from 2.510 in the first window to 0.216 in the last, with successive ratios near 0.71 late in the run.

![Peak power from t = 40 to 60 and decay of its peak-to-peak range through t = 200 at detuning 5](figures/transient.png)

### 4. Dispersive wave from third-order dispersion

![dw](figures/existence_and_dispersive_wave.png)

With $d_3=-0.0012$ the integrated dispersion crosses zero at $\mu=-d_2/d_3=33.3$, and the soliton sheds a dispersive wave on that side. A linear wave at mode $\mu$ is phase-matched to the soliton when

$$\zeta+D_{int}(\mu)-v\mu=0,$$

where $v$ is the soliton's drift velocity, the "recoil" caused by the asymmetric spectrum. Measuring $v=-0.343$ rad per time unit from the soliton's peak position gives the predictions below:

| | mode $\mu$ |
|---|---|
| $D_{int}=0$ crossing | 33.3 |
| phase matching, ignoring drift | 37.0 |
| phase matching with measured drift | **42.8** |
| dispersive-wave peak in the simulation | **43** |

Leaving out the soliton recoil puts the prediction six modes off. With the recoil included, the prediction lands on the simulated peak.

#### Varying third-order dispersion

![Mode predictions and simulated peaks for four dispersion values](figures/dw_position.png)

![Measured soliton drift and a proportional reference line](figures/dw_drift.png)

At $d_2=0.04$, $\zeta=6$ and $f^2=8$, increasing $|d_3|$ from 0.0008 to 0.0020 moves the simulated peak from mode 57 to 30, while the drift correction is 4.76, 5.77, 5.68 and 5.72 modes in sweep order.
For the no-drift root $\mu_0$, expanding the phase-matching equation to first order in $v$ gives $\Delta\mu \approx v\mu_0/D'_{int}(\mu_0) = |v|/(d_2+3\zeta/\mu_0^2)$, so the growing denominator partly offsets the increase in drift speed.
This explains the similar shifts at the last three points only approximately, and the measured ratios $v/d_3$ (298, 286, 244, 225) rule out a single proportionality constant across the sweep.

## Code

```
microcomb/lle.py          LLE integrator (Strang split-step, exact linear+pump step), batch runs, helpers
experiments/sweep_rate.py sweep-rate fits and zero-rate extrapolations (section 3)
experiments/energy_balance.py  steady-state balance, peak phases and damped oscillations (section 3)
experiments/dw_vs_d3.py   dispersive-wave positions and soliton drift (section 4)
experiments/run_all.py    original four experiments, figures, results/summary.json (~2 min on a laptop)
tests/test_lle.py         flat steady state vs the cubic, cavity decay, 2nd-order convergence, soliton stability and energy balance
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
python experiments/sweep_rate.py
python experiments/energy_balance.py
python experiments/dw_vs_d3.py
```

The linear step, including the CW pump, is solved exactly per mode: $a_0\leftarrow a_0e^{Lh}+f(e^{Lh}-1)/L$. The Kerr step is solved exactly in the angle domain. Combining them as half-linear / nonlinear / half-linear gives second-order accuracy, which `test_second_order_convergence` checks: halving the step cuts the error by 3–5×. Independent runs are stacked along a batch axis, so the twelve scans advance together in a single FFT call.

## Limitations and next steps

* Thermal effects, Raman self-frequency shift and avoided mode crossings are left out. These set the soliton step length and single-soliton access in real Si₃N₄ resonators. A thermal equation coupled to $\zeta$ would be the first addition.
* Pulse counting uses a fixed peak threshold and is only meaningful away from the moment a soliton decays.
* Next experiments: the soliton's timing jitter from pump noise, and how the dispersive wave pins the repetition rate. These connect directly to low-noise microwave generation.

## References

1. T. Herr et al., *Temporal solitons in optical microresonators*, Nat. Photon. 8, 145 (2014).
2. S. Coen, Y. K. Chembo, *Universal scaling laws of Kerr frequency combs*, Opt. Lett. 38, 1790 (2013).
3. V. Brasch et al., *Photonic chip-based optical frequency comb using soliton Cherenkov radiation*, Science 351, 357 (2016).
4. X. Yi, Q.-F. Yang, K. Y. Yang, M.-G. Suh, K. Vahala, *Soliton frequency comb at microwave rates in a high-Q silica microresonator*, Optica 2, 1078 (2015).
5. T. J. Kippenberg, A. L. Gaeta, M. Lipson, M. L. Gorodetsky, *Dissipative Kerr solitons in optical microresonators*, Science 361, eaan8083 (2018).
