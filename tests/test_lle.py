import numpy as np

from microcomb.lle import LLE, count_pulses


def test_flat_steady_state_matches_cubic():
    m = LLE(n_modes=64, f2=2.0)
    zeta = 1.0
    psi = np.zeros(64, complex)
    psi, _, _ = m.evolve(psi, lambda t: zeta, 40.0, h=1e-2)
    y = np.mean(np.abs(psi) ** 2)
    assert np.isclose(y, m.homogeneous_states(zeta)[0], rtol=1e-4)
    f = m.f
    assert np.isclose(np.abs(psi[0] * (1 + 1j * (zeta - y))), f, rtol=1e-4)


def test_cavity_decay_without_pump():
    m = LLE(n_modes=32, f2=0.0)
    psi = 1e-3 * np.ones(32, complex)
    psi, _, _ = m.evolve(psi, lambda t: 0.0, 1.0, h=1e-3)
    assert np.isclose(np.mean(np.abs(psi) ** 2), 1e-6 * np.exp(-2.0), rtol=1e-6)


def test_second_order_convergence():
    m = LLE(n_modes=128, d2=0.05, f2=6.0)
    psi0 = m.soliton_ansatz(4.0)
    run = lambda h: m.evolve(psi0.copy(), lambda t: 4.0, 1.0, h=h)[0]
    ref = run(2.5e-4)
    e1 = np.linalg.norm(run(4e-3) - ref)
    e2 = np.linalg.norm(run(2e-3) - ref)
    assert 3.0 < e1 / e2 < 5.0  # error ~ h^2


def test_single_soliton_is_stable():
    m = LLE(n_modes=256, d2=0.04, f2=8.0)
    psi, _, _ = m.evolve(m.soliton_ansatz(6.0), lambda t: 6.0, 30.0)
    assert count_pulses(psi) == 1


def test_stationary_soliton_energy_balance():
    model = LLE(f2=8.0)
    for zeta in (6.0, 8.0):
        psi, _, _ = model.evolve(model.soliton_ansatz(zeta), lambda t: zeta, 40.0)
        assert count_pulses(psi) == 1
        loss = np.mean(np.abs(psi) ** 2)
        drive = model.f * psi.real.mean()
        assert abs(loss - drive) / loss < 1e-4
