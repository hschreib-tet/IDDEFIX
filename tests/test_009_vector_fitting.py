"""Frequency-domain vector fitting: exact recovery of known rational models.

Resonator impedances are exactly rational, so vector fitting must recover
their poles and residues to round-off. The fitted residues must also
rebuild the analytical resonator wakes, which checks the plane convention.
"""

import numpy as np
import pytest

from iddefix import VectorFitting
from iddefix.resonatorFormulas import Impedances, Wakes
from iddefix.vectorFitting import routines
from iddefix.vectorFitting.core import vector_fit

FREQUENCIES = np.linspace(1e6, 2e9, 800)
TIMES = np.linspace(1e-11, 20e-9, 500)
RESONATORS = np.array([500, 30, 0.5e9, 1200, 80, 1.1e9, 300, 8, 1.7e9])
SECOND_RESONATORS = np.array([10, 30, 0.5e9, 50, 80, 1.1e9, 900, 8, 1.7e9])

IMPEDANCE = {
    "longitudinal": Impedances.n_Resonator_longitudinal_imp,
    "transverse": Impedances.n_Resonator_transverse_imp,
}
WAKE = {
    "longitudinal": Wakes.n_Resonator_longitudinal_wake,
    "transverse": Wakes.n_Resonator_transverse_wake,
}


def test_core_recovers_rational_model():
    poles = np.array([-3e8, -2e7 + 2.5e9j, -2e7 - 2.5e9j, -5e7 + 8e9j, -5e7 - 8e9j])
    residues = np.array([2e9, 3e9 + 1e9j, 3e9 - 1e9j, 5e9 - 2e9j, 5e9 + 2e9j])
    data = routines.evaluate(FREQUENCIES, poles, residues, direct_term=7.0)

    fit = vector_fit(FREQUENCIES, data, routines.starting_poles(FREQUENCIES, 5))

    np.testing.assert_allclose(
        np.sort_complex(fit.poles), np.sort_complex(poles), rtol=1e-10
    )
    assert fit.direct_term == pytest.approx(7.0, rel=1e-9)
    assert fit.rms_errors[-1] < 1e-9
    assert len(fit.rms_errors) == 11


def test_core_conjugate_structure_and_stability():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((FREQUENCIES.size, 2)) @ [1, 1j]
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS) + 5 * noise
    start = routines.starting_poles(FREQUENCIES, 10)
    start[1::2] *= -1  # unstable starting poles

    fit = vector_fit(FREQUENCIES, data, start, proportional_term=True)

    assert np.all(fit.poles.real < 0)
    n_real = np.count_nonzero(fit.poles.imag == 0)
    pairs, residue_pairs = fit.poles[n_real:], fit.residues[n_real:]
    np.testing.assert_array_equal(pairs[1::2], pairs[0::2].conj())
    np.testing.assert_array_equal(residue_pairs[1::2], residue_pairs[0::2].conj())
    assert np.isrealobj(fit.direct_term) and np.isrealobj(fit.proportional_term)


def test_core_zero_iterations_keeps_poles():
    start = routines.starting_poles(FREQUENCIES, 6)
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)

    fit = vector_fit(FREQUENCIES, data, start, n_iterations=0)

    np.testing.assert_array_equal(fit.poles, start)
    assert len(fit.rms_errors) == 1


def test_core_multi_response_shares_poles():
    data = np.column_stack(
        [
            IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS),
            IMPEDANCE["longitudinal"](FREQUENCIES, SECOND_RESONATORS),
        ]
    )
    start = routines.starting_poles(FREQUENCIES, 6)

    fit = vector_fit(FREQUENCIES, data, start, direct_term=False)

    assert fit.residues.shape == (2, 6)
    assert fit.fitted_response.shape == data.shape
    for residues, expected in zip(fit.residues, [RESONATORS, SECOND_RESONATORS]):
        parameters, _ = routines.poles_to_resonators(fit.poles, residues)
        np.testing.assert_allclose(parameters.ravel(), expected, rtol=1e-9)
    np.testing.assert_allclose(
        routines.evaluate(FREQUENCIES, fit.poles, fit.residues), data, atol=1e-8
    )


def test_iterative_fit_stops_at_required_order():
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)

    fit, errors = routines.iterative_vector_fit(
        FREQUENCIES, data, max_poles=16, error_limit=1e-8, direct_term=False
    )

    assert list(errors) == [2, 4, 6]
    assert fit.poles.size == 6


@pytest.mark.parametrize("plane", ["longitudinal", "transverse"])
def test_framework_single_impedance(plane):
    impedance = IMPEDANCE[plane](FREQUENCIES, RESONATORS)

    vf = VectorFitting(
        FREQUENCIES, impedance, plane=plane, direct_term=False, N_resonators=3
    )
    fit = vf.run_vector_fitting(verbose=False)
    parameters, mismatch = vf.get_resonator_parameters(display=False)

    assert fit is vf.fit and fit.poles.size == 6
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-9)
    assert np.max(mismatch) < 1e-9
    np.testing.assert_allclose(vf.get_impedance(), impedance, atol=1e-8)
    np.testing.assert_allclose(fit.fitted_response, impedance, atol=1e-8)
    expected = WAKE[plane](TIMES, RESONATORS)
    np.testing.assert_allclose(
        vf.get_wake(TIMES), expected, atol=1e-9 * np.max(np.abs(expected))
    )


def test_framework_both_planes_share_poles():
    # Transverse impedances orders of magnitude larger than the
    # longitudinal one: the per-column scaling must keep all exact.
    transverse = (
        1e4 * SECOND_RESONATORS * np.tile([1, 0, 0], 3)
        + np.tile([0, 1, 1], 3) * SECOND_RESONATORS
    )
    planes = ["longitudinal", "transverse", "transverse"]
    sets = [RESONATORS, transverse, transverse * np.tile([2, 1, 1], 3)]
    impedance = np.column_stack(
        [IMPEDANCE[p](FREQUENCIES, s) for p, s in zip(planes, sets)]
    )

    vf = VectorFitting(FREQUENCIES, impedance, plane=planes, direct_term=False)
    vf.run_vector_fitting(n_poles=6, verbose=False)
    parameters, mismatch = vf.get_resonator_parameters(display=False)

    assert parameters.shape == (3, 9) and mismatch.shape == (3, 3)
    for row, expected in zip(parameters, sets):
        np.testing.assert_allclose(row, expected, rtol=1e-8)
    np.testing.assert_allclose(vf.get_impedance(), impedance, rtol=0, atol=1e-6)
    wakes = vf.get_wake(TIMES)
    for column, plane, expected in zip(wakes.T, planes, sets):
        reference = WAKE[plane](TIMES, expected)
        np.testing.assert_allclose(
            column, reference, atol=1e-8 * np.max(np.abs(reference))
        )


def test_framework_iterative_and_display(capsys):
    impedance = IMPEDANCE["transverse"](FREQUENCIES, RESONATORS)

    vf = VectorFitting(FREQUENCIES, impedance, plane="transverse", direct_term=False)
    vf.run_iterative_vector_fitting(max_poles=16, error_limit=1e-8, verbose=False)
    vf.get_resonator_parameters()

    assert vf.fit.poles.size == 6
    assert "Residue mismatch" in capsys.readouterr().out
    with pytest.raises(ValueError, match="plane"):
        VectorFitting(FREQUENCIES, impedance, plane="vertical")
    with pytest.raises(ValueError, match="plane"):
        VectorFitting(FREQUENCIES, impedance, plane=["transverse"] * 2)


def test_polynomial_terms_per_response():
    planes = ["longitudinal", "transverse"]
    direct, inductance = 50.0, 2e-8  # longitudinal: Z += 50 Ohm + j omega L
    impedance = np.column_stack(
        [
            IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)
            + direct
            + 2j * np.pi * FREQUENCIES * inductance,
            IMPEDANCE["transverse"](FREQUENCIES, SECOND_RESONATORS),
        ]
    )

    vf = VectorFitting(
        FREQUENCIES,
        impedance,
        plane=planes,
        direct_term=[True, False],
        proportional_term=[True, False],
    )
    fit = vf.run_vector_fitting(n_poles=6, verbose=False)

    np.testing.assert_allclose(fit.direct_term, [direct, 0], rtol=1e-8)
    np.testing.assert_allclose(fit.proportional_term, [inductance, 0], rtol=1e-8)
    parameters, _ = vf.get_resonator_parameters(display=False)
    np.testing.assert_allclose(parameters[0], RESONATORS, rtol=1e-8)
    np.testing.assert_allclose(parameters[1], SECOND_RESONATORS, rtol=1e-8)

    own = vf.run_vector_fitting(poles=fit.poles, n_iterations=0, verbose=False)
    np.testing.assert_array_equal(own.poles, fit.poles)

    # Model assumptions are attributes and can be changed between runs.
    vf.direct_term = vf.proportional_term = False
    refit = vf.run_vector_fitting(n_poles=6, verbose=False)
    assert np.all(refit.direct_term == 0) and np.all(refit.proportional_term == 0)
    with pytest.raises(ValueError, match="N_resonators"):
        vf.run_vector_fitting()
