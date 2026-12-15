"""Tools around the core vector fit: starting poles, weights, errors,
order search, model evaluation and the resonator equivalent."""

import numpy as np

from .core import vector_fit


def starting_poles(frequencies, n_poles, spacing="linear", damping=0.01):
    """Weakly damped pairs ``beta * (-damping +/- 1j)`` at the centres of
    equal (``"linear"``) or equal-ratio (``"log"``) bins over the positive
    frequencies [1]. An odd count adds one real pole at the centre."""
    positive = np.asarray(frequencies, dtype=float)
    positive = positive[positive > 0]
    low, high = positive.min(), positive.max()

    def place(x):
        if spacing == "linear":
            return low + x * (high - low)
        if spacing == "log":
            return low * (high / low) ** x
        raise ValueError("spacing must be 'linear' or 'log'.")

    n_pairs = n_poles // 2
    beta = 2 * np.pi * place((np.arange(n_pairs) + 0.5) / max(n_pairs, 1))
    upper = beta * (-damping + 1j)
    real = [-2 * np.pi * place(0.5)] * (n_poles % 2)
    pairs = np.column_stack([upper, upper.conj()]).ravel()
    return np.concatenate([real, pairs])


def amplitude_weights(response, exponent=1.0, floor=1e-3):
    """Weights ``max(|F| / max|F|, floor) ** -exponent`` per response, so
    small values count more for ``exponent > 0``."""
    amplitude = np.abs(response)
    return np.maximum(amplitude / amplitude.max(axis=0), floor) ** -exponent


def fit_error(response, fitted, kind="global", floor=1e-3):
    """Largest error over all samples and responses.

    ``"global"``: ``|fit - F| / max|F|``.
    ``"local"``: ``|fit - F| / max(|F|, floor * max|F|)``.
    """
    amplitude = np.abs(response)
    peak = amplitude.max(axis=0)
    if kind == "global":
        scale = peak
    elif kind == "local":
        scale = np.maximum(amplitude, floor * peak)
    else:
        raise ValueError("kind must be 'global' or 'local'.")
    return float(np.max(np.abs(fitted - response) / scale))


def iterative_vector_fit(
    frequencies,
    response,
    max_poles,
    error_limit,
    min_poles=2,
    pole_step=2,
    initial_poles=(),
    error_kind="global",
    error_floor=1e-3,
    weight_exponent=0.0,
    weight_floor=1e-3,
    spacing="linear",
    verbose=False,
    **fit_options,
):
    """Increase the number of poles until ``fit_error < error_limit``.

    ``initial_poles`` (full conjugate pairs) are part of every start set;
    generated starting poles fill up the rest. ``fit_options`` go to
    :func:`vector_fit`.

    Returns
    -------
    best_fit, errors
        The first fit below the limit (else the best one) and a dict
        ``{n_poles: error}``.
    """
    weights = amplitude_weights(response, weight_exponent, weight_floor)
    initial_poles = np.asarray(initial_poles, dtype=complex)
    best_fit, best_error, errors = None, np.inf, {}

    for n_poles in range(max(min_poles, initial_poles.size), max_poles + 1, pole_step):
        poles = np.concatenate(
            [
                initial_poles,
                starting_poles(frequencies, n_poles - initial_poles.size, spacing),
            ]
        )
        fit = vector_fit(frequencies, response, poles, weights=weights, **fit_options)
        errors[n_poles] = fit_error(
            response, fit.fitted_response, error_kind, error_floor
        )
        if verbose:
            print(f"poles = {n_poles:3d} | error = {errors[n_poles]:.3e}")
        if errors[n_poles] < best_error:
            best_fit, best_error = fit, errors[n_poles]
        if best_error < error_limit:
            break

    return best_fit, errors


def evaluate(frequencies, poles, residues, direct_term=0.0, proportional_term=0.0):
    """``d + e*s + sum r / (s - p)`` at ``s = 2j*pi*f``; residues of shape
    ``(poles,)`` or ``(responses, poles)``."""
    s = 2j * np.pi * np.asarray(frequencies, dtype=float).reshape(-1, 1)
    response = (
        (1 / (s - np.asarray(poles))) @ np.atleast_2d(residues).T
        + np.atleast_1d(direct_term)
        + s * np.atleast_1d(proportional_term)
    )
    return response[:, 0] if np.ndim(residues) == 1 else response


def evaluate_time(times, poles, residues):
    """Real time signal ``sum r * exp(p t)`` for ``t >= 0`` (zero before).
    Direct and proportional terms (delta functions) are not included."""
    times = np.asarray(times, dtype=float).reshape(-1, 1)
    signal = np.real(
        np.exp(np.maximum(times, 0) * np.asarray(poles)) @ np.atleast_2d(residues).T
    )
    signal = np.where(times >= 0, signal, 0.0)
    return signal[:, 0] if np.ndim(residues) == 1 else signal


def poles_to_resonators(poles, residues, plane="longitudinal"):
    """Resonator ``(Rs, Q, fr)`` for each stable complex pole pair.

    ``p = -alpha + j omega_d`` gives ``fr = |p| / 2pi`` and
    ``Q = |p| / 2alpha``. ``Rs`` is the least-squares fit of the residue
    to the residue of a resonator with ``Rs = 1`` (from the wakes in
    :mod:`iddefix.resonatorFormulas`). Residues must belong to the real
    wake, i.e. a transverse impedance divided by ``1j``. Real poles
    (including overdamped resonators, Q < 0.5) are skipped.

    Returns
    -------
    parameters : ndarray, shape (resonators, 3)
        Rows ``(Rs, Q, fr)`` sorted by ``fr``.
    mismatch : ndarray, shape (resonators,)
        ``|r - r_resonator| / |r|``; near zero for a pure resonator.
    """
    poles = np.asarray(poles)
    residues = np.asarray(residues)
    keep = (poles.imag > 0) & (poles.real < 0)
    poles, residues = poles[keep], residues[keep]

    alpha, omega_d, omega_r = -poles.real, poles.imag, np.abs(poles)
    if plane == "longitudinal":
        unit = alpha * (1 + 1j * alpha / omega_d)
    elif plane == "transverse":
        unit = -1j * alpha * omega_r / omega_d
    else:
        raise ValueError("plane must be 'longitudinal' or 'transverse'.")

    shunt_impedance = np.real(unit.conj() * residues) / np.abs(unit) ** 2
    mismatch = np.abs(residues - shunt_impedance * unit) / np.abs(residues)
    parameters = np.column_stack(
        [shunt_impedance, omega_r / (2 * alpha), omega_r / (2 * np.pi)]
    )
    order = np.argsort(parameters[:, 2])
    return parameters[order], mismatch[order]
