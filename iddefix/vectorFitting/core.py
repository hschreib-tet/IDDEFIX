"""Core frequency-domain vector fitting.

Relaxed vector fitting with the fast QR pole identification, written from

[1] B. Gustavsen and A. Semlyen, "Rational approximation of frequency
    domain responses by Vector Fitting", IEEE Trans. Power Delivery,
    vol. 14, no. 3, pp. 1052-1061, 1999.
[2] B. Gustavsen, "Improving the pole relocating properties of vector
    fitting", IEEE Trans. Power Delivery, vol. 21, no. 3, pp. 1587-1592,
    2006.
[3] D. Deschrijver, M. Mrozowski, T. Dhaene, and D. De Zutter,
    "Macromodeling of Multiport Systems Using a Fast Implementation of
    the Vector Fitting Method", IEEE Microwave and Wireless Components
    Letters, vol. 18, no. 6, pp. 383-385, 2008.

All responses share one pole set; response ``m`` is modelled as

    H_m(s) = d_m + e_m * s + sum_n r_mn / (s - p_n),    s = 2j * pi * f.

H_m is the transform of a real time signal, so complex poles and residues
come in conjugate pairs and d_m, e_m are real.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class VectorFitResult:
    """Fitted model. ``residues`` has shape ``(poles,)`` for one response
    and ``(responses, poles)`` for several; ``fitted_response`` has the
    shape of the input response. ``rms_errors[0]`` belongs to the starting
    poles, ``rms_errors[i]`` to relocation ``i``."""

    poles: np.ndarray
    residues: np.ndarray
    direct_term: float | np.ndarray
    proportional_term: float | np.ndarray
    fitted_response: np.ndarray
    rms_errors: list[float]


def vector_fit(
    frequencies,
    response,
    poles,
    n_iterations=10,
    weights=None,
    direct_term=True,
    proportional_term=False,
    enforce_stability=True,
):
    """Fit poles, residues and polynomial terms to frequency-domain data.

    Parameters
    ----------
    frequencies : array_like
        Sample frequencies [Hz].
    response : array_like
        Complex data, shape ``(frequencies,)`` or ``(frequencies, responses)``.
    poles : array_like
        Starting poles [rad/s]. Only real poles and poles with a positive
        imaginary part are read; their conjugates are added automatically.
    n_iterations : int
        Number of pole relocations. ``0`` only fits residues.
    weights : array_like, optional
        Non-negative weights, shape ``(frequencies,)`` or like ``response``.
    direct_term, proportional_term : bool or sequence of bool
        Fit the constant term ``d`` and the term ``e * s``, for all
        responses or one switch per response.
    enforce_stability : bool
        Mirror poles with a positive real part into the left half-plane.

    Returns
    -------
    VectorFitResult
    """
    s = 2j * np.pi * np.asarray(frequencies, dtype=float).ravel()
    data = np.asarray(response, dtype=complex)
    single_response = data.ndim == 1
    data = data.reshape(s.size, -1)
    weights = np.ones(data.shape) if weights is None else weights
    weights = np.broadcast_to(
        np.asarray(weights, dtype=float).reshape(s.size, -1), data.shape
    )
    # Polynomial columns [1, s] and which of them each response uses.
    polynomial = np.column_stack([np.ones_like(s), s])
    switches = np.column_stack(
        [
            np.broadcast_to(direct_term, data.shape[1]),
            np.broadcast_to(proportional_term, data.shape[1]),
        ]
    ).astype(bool)

    poles = _canonical(poles)
    rms_errors = []
    for iteration in range(n_iterations + 1):
        if iteration:
            poles = _relocate(s, data, weights, poles, polynomial, switches)
            if enforce_stability:
                poles = np.where(poles.real > 0, -poles.conj(), poles)
            poles = _canonical(poles)
        residues, terms, fitted = _residues(
            s, data, weights, poles, polynomial, switches
        )
        rms_errors.append(float(np.sqrt(np.mean(np.abs(fitted - data) ** 2))))

    d, e = terms.T
    if single_response:
        residues, d, e, fitted = residues[0], d[0], e[0], fitted[:, 0]
    return VectorFitResult(poles, residues, d, e, fitted, rms_errors)


def _canonical(poles):
    """Real poles first, then pairs ``(p, conj(p))`` sorted by Im(p)."""
    poles = np.asarray(poles, dtype=complex).ravel()
    tolerance = 1e-12 * np.max(np.abs(poles))
    real = np.sort(poles[np.abs(poles.imag) <= tolerance].real)
    upper = poles[poles.imag > tolerance]
    upper = upper[np.argsort(upper.imag)]
    pairs = np.column_stack([upper, upper.conj()]).ravel()
    return np.concatenate([real, pairs])


def _basis(s, poles):
    """Partial fractions with real coefficients: a pair contributes
    ``1/(s-p) + 1/(s-p*)`` and ``j/(s-p) - j/(s-p*)``."""
    n_real = np.count_nonzero(poles.imag == 0)
    first = 1 / (s[:, None] - poles[n_real::2])
    second = 1 / (s[:, None] - poles[n_real + 1 :: 2])
    pairs = np.stack([first + second, 1j * (first - second)], axis=2)
    return np.hstack([1 / (s[:, None] - poles[:n_real]), pairs.reshape(s.size, -1)])


def _relocate(s, data, weights, poles, polynomial, switches):
    """One relaxed pole relocation [2]: the new poles are the zeros of the
    weighting function sigma(s) = d~ + sum c~_n basis_n(s)."""
    basis = _basis(s, poles)
    sigma = np.column_stack([basis, np.ones_like(s)])

    # Fast QR [3]: eliminate each response's own unknowns and keep only
    # the equations for the shared sigma coefficients.
    rows = []
    for values, weight, switch in zip(data.T, weights.T, switches):
        numerator = np.column_stack([basis, polynomial[:, switch]])
        n_numerator = numerator.shape[1]
        block = np.hstack(
            [weight[:, None] * numerator, -(weight * values)[:, None] * sigma]
        )
        triangle = np.linalg.qr(_real(block), mode="r")
        rows.append(triangle[n_numerator:, n_numerator:])

    # Relaxation: Re(sum_k sigma(s_k)) = number of samples.
    scale = np.linalg.norm(weights * data) / s.size
    rows.append(scale * np.real(np.sum(sigma, axis=0))[None, :])
    matrix = np.vstack(rows)
    rhs = np.zeros(matrix.shape[0])
    rhs[-1] = scale * s.size

    solution = _lstsq(matrix, rhs)
    coefficients, sigma_direct = solution[:-1], solution[-1]
    if abs(sigma_direct) < 1e-8:
        sigma_direct = np.copysign(1e-8, sigma_direct)

    # Zeros of sigma = eigenvalues of A - b c~ / d~ (real state space).
    n_real = np.count_nonzero(poles.imag == 0)
    state = np.diag(poles.real)
    b = np.ones(poles.size)
    for k in range(n_real, poles.size, 2):
        state[k, k + 1], state[k + 1, k] = poles[k].imag, -poles[k].imag
        b[k], b[k + 1] = 2, 0
    return np.linalg.eigvals(state - np.outer(b, coefficients) / sigma_direct)


def _residues(s, data, weights, poles, polynomial, switches):
    """Least-squares residues and polynomial terms ``(d, e)`` for fixed
    poles; switched-off terms are zero."""
    basis = _basis(s, poles)
    c = np.zeros((data.shape[1], poles.size))
    terms = np.zeros((data.shape[1], 2))
    for m, (values, w, switch) in enumerate(zip(data.T, weights.T, switches)):
        matrix = np.column_stack([basis, polynomial[:, switch]])
        solution = _lstsq(_real(w[:, None] * matrix), _real(w * values))
        c[m], terms[m, switch] = solution[: poles.size], solution[poles.size :]

    n_real = np.count_nonzero(poles.imag == 0)
    residues = c.astype(complex)
    residues[:, n_real::2] = c[:, n_real::2] + 1j * c[:, n_real + 1 :: 2]
    residues[:, n_real + 1 :: 2] = residues[:, n_real::2].conj()
    return residues, terms, basis @ c.T + polynomial @ terms.T


def _real(values):
    """Split complex equations into real and imaginary parts."""
    return np.concatenate([values.real, values.imag])


def _lstsq(matrix, rhs):
    """Least squares with unit column norms (basis entries ~1/omega)."""
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0] = 1
    return np.linalg.lstsq(matrix / norms, rhs, rcond=None)[0] / norms
