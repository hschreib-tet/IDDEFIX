"""Vector fitting of impedances with an EvolutionaryAlgorithm-like API."""

import numpy as np

from .._table import display_resonator_table
from .core import vector_fit
from .routines import (
    evaluate,
    evaluate_time,
    iterative_vector_fit,
    poles_to_resonators,
    starting_poles,
)


class VectorFitting:
    """Fit one or several impedances with one common pole set.

    Several impedances (columns of ``y_data``), for example both planes or
    several offsets, share the poles (the modes of the structure) and get
    their own residues. The result is the pole-residue model in ``fit``;
    :meth:`get_resonator_parameters` converts it to resonators on request.

    Parameters
    ----------
    x_data : array_like
        Frequencies [Hz].
    y_data : array_like
        Complex impedance(s) [Ohm or Ohm/m], shape ``(frequencies,)`` or
        ``(frequencies, impedances)``, convention of
        :mod:`iddefix.resonatorFormulas`.
    N_resonators : int, optional
        Default number of poles is ``2 * N_resonators``.
    plane : str or sequence of str
        ``"longitudinal"`` or ``"transverse"``, for all columns or one per
        column. A transverse impedance is ``1j`` times the transform of its
        wake; this factor is removed before fitting.

    Notes
    -----
    Each column is divided by its peak ``|Z|`` before fitting, so all
    impedances count equally whatever their units; ``fit.rms_errors`` are
    therefore relative to the peaks. All other results are in impedance
    units.

    Examples
    --------
    >>> vf = VectorFitting(f, np.column_stack([Zl, Zt]), N_resonators=3,
    ...                    plane=["longitudinal", "transverse"])
    >>> fit = vf.run_vector_fitting()
    >>> parameters, mismatch = vf.get_resonator_parameters()
    >>> vf.get_impedance(f_new), vf.get_wake(t)
    """

    def __init__(self, x_data, y_data, N_resonators=None, plane="longitudinal"):
        self.x_data = self.frequency_data = np.asarray(x_data, dtype=float)
        self.y_data = self.impedance_data = np.asarray(y_data, dtype=complex)
        self.N_resonators = N_resonators

        n_columns = 1 if self.impedance_data.ndim == 1 else self.impedance_data.shape[1]
        self.planes = [plane] * n_columns if isinstance(plane, str) else list(plane)
        if len(self.planes) != n_columns or not set(self.planes) <= {
            "longitudinal",
            "transverse",
        }:
            raise ValueError(
                "plane must be 'longitudinal' or 'transverse', or one of "
                "them per column of y_data."
            )
        factor = np.array([1.0 if p == "longitudinal" else 1j for p in self.planes])
        self.plane_factor = factor if self.impedance_data.ndim == 2 else factor[0]
        self.scale = np.abs(self.impedance_data).max(axis=0)
        self.fit = None
        self.errors = None

    def run_vector_fitting(
        self, n_poles=None, poles=None, spacing="linear", verbose=True, **options
    ):
        """Fit with a fixed number of poles.

        Parameters
        ----------
        n_poles : int, optional
            Number of generated starting poles; default ``2 * N_resonators``.
        poles : array_like, optional
            Own starting poles [rad/s] instead of generated ones.
        spacing : {"linear", "log"}
            Spacing of generated starting poles.
        **options
            Passed to :func:`~iddefix.vectorFitting.core.vector_fit`:
            ``n_iterations``, ``weights``, ``enforce_stability``, and
            ``direct_term`` / ``proportional_term`` (one bool, or one per
            impedance column).

        Returns
        -------
        VectorFitResult
            The pole-residue fit, also stored in ``fit``.
        """
        if poles is None:
            if n_poles is None:
                if self.N_resonators is None:
                    raise ValueError("Give poles, n_poles or N_resonators.")
                n_poles = 2 * self.N_resonators
            poles = starting_poles(self.frequency_data, n_poles, spacing)
        fit = vector_fit(self.frequency_data, self._normalized_data(), poles, **options)
        return self._store(fit, verbose)

    def run_iterative_vector_fitting(
        self, max_poles, error_limit, verbose=True, **options
    ):
        """Add poles until the error is below ``error_limit``; see
        :func:`iddefix.vectorFitting.routines.iterative_vector_fit` for
        ``options``. Errors per pole count are kept in ``errors``."""
        fit, self.errors = iterative_vector_fit(
            self.frequency_data,
            self._normalized_data(),
            max_poles,
            error_limit,
            verbose=verbose,
            **options,
        )
        return self._store(fit, verbose)

    def _normalized_data(self):
        """Transform of a real wake, scaled to unit peak per column."""
        return self.impedance_data / (self.plane_factor * self.scale)

    def _store(self, fit, verbose):
        """Undo the normalization and keep the fit."""
        column_scale = self.scale[:, None] if np.ndim(self.scale) else self.scale
        fit.residues = fit.residues * column_scale
        fit.direct_term = fit.direct_term * self.scale
        fit.proportional_term = fit.proportional_term * self.scale
        fit.fitted_response = fit.fitted_response * self.plane_factor * self.scale
        self.fit = fit
        if verbose:
            print(
                f"{fit.poles.size} poles, relative rms error {fit.rms_errors[-1]:.2e}"
            )
        return fit

    def get_impedance(self, frequency_data=None):
        """Impedance(s) of the full rational model [Ohm or Ohm/m]."""
        if frequency_data is None:
            frequency_data = self.frequency_data
        fit = self.fit
        return self.plane_factor * evaluate(
            frequency_data,
            fit.poles,
            fit.residues,
            fit.direct_term,
            fit.proportional_term,
        )

    def get_wake(self, time_data):
        """Wake function(s) [V/C or V/C/m] of the poles; the direct and
        proportional terms (delta functions at t = 0) are not included."""
        return evaluate_time(time_data, self.fit.poles, self.fit.residues)

    def get_resonator_parameters(
        self, response_index=None, display=True, to_markdown=False
    ):
        """Resonator equivalent of the stable complex pole pairs.

        ``Q`` and ``fr`` follow from the shared poles; ``Rs`` and the
        residue mismatch (near zero for a pure resonator) differ per
        impedance. Real poles and polynomial terms have no resonator
        equivalent and are left out.

        Parameters
        ----------
        response_index : int, optional
            Impedance column to convert; all columns when omitted.
        display : bool
            Print a table per impedance.
        to_markdown : bool
            Print the tables as Markdown.

        Returns
        -------
        parameters, mismatch
            Flat ``(Rs, Q, fr)`` and the mismatch per resonator for one
            impedance; one row per impedance otherwise.
        """
        residues = np.atleast_2d(self.fit.residues)
        indices = (
            range(len(self.planes)) if response_index is None else [response_index]
        )
        parameters, mismatch = [], []
        for index in indices:
            rows, row_mismatch = poles_to_resonators(
                self.fit.poles, residues[index], self.planes[index]
            )
            parameters.append(rows.ravel())
            mismatch.append(row_mismatch)
            if display:
                print(f"\nImpedance {index} ({self.planes[index]})")
                display_resonator_table(
                    [(f"{Rs:.6g}", f"{Q:.6g}", f"{fr:.3e}") for Rs, Q, fr in rows],
                    to_markdown=to_markdown,
                )
                print(
                    "Residue mismatch: "
                    + ", ".join(f"{value:.1e}" for value in row_mismatch)
                )
        if display and self.fit.poles.size > 2 * len(rows):
            print(
                f"{self.fit.poles.size - 2 * len(rows)} real or unstable poles "
                "are not shown."
            )
        if len(parameters) == 1:
            return parameters[0], mismatch[0]
        return np.array(parameters), np.array(mismatch)
