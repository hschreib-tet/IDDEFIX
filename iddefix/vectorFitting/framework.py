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

    The constructor takes the data and the model assumptions; the
    ``run_*`` methods take the fitting settings. Model assumptions are
    stored as attributes and can be changed before the next run.

    Parameters
    ----------
    x_data : array_like
        Frequencies [Hz].
    y_data : array_like
        Complex impedance(s) [Ohm or Ohm/m], shape ``(frequencies,)`` or
        ``(frequencies, impedances)``, convention of
        :mod:`iddefix.resonatorFormulas`.
    plane : str or sequence of str
        ``"longitudinal"`` or ``"transverse"``, for all impedances or one
        per impedance. A transverse impedance is ``1j`` times the transform
        of its wake; this factor is removed before fitting.
    direct_term : bool or sequence of bool
        Include a constant term ``d``, for all impedances or one switch per
        impedance. In the transverse plane it gives ``Z = 1j * d``.
    proportional_term : bool or sequence of bool
        Include a term ``e * s`` (``s = 2j pi f``), as ``direct_term``. In
        the transverse plane it gives ``Z = -2 pi f * e``.
    enforce_stability : bool
        Keep all poles in the left half-plane (decaying wakes).
    N_resonators : int, optional
        Only sets the default number of poles, ``2 * N_resonators``.

    Notes
    -----
    Each impedance is divided by its peak ``|Z|`` before fitting, so all
    count equally whatever their units; ``fit.rms_errors`` are therefore
    relative to the peaks. All other results are in impedance units.

    Examples
    --------
    >>> vf = VectorFitting(f, np.column_stack([Zl, Zt]),
    ...                    plane=["longitudinal", "transverse"],
    ...                    direct_term=[True, False])
    >>> fit = vf.run_vector_fitting(n_poles=6)
    >>> fit = vf.run_iterative_vector_fitting(max_poles=30, error_limit=1e-3)
    >>> parameters, mismatch = vf.get_resonator_parameters()
    >>> vf.get_impedance(f_new), vf.get_wake(t)
    """

    def __init__(
        self,
        x_data,
        y_data,
        plane="longitudinal",
        direct_term=True,
        proportional_term=False,
        enforce_stability=True,
        N_resonators=None,
    ):
        self.x_data = self.frequency_data = np.asarray(x_data, dtype=float)
        self.y_data = self.impedance_data = np.asarray(y_data, dtype=complex)
        self.direct_term = direct_term
        self.proportional_term = proportional_term
        self.enforce_stability = enforce_stability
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
        self,
        n_poles=None,
        poles=None,
        n_iterations=10,
        weights=None,
        spacing="linear",
        verbose=True,
    ):
        """Fit with a fixed number of poles.

        Parameters
        ----------
        n_poles : int, optional
            Number of generated starting poles; default ``2 * N_resonators``.
        poles : array_like, optional
            Own starting poles [rad/s] instead of generated ones.
        n_iterations : int
            Number of pole relocations.
        weights : array_like, optional
            Fitting weights, shape ``(frequencies,)`` or like ``y_data``.
        spacing : {"linear", "log"}
            Spacing of generated starting poles.
        verbose : bool
            Print the number of poles and the final error.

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
        fit = vector_fit(
            self.frequency_data,
            self._normalized_data(),
            poles,
            n_iterations=n_iterations,
            weights=weights,
            **self._model(),
        )
        return self._store(fit, verbose)

    def run_iterative_vector_fitting(
        self,
        max_poles,
        error_limit,
        min_poles=2,
        pole_step=2,
        initial_poles=(),
        n_iterations=10,
        error_kind="global",
        error_floor=1e-3,
        weight_exponent=0.0,
        weight_floor=1e-3,
        spacing="linear",
        verbose=True,
    ):
        """Add poles until the error is below ``error_limit``.

        Parameters
        ----------
        max_poles : int
            Largest number of poles to try.
        error_limit : float
            Stop at the first fit with an error below this value.
        min_poles, pole_step : int
            First number of poles and increment.
        initial_poles : array_like
            Poles [rad/s] (full conjugate pairs) included in every start.
        n_iterations : int
            Number of pole relocations per fit.
        error_kind : {"global", "local"}
            ``|fit - Z| / max|Z|`` or ``|fit - Z| / max(|Z|, error_floor *
            max|Z|)``, largest value over all samples and impedances.
        error_floor : float
            Relative floor of the local error.
        weight_exponent, weight_floor : float
            Weights ``max(|Z| / max|Z|, weight_floor) ** -weight_exponent``;
            ``weight_exponent > 0`` emphasizes small values.
        spacing : {"linear", "log"}
            Spacing of generated starting poles.
        verbose : bool
            Print the error for each number of poles.

        Returns
        -------
        VectorFitResult
            The selected fit, also stored in ``fit``. The errors per number
            of poles are kept in ``errors``.
        """
        fit, self.errors = iterative_vector_fit(
            self.frequency_data,
            self._normalized_data(),
            max_poles,
            error_limit,
            min_poles=min_poles,
            pole_step=pole_step,
            initial_poles=initial_poles,
            error_kind=error_kind,
            error_floor=error_floor,
            weight_exponent=weight_exponent,
            weight_floor=weight_floor,
            spacing=spacing,
            verbose=verbose,
            n_iterations=n_iterations,
            **self._model(),
        )
        return self._store(fit, verbose)

    def _model(self):
        """Model assumptions as keyword arguments of the core fit."""
        return dict(
            direct_term=self.direct_term,
            proportional_term=self.proportional_term,
            enforce_stability=self.enforce_stability,
        )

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
                if len(self.planes) > 1:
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
