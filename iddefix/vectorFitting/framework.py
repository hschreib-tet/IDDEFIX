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
    """Fit a longitudinal or transverse impedance with vector fitting.

    The full rational model (``fit.poles``, ``fit.residues``, polynomial
    terms) is used by :meth:`get_impedance` and :meth:`get_wake`. Stable
    complex pole pairs are also converted to resonators in
    ``vectorFittingParameters`` (flat ``(Rs, Q, fr)``, usable as
    ``parameterEstimates`` of :class:`iddefix.EvolutionaryAlgorithm`).

    Parameters
    ----------
    x_data : array_like
        Frequencies [Hz].
    y_data : array_like
        Complex impedance [Ohm or Ohm/m], convention of
        :mod:`iddefix.resonatorFormulas`.
    N_resonators : int, optional
        Default number of poles is ``2 * N_resonators``.
    plane : {"longitudinal", "transverse"}
        A transverse impedance is ``1j`` times the transform of its wake;
        this factor is removed before fitting.

    Examples
    --------
    >>> vf = VectorFitting(f, Z, N_resonators=3, plane="transverse")
    >>> vf.run_vector_fitting()
    >>> vf.get_impedance(f_new), vf.get_wake(t)
    """

    def __init__(self, x_data, y_data, N_resonators=None, plane="longitudinal"):
        if plane not in ("longitudinal", "transverse"):
            raise ValueError("plane must be 'longitudinal' or 'transverse'.")
        self.x_data = self.frequency_data = np.asarray(x_data, dtype=float)
        self.y_data = self.impedance_data = np.asarray(y_data, dtype=complex)
        self.N_resonators = N_resonators
        self.plane = plane
        self.plane_factor = 1.0 if plane == "longitudinal" else 1j
        self.fit = None
        self.errors = None
        self.vectorFittingParameters = None
        self.residue_mismatch = None

    def run_vector_fitting(
        self,
        n_poles=None,
        n_iterations=10,
        weights=None,
        direct_term=True,
        proportional_term=False,
        spacing="linear",
        verbose=True,
    ):
        """Fit with a fixed number of poles (default ``2 * N_resonators``)
        and return ``vectorFittingParameters``."""
        if n_poles is None:
            if self.N_resonators is None:
                raise ValueError("Give n_poles or N_resonators.")
            n_poles = 2 * self.N_resonators
        fit = vector_fit(
            self.frequency_data,
            self.impedance_data / self.plane_factor,
            starting_poles(self.frequency_data, n_poles, spacing),
            n_iterations=n_iterations,
            weights=weights,
            direct_term=direct_term,
            proportional_term=proportional_term,
        )
        return self._store(fit, verbose)

    def run_iterative_vector_fitting(
        self, max_poles, error_limit, verbose=True, **options
    ):
        """Add poles until the error is below ``error_limit``; see
        :func:`iddefix.vectorFitting.routines.iterative_vector_fit` for
        ``options``. Errors per pole count are kept in ``errors``."""
        fit, self.errors = iterative_vector_fit(
            self.frequency_data,
            self.impedance_data / self.plane_factor,
            max_poles,
            error_limit,
            verbose=verbose,
            **options,
        )
        return self._store(fit, verbose)

    def _store(self, fit, verbose):
        self.fit = fit
        parameters, self.residue_mismatch = poles_to_resonators(
            fit.poles, fit.residues, self.plane
        )
        self.vectorFittingParameters = parameters.ravel()
        self.N_resonators = len(parameters)
        if verbose:
            self.display_resonator_parameters()
        return self.vectorFittingParameters

    def get_impedance(self, frequency_data=None):
        """Impedance of the full rational model [Ohm or Ohm/m]."""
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
        """Wake function [V/C or V/C/m] of the poles; the direct and
        proportional terms (delta functions at t = 0) are not included."""
        return evaluate_time(time_data, self.fit.poles, self.fit.residues)

    def display_resonator_parameters(self, to_markdown=False):
        """Table of the resonator equivalent and the residue mismatch."""
        parameters = self.vectorFittingParameters.reshape(-1, 3)
        rows = [
            (format(Rs, ".6g"), format(Q, ".6g"), format(fr, ".3e"))
            for Rs, Q, fr in parameters
        ]
        display_resonator_table(rows, to_markdown=to_markdown)
        n_other = self.fit.poles.size - 2 * len(parameters)
        print(
            "Residue mismatch per resonator: "
            + ", ".join(f"{m:.1e}" for m in self.residue_mismatch)
        )
        if n_other:
            print(f"{n_other} real or unstable poles are not shown.")
