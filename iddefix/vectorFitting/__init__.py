"""Frequency-domain vector fitting.

- ``core``: the generic :func:`vector_fit`.
- ``routines``: starting poles, weights, errors, order search, model
  evaluation and the resonator equivalent.
- ``framework``: :class:`VectorFitting`, the IDDEFIX impedance wrapper.
"""

from . import core, framework, routines
from .core import VectorFitResult, vector_fit
from .framework import VectorFitting
from .routines import iterative_vector_fit
