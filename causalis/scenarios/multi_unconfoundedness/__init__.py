"""Compatibility namespace for one-hot IRM and its refutation utilities.

The exports use the shared implementations in
``causalis.scenarios.unconfoundedness``. ``MultiTreatmentIRM`` retains the
legacy estimator interface. The shared ``IRM`` accepts scalar binary and
one-hot treatments.
"""

from . import refutation, dgp, model
from .model import MultiTreatmentIRM

__all__ = ["refutation", "dgp", "model", "MultiTreatmentIRM"]
