"""The flat model: one shared A/W/h/C/D, no p_vector (used by `mtl.flat.joint` and `mtl.indiv`)."""

from mtl.flat.mar import mar_units, regularization_loss
from mtl.flat.plrnn import PLRNN, FlatPLRNN

__all__ = ["PLRNN", "FlatPLRNN", "mar_units", "regularization_loss"]
