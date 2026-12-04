"""RGR-RB: a robust and interpretable hybrid estimator for used-car price prediction."""
from .estimator import Design, RGR, RGRRB, huber_loss, lgb_params
from .data import load, NAMES

__all__ = ["Design", "RGR", "RGRRB", "huber_loss", "lgb_params", "load", "NAMES"]
__version__ = "1.0.0"
