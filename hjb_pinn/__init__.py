"""
hjb_pinn -- Hamilton-Jacobi-Bellman PINN for stochastic Van der Pol control.
 
Public API mirrors the sibling hodgkin-huxley-pinn package. The HJB residual
does not select a unique solution; HJBControlProblem supplies the correct
information wherever the residual is non-unique, via a hyperbolic equilibrium
anchor, explicit Hessian cross-term rows, and characteristic anchoring along the
grid-optimal trajectories. See HJBControlProblem's docstring and docs/.
"""

from .base import DEProblem
from .model import init_params, apply
from .trainer import Trainer
from .vanderpol import _true_drift, _diffusion_vector
from .hjb_control import HJBControlProblem, final_config
from .grid import solve_grid_hjb
from .diagnostics import rollout_cost, hessian_l2, hessian_profile


__all__ = [
    "DEProblem",
    "HJBControlProblem",
    "final_config",
    "init_params",
    "apply",
    "Trainer",
    "solve_grid_hjb",
    "rollout_cost",
    "hessian_l2",
    "hessian_profile"
]