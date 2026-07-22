"""
Evaluation diagnostics for the HJB PINN (not used in the training loss).
 
Two families of tool, combined here:
  * rollout_cost -- realized cost E[int l dt] over noisy rollouts of the true
    nonlinear stochastic plant, under a given feedback law. This is the headline
    performance metric; final-state distance is deliberately NOT used, since it
    rewards a do-nothing controller.
  * hessian_l2 / hessian_profile -- horizon-aware error of the learned Hessian
    against 2*P(tau). Evaluated across the whole horizon, not at t=0 alone:
    P12(tau) changes sign twice, so a single-time score is unrepresentative.
"""

import pickle
import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .vanderpol import _true_drift, _diffusion_vector
from .model import apply

def rollout_cost(p, u_fn, x0, sigma, n_paths=150, seed=0):
    """EM rollout of the TRUE plant, accumulating realized cost E[int l dt]."""
    dt = p.dt_ref
    n_steps = int(p.t_end / dt)
    t_grid = jnp.arange(n_steps + 1) * dt

    def path(key):
        noise = jax.random.normal(key, (n_steps, 2))

        def step(c, inp):
            x, cost = c
            t_i, nz = inp
            u = jnp.clip(u_fn(x[0], x[1], t_i), -60., 60.)
            z1 = x[0] - p.x1_target
            l = p.q1 * z1 ** 2 + p.q2 * x[1] ** 2 + 2 * p.q12 * z1 * x[1] + p.r * u ** 2
            d1, d2 = _true_drift(x[0], x[1], u, p.mu)
            xn = x + jnp.array([d1, d2]) * dt + _diffusion_vector(sigma) * jnp.sqrt(dt) * nz

            return (xn, cost + l * dt), xn

        (xf, cost), _ = jax.lax.scan(step, (x0, 0.0), (t_grid[:-1], noise))

        return cost, xf

    costs, finals = jax.vmap(path)(jax.random.split(jax.random.PRNGKey(seed), n_paths))

    return float(jnp.mean(costs)), np.array(jnp.mean(finals, axis=0))

def make_controllers(p, model_path, grid_path):
    d = pickle.load(open(model_path, 'rb'))
    af = lambda q, x: apply(q, x, d['activation'])
    u_pinn = lambda x1, x2, t: p.u_star(d['params'], af, x1, x2, t)
    u_lqr = lambda x1, x2, t: p.u_linear(x1, x2, t)
    u_zero = lambda x1, x2, t: 0.0
    sol = pickle.load(open(grid_path, 'rb'))['sol']
    V4 = RegularGridInterpolator((sol['x1'], sol['x2'], sol['taus']), 
                                 np.transpose(sol['saves'], (1,2,0)),
                                 bounds_error=False, fill_value=None)
    h = 2 * sol['dx2']

    return u_pinn, u_lqr, u_zero, V4, h

def hessian_profile(problem, params, apply_fn, n_t=41):
    ts = np.linspace(problem.t_start, problem.t_end, n_t)
    v = lambda z: problem.value(params, apply_fn, z)
    H = np.array(jax.vmap(lambda t: jax.hessian(v)(jnp.array([problem.x1_target, 0.0, t])))(jnp.asarray(ts)))
    P = np.array([[float(x) for x in problem.P_of_t(t)[:3]] for t in ts])    # P11,P12,P22
    got = np.stack([H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]], axis=1)
    tgt = 2.0 * P

    return ts, got, tgt

def hessian_l2(problem, params, apply_fn, n_t=41):
    """Relative L2 error per entry over the horizon, plus the legacy t=0 score."""
    _, got, tgt = hessian_profile(problem, params, apply_fn, n_t)
    l2 = np.linalg.norm(got - tgt, axis=0) / np.maximum(np.linalg.norm(tgt, axis=0), 1e-12)
    t0 = np.abs(got[0] - tgt[0]) / np.maximum(np.abs(tgt[0]), 1e-12)

    return 100 * l2, 100 * t0