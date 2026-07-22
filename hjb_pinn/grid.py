"""
Classical grid-based HJB solver: monotone upwind FD, backward time-marching.
 
This is the reference for the VALUE FUNCTION (the ground truth the PINN is
measured against, and the source of the characteristic anchors in curriculum.py
and curriculum2.py). Note: the interpolated grid gradient is a reliable *value*
reference but an UNRELIABLE live feedback *controller* in closed-loop rollout --
near tau = 0 the finite-difference gradient degenerates and produces spurious
control, giving nonsensical realized costs. Use the grid for V and for offline
optimal-control targets; do not use it as a rollout controller for cost
comparison. Realized-cost baselines in the stress battery use LQR, not the grid.
"""

import jax
import jax.numpy as jnp
import numpy as np


def solve_grid_hjb(mu=10.0, sigma=0.15, q1=1.0, q2=0.1, q12=0.0, r=0.5, 
                   x1_target=0.0, t_end=10.0, 
                   x1_bounds=(-1.5, 1.5), x2_bounds=(-3.5, 3.5), 
                   n1=241, n2=321, dtau=4e-4, n_save=51):
    x1 = jnp.linspace(*x1_bounds, n1)
    x2 = jnp.linspace(*x2_bounds, n2)
    dx1 = float(x1[1] - x1[0])
    dx2 = float(x2[1] - x2[0])
    X1, X2 = jnp.meshgrid(x1, x2, indexing='ij')
    n_steps = int(round(t_end / dtau))

    def deriv_fwd_bwd(V, axis, dx):
        if axis == 0:
            d_int = (V[1:, :] - V[:-1, :]) / dx
            fwd = jnp.concatenate([d_int, d_int[-1:, :]], axis=0)
            bwd = jnp.concatenate([d_int[:1, :], d_int], axis=0)
        else:
            d_int = (V[:, 1:] - V[:, :-1]) / dx
            fwd = jnp.concatenate([d_int, d_int[:, -1:]], axis=1)
            bwd = jnp.concatenate([d_int[:, :1], d_int], axis=1)

        return fwd, bwd

    @jax.jit
    def step(V, _):
        # central dV/dx2 for the control (solution is smooth: sigma>0 in x2)
        Vx2_c = jnp.zeros_like(V)
        Vx2_c = Vx2_c.at[:, 1:-1].set((V[:, 2:] - V[:, :-2]) / (2 * dx2))
        Vx2_c = Vx2_c.at[:, 0].set((V[:, 1] - V[:, 0]) / dx2)
        Vx2_c = Vx2_c.at[:, -1].set((V[:, -1] - V[:, -2]) / dx2)

        u = -Vx2_c / (2.0 * r)
        f1 = X2
        f2 = mu * (1.0 - X1 ** 2) * X2 - X1 + u

        # MONOTONE UPWIND: dV/dtau = f.grad(V)+... -> info travels against f
        f1_fwd, f1_bwd = deriv_fwd_bwd(V, 0, dx1)
        f2_fwd, f2_bwd = deriv_fwd_bwd(V, 1, dx2)
        Vx1 = jnp.where(f1 > 0, f1_fwd, f1_bwd)
        Vx2 = jnp.where(f2 > 0, f2_fwd, f2_bwd)

        # central second difference for diffusion
        Vx2x2 = jnp.zeros_like(V)
        Vx2x2 = Vx2x2.at[:, 1:-1].set((V[:, 2:] - 2 * V[:, 1:-1] + V[:, :-2]) / dx2 ** 2)

        z1 = X1 - x1_target
        l = q1 * z1 ** 2 + q2 * X2 ** 2 + 2 * q12 * z1 * X2 + r * u ** 2
        rhs = f1 * Vx1 + f2 * Vx2 + 0.5 * sigma ** 2 * Vx2x2 + l

        return V + dtau * rhs, None

    V = jnp.zeros((n1, n2))

    save_every = max(1, n_steps // (n_save - 1))
    saves, taus = [np.array(V)], [0.0]
    for k in range(n_steps):
        V, _ = step(V, None)
        if (k + 1) % save_every == 0:
            saves.append(np.array(V))
            taus.append((k + 1) * dtau)

    return {'x1': np.array(x1), 'x2': np.array(x2), 'V': np.array(V), 
            'saves': np.array(saves), 'taus': np.array(taus), 
            'dx1': dx1, 'dx2': dx2, 'n_steps': n_steps}