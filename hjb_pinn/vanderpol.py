import jax.numpy as jnp


def _true_drift(x1, x2, u, mu):
    """
    True (deterministic) Van der Pol drift, given the current state and
    control input.
 
    dx1/dt = x2
    dx2/dt = mu*(1 - x1^2)*x2 - x1 + u
 
    Returns (dx1, dx2).
 
    Plant only -- u is passed in externally (from a fixed feedback law
    in earlier problem formulations; from the HJB-derived optimal control
    u* = -1/(2r) * dV/dx2 in hjb_control.py). This function itself has no
    notion of where u comes from.
    """

    dx1 = x2
    dx2 = mu * (1.0 - x1 ** 2) * x2 - x1 + u

    return dx1, dx2

def _diffusion_vector(sigma):
    """
    True diffusion coefficient, as a (2,) vector applied componentwise to
    dW_t. Noise enters the velocity equation only -- x1 (position) has no
    direct diffusion term.
 
    Returns jnp.array([0.0, sigma]).
    """

    return jnp.array([0.0, sigma])