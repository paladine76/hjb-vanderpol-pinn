import jax
import jax.numpy as jnp


_activations = {
    'sigmoid': jax.nn.sigmoid,
    'tanh': jax.nn.tanh,
    'relu': jax.nn.relu
}

def init_params(
        input_dim: int,
        hidden: tuple = (128, 64),
        output_dim: int = 1,
        activation: str = 'tanh',
        key: jax.Array = None
):
    """
    Plain MLP: (x1, x2, t) -> log p_theta(x1, x2, t).
 
    output_dim=1 -- a single scalar, the log-density. Density itself is
    recovered as p_theta = exp(output), which is:
        - always positive by construction, without a special output
          activation (softplus on raw density instead would have a
          vanishing-gradient problem exactly where this system spends
          most of its state space -- near-zero density off the limit
          cycle)
        - well-scaled across the many orders of magnitude a peaked,
          limit-cycle density plausibly spans, same reason score-based /
          normalizing-flow models train in log-density space
     
    Returns a dict: {'Ws': [...], 'bs': [...]} and the activation name,
    matching the (params, activation) convention used elsewhere.
    """

    if key is None:
        key = jax.random.PRNGKey(0)

    layer_sizes = [input_dim] + list(hidden) + [output_dim]
    Ws, bs = [], []

    for i in range(len(layer_sizes) - 1):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        limit = jnp.sqrt(6.0 / (fan_in + fan_out))   # Glorot uniform init

        key, subkey = jax.random.split(key)
        Ws.append(jax.random.uniform(subkey, (fan_in, fan_out), minval=-limit, maxval=limit))
        bs.append(jnp.zeros(fan_out))

    return {'Ws': Ws, 'bs': bs}, activation

def apply(params: dict, x, activation: str = 'tanh'):
    """
    Forward pass: (x1, x2, t) -> log p_theta, shape (batch, 1).
 
    x shape: (batch, input_dim) or (input_dim,) for a single point.
    No output activation -- log-density is unbounded (very negative in
    near-zero-density regions), so the final layer is left as a raw
    affine combination, same convention as hh_pinn's V output.
    """

    act = _activations[activation]
    h = x

    for W, b in zip(params['Ws'][:-1], params['bs'][:-1]):
        h = act(h @ W + b)

    return h @ params['Ws'][-1] + params['bs'][-1]