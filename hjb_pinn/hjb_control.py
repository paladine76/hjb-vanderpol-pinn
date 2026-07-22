import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
import pickle

from .base import DEProblem
from .vanderpol import _true_drift, _diffusion_vector


def _value(params, apply_fn, pt, t_end):
    """
    Network value function at a single point pt = [x1, x2, t], with the terminal
    condition enforced structurally: V = (t_end - t) * raw_NN, so V(x, t_end) = 0
    exactly for any network output. Every derivative used anywhere in this module
    is taken of THIS function, never of the raw network output.
 
    Returns a scalar.
    """
    raw = apply_fn(params, pt.reshape(1, 3)).squeeze()

    return (t_end - pt[2]) * raw

def _linear_system(mu, x1_target, q1, q2, q12, r):
    """
    (A, B, Q, R) of the plant linearised about (x1_target, 0), with the cost
    matrices of the running cost l(x,u) = z^T Q z + r*u^2.
 
    A is unstable at the target for mu > 0: its eigenvalues are the roots of
    lambda^2 - mu*(1-x1_target^2)*lambda + 1.
    """
    A = np.array([[0.0, 1.0],
                  [-1.0, mu * (1.0 - x1_target ** 2)]])
    B = np.array([[0.0], [1.0]])
    Q = np.array([[q1, q12], [q12, q2]])
    R = np.array([[r]])

    return A, B, Q, R

def _riccati_tables(A, B, Q, R, sigma, horizon, n_points):
    """
    Integrate the differential Riccati equation backward from P(t_end) = 0 and
    accumulate the diffusion-trace term, tabulated against tau = t_end - t.
 
        dP/dtau = A^T P + P A - P B R^-1 B^T P + Q,   P(tau=0) = 0
        s(tau)  = int_0^tau tr(sigma sigma^T P) dtau' = sigma^2 int_0^tau P22
 
    The DIFFERENTIAL (not algebraic) solution is required: the algebraic one is
    the tau -> infinity limit and violates the terminal condition near t_end,
    where the true P decays to zero. The s(tau) term is what makes this the
    solution of the STOCHASTIC problem; omitting it biases V by a time-dependent
    offset.
 
    Returns (taus, Ps, s) as numpy arrays of shape (n,), (n,2,2), (n,).
    """
    Rinv = np.linalg.inv(R)

    def rhs(_tau, p):
        # _tau is required by solve_ivp's f(t, y) signature but unused: A, B, Q, R
        # are constant, so the Riccati equation is autonomous in tau. It would be
        # used only for a time-varying plant or cost.
        P = p.reshape(2, 2)

        return (A.T @ P + P @ A - P @ B @ Rinv @ B.T @ P + Q).reshape(-1)
    
    sol = solve_ivp(rhs, [0.0, horizon], np.zeros(4), dense_output=True, rtol=1e-10, atol=1e-12)

    taus = np.linspace(0.0, horizon, n_points)
    Ps = np.array([sol.sol(tau).reshape(2, 2) for tau in taus])
    integrand = sigma ** 2 * Ps[:, 1, 1]
    s = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(taus))])

    return taus, Ps, s

def _interp_P(tau, tau_grid, P11, P12, P22, s):
    """(P11, P12, P22, s) of the linearised problem at backward time tau."""

    return (
        jnp.interp(tau, tau_grid, P11),
        jnp.interp(tau, tau_grid, P12),
        jnp.interp(tau, tau_grid, P22),
        jnp.interp(tau, tau_grid, s)
    )

def _V_linear(z1, x2, p11, p12, p22, s):
    """Exact value function of the linearised stochastic problem, V = z^T P z + s."""

    return p11 * z1 ** 2 + 2.0 * p12 * z1 * x2 + p22 * x2 ** 2 + s

def _grad_V_linear(z1, x2, p11, p12, p22):
    """Exact (dV/dx1, dV/dx2) of the linearised stochastic problem."""

    return jnp.array([2.0 * p11 * z1 + 2.0 * p12 * x2, 
                      2.0 * p12 * z1 + 2.0 * p22 * x2])

def _em_ensemble(u_fn, x0, t_grid, mu, sigma, n_paths, key):
    """
    Closed-loop Euler-Maruyama ensemble of the TRUE nonlinear plant under an
    arbitrary control law u_fn(x1, x2, t).
 
    Shared by both validation paths -- the network-independent LQR baseline and
    the trained-controller rollout -- which differ only in u_fn.
 
    Returns jnp.ndarray of shape (n_paths, n_steps+1, 2).
    """
    dt = t_grid[1] - t_grid[0]
    n_steps = t_grid.shape[0] - 1

    def _path(path_key):
        noise = jax.random.normal(path_key, (n_steps, 2))

        def step(x, inputs):
            t_i, noise_i = inputs
            u = u_fn(x[0], x[1], t_i)
            dx1, dx2 = _true_drift(x[0], x[1], u, mu)
            x_next = (x + jnp.array([dx1, dx2]) * dt + _diffusion_vector(sigma) * jnp.sqrt(dt) * noise_i)

            return x_next, x_next
        
        _, xs = jax.lax.scan(step, x0, (t_grid[:-1], noise))

        return jnp.concatenate([x0.reshape(1, 2), xs], axis=0)
    
    return jax.vmap(_path)(jax.random.split(key, n_paths))

def _mixture_sample(key, n, lb, ub, tube_x, tube_t, x_eq, w_uniform, w_tube, tube_sigma, eq_sigma):
    """
    Trajectory-biased collocation sampling.
 
    Uniform sampling over the collocation box wastes almost all of its points on
    regions the optimal trajectory never enters -- the value function is steepest
    and the control most delicate in a narrow tube around the optimal path, and
    that is where residual accuracy actually determines controller quality. This
    is the direct analogue of the Hodgkin-Huxley project's spike-biased sampling.
 
    Three-component mixture:
      w_uniform  over the full box     -- far-field coverage, keeps the residual
                                          honest away from the trajectory
      w_tube     around the LQR ensemble -- the transient region that determines
                                          the control
      remainder  around the equilibrium  -- where the solution must be sharpest
 
    Returns (n, 3) points clipped to the domain box.
    """
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    n_u = jnp.round(n * w_uniform).astype(int)
    n_tb = jnp.round(n * w_tube).astype(int)
    pts_u = jax.random.uniform(k1, (n, 3), minval=lb, maxval=ub)

    j = jax.random.randint(k2, (n,), 0, tube_x.shape[0])
    pts_tb = jnp.concatenate([
        tube_x[j] + tube_sigma * jax.random.normal(k3, (n, 2)),
        tube_t[j].reshape(-1, 1)
    ], axis=1)

    pts_eq = jnp.concatenate([
        x_eq + eq_sigma * jax.random.normal(k4, (n, 2)),
        jax.random.uniform(k5, (n, 1), minval=lb[2], maxval=ub[2])
    ], axis=1)

    idx = jnp.arange(n)
    pts = jnp.where((idx < n_u)[:, None], pts_u,
                    jnp.where((idx < n_u + n_tb)[:, None], pts_tb, pts_eq))
    
    return jnp.clip(pts, lb, ub)

def _ensemble_stats(t_grid, ensemble):
    """Package an EM ensemble into the {t_grid, mean, std, ensemble} convention."""

    return {'t_grid': t_grid, 'mean': jnp.mean(ensemble, axis=0), 
            'std': jnp.std(ensemble, axis=0), 'ensemble': ensemble}

def _sample_hyperbolic(mu, P12, P22, n, eps, x1_cap, x2_cap, t_start, t_end, x1_target, seed):
    """
    Rejection-sample the anchor cloud from the analytic validity region
 
        |L[V_lin]| = |2*mu*(P12*x1^3*x2 + P22*x1^2*x2^2)| < eps
 
    of the linearised solution under the true nonlinear operator. This region is
    HYPERBOLIC in (x1, x2) -- wide in x1 where |x2| is small and vice versa --
    which is the shape of the region where the equilibrium solution is actually
    accurate. A box anchor is a crude inner approximation of it: it excludes the
    x2 ~ 0 corridor where the trajectory starts (leaving a spurious control peak
    at the initial condition) while including corners where |L[V_lin]| is large.
    Sampling the region directly removes both defects and needs no grid.
    """
    rng = np.random.default_rng(seed)
    keep = []
    while len(keep) < n:
        x1 = rng.uniform(-x1_cap, x1_cap, 8192)
        x2 = rng.uniform(-x2_cap, x2_cap, 8192)
        L = np.abs(2.0 * mu * (P12 * x1 ** 3 * x2 + P22 * x1 ** 2 * x2 ** 2))
        ok = L < eps
        keep.extend(np.stack([x1[ok] + x1_target, x2[ok]], axis=1))

    xs = np.array(keep[:n])
    t = rng.uniform(t_start, t_end, n)

    return jnp.asarray(np.concatenate([xs, t.reshape(-1, 1)], axis=1))

def _grid_control_fn(gridfile, t_end, r):
    """
    Build a callable u_grid(x1, x2, t) from a saved grid HJB solution, used as
    the OPTIMAL-CONTROL SOURCE for characteristic anchoring. The grid gradient is
    a reliable value/control reference for building anchor targets; it is NOT a
    reliable live rollout controller (its finite-difference gradient degenerates
    near tau = 0), so it is used only offline here. See hjb_pinn/grid.py.
    """
    sol = pickle.load(open(gridfile, 'rb'))
    sol = sol.get('sol', sol)
    V4 = RegularGridInterpolator(
        (sol['x1'], sol['x2'], sol['taus']),
        np.transpose(sol['saves'], (1, 2, 0)),
        bounds_error=False, fill_value=None
    )
    hg = 2 * sol['dx2']

    def u_grid(x1, x2, t):
        tau = t_end - t
        up = V4([[x1, x2 + hg, tau]])[0]
        dn = V4([[x1, x2 - hg, tau]])[0]

        return float(-(up - dn) / (2 * hg) / (2 * r))

    def V_grid(x1, x2, t):
        return float(V4([[x1, x2, t_end - t]])[0])

    return u_grid, V_grid

def _characteristics(problem, ics, gridfile, n_per, early_frac, r):
    """
    Build characteristic anchor rows: value and control targets sampled along the
    grid-OPTIMAL trajectories (the characteristics of the HJB equation) emanating
    from a set of initial conditions.
 
    Along an optimal trajectory the value function propagates smoothly even where
    the linearisation -- and hence any local equilibrium anchor -- is invalid, and
    the grid-optimal control there supplies exactly the branch information the
    residual cannot determine on its own in the far field. Time sampling is
    densified early (early_frac of points in the first 20% of the horizon), where
    the control is largest and fastest-varying.
 
    Returns (pts, dVdx2_targets, V_targets) as jnp arrays.
    """
    p = problem
    u_grid, V_grid = _grid_control_fn(gridfile, p.t_end, r)
    dt = p.dt_ref
    n = int((p.t_end - p.t_start) / dt)
    n_early = n_per // 2 if early_frac >= 0.5 else int(round(early_frac * n_per))
    n_late = n_per - n_early
    idx = set(np.concatenate([
        np.linspace(0, int(0.2 * n) - 1, n_early),
        np.linspace(int(0.2 * n), n - 1, n_late)
    ]).astype(int))

    pts, dvdx2, vv = [], [], []
    for ic in ics:
        X = np.array(ic, float)
        for k in range(n):
            t = p.t_start + k * dt
            if k in idx:
                pts.append([X[0], X[1], t])
                dvdx2.append(-2.0 * r * u_grid(X[0], X[1], t))
                vv.append(V_grid(X[0], X[1], t))

            u = np.clip(u_grid(X[0], X[1], t), -60, 60)
            d1 = X[1]
            d2 = p.mu * (1 - X[0] ** 2) * X[1] - X[0] + u
            X = X + np.array([d1, d2]) * dt

    return (jnp.asarray(np.array(pts)), jnp.asarray(np.array(dvdx2)), jnp.asarray(np.array(vv)))


class HJBControlProblem(DEProblem):
    """
    Stochastic optimal control of the Van der Pol oscillator, solved via its
    Hamilton-Jacobi-Bellman (HJB) PDE.
 
    Plant (mildly-stiff, noise-driven, control-affine in x2):
        dx1 = x2 dt
        dx2 = [mu*(1-x1^2)*x2 - x1 + u] dt + sigma * dW_t
 
    Running cost, fully-coupled quadratic in the state:
        l(x,u) = q1*z1^2 + q2*x2^2 + 2*q12*z1*x2 + r*u^2,   z1 = x1 - x1_target
 
    HJB PDE for the value function V(x1,x2,t):
        -dV/dt = min_u [ f(x,u).grad(V) + (1/2)*sigma^2*d2V/dx2^2 + l(x,u) ]
 
    u enters affinely with unit coefficient and the control cost is quadratic,
    so the minimiser is closed-form and substituted directly into the residual:
        u*(x,t) = -1/(2r) * dV/dx2
 
    Terminal condition V(x,t_end) = 0 is enforced as a HARD structural
    constraint; see value() and the module-level _value().
 
    Network: (x1,x2,t) -> V_theta (model.py, output_dim=1).
 
    Solution selection
    ------------------
    The HJB residual alone does NOT determine V uniquely: the equation admits a
    large family of smooth solutions, of which only the stabilising one is the
    true value function. Residual-only training reliably converges to a spurious
    solution (observed: falling residual alongside a wrong-signed Hessian at the
    equilibrium, and a non-stabilising control).
 
    The selected solution must be pinned by supplying correct information
    wherever the residual is non-unique. Four ingredients do this, each covering
    a region the others cannot, and together they recover the true value function
    to within a few percent of a classical grid solver across a broad stress
    battery (see the research notes):
 
      1. Domain scoping. The collocation box must cover the region the optimal
         trajectory actually visits. V grows quadratically, so an over-wide box
         makes the mean-squared residual dominated by far-field points and
         effectively blind to the control-relevant region near the target.
 
      2. Equilibrium anchor over the analytic validity region. Near the target V
         is known exactly from the differential Riccati equation of the
         linearised plant. build_supervised() matches BOTH V and grad(V) to that
         solution -- matching values alone is insufficient, since the control
         depends only on grad(V). The anchor is placed over the HYPERBOLIC region
         where the linearisation is actually accurate (|L[V_lin]| < eps), not a
         box: the box excludes the on-axis corridor where the trajectory starts.
         (anchor='hyperbolic', the default; anchor='ball' is the legacy box.)
 
      3. Hessian cross-term rows. The mixed curvature d2V/dx1dx2 = 2*P12(tau) is
         ~25x smaller than the diagonal curvatures, so under plain value/gradient
         MSE it is learned to essentially arbitrary accuracy -- yet on the x2 = 0
         axis the control is u* = -(P12/r)*x1, i.e. IS the cross-term, so a wrong
         cross-term flips the control sign there. Explicit rows across the whole
         horizon (P12 changes sign twice) pin it. (hessian_rows=True.)
 
      4. Characteristic anchoring. Far from the target the linearisation is
         meaningless and the residual alone cannot select the branch, so the
         first control action at a far initial condition is grossly wrong and the
         unstable plant runs away. Anchoring V and grad(V) along the grid-OPTIMAL
         trajectories (the characteristics of the HJB equation) supplies the
         missing branch information exactly where it is needed. This is the one
         ingredient that depends on the classical grid solution, and that
         dependency is the principal limitation of the method (see research
         notes). (characteristic_ics=[...] with a gridfile.)
 
    This constructor holds the TRUE system's theoretical parameters, the cost
    specification, and the anchor configuration -- no network/training config
    lives here, mirroring HHProblem.__init__.
    """

    def __init__(
            self,
            mu                : float = 10.0,         # nonlinearity/damping strength -- relaxation-oscillator regime
            sigma             : float = 0.15,         # diffusion magnitude (velocity eq. only)
            q1                : float = 1.0,          # state-cost weight on (x1 - x1_target)^2
            q2                : float = 0.1,          # state-cost weight on x2^2
            q12               : float = 0.0,          # state-cost cross-term weight (coupling position
                                                      # and velocity deviation); must satisfy q1*q2 >= q12^2
                                                      # for the cost matrix Q to stay positive semi-definite
            r                 : float = 0.5,          # control-cost weight on u^2
            x1_target         : float = 0.0,          # desired state for x1
            t_start           : float = 0.0,          # s
            t_end             : float = 10.0,         # s -- terminal (backward) time horizon
            x1_bounds         : tuple = (-1.5, 1.5),  # collocation box, x1
            x2_bounds         : tuple = (-3.5, 3.5),  # collocation box, x2
            anchor            : str = 'hyperbolic',   # 'hyperbolic' (validity region) or 'ball' (legacy box)
            anchor_radius     : float = 0.35,         # half-width of the equilibrium anchor box
            n_anchor          : int = 192,            # anchor points (fixed, drawn once here)
            eps_valid         : float = 0.60,         # |L[V_lin]| threshold for the hyperbolic region
            hyper_x1_cap      : float = 0.80,         # outer clip on the hyperbolic region
            hyper_x2_cap      : float = 1.40,
            w_value           : float = 1.0,          # anchor weight on V rows
            w_grad            : float = 2.0,          # anchor weight on grad(V) rows
            hessian_rows      : bool = True,          # add explicit d2V/dx1dx2 = 2*P12 rows
            n_hessian         : int = 64,             # Hessian-anchor points
            hessian_radius    : float = 0.30,        # half-width of the Hessian-anchor box
            w_hessian         : float = 20.0,        # weight on Hessian rows (small signal, up-weighted)
            characteristic_ics: tuple = (),      # ICs whose optimal trajectories anchor the far field
            gridfile          : str = None,      # saved grid solution (required if characteristic_ics set)
            n_char_per_ic     : int = 80,        # characteristic anchor points per trajectory
            char_early_frac   : float = 0.5,     # fraction of char points in the first 20% of horizon
            w_char_v          : float = 2.0,     # weight on characteristic V rows
            w_char_grad_early : float = 6.0,     # weight on characteristic grad(V) rows, t < char_t_knee
            w_char_grad_late  : float = 0.5,     # weight on characteristic grad(V) rows, t >= char_t_knee
            char_t_knee       : float = 2.0,     # early/late boundary for characteristic grad weighting (s)
            anchor_seed       : int = 0,
            n_riccati         : int = 801,            # resolution of the Riccati lookup table
            sampling          : str = 'adaptive',     # 'adaptive' (trajectory-biased) or 'uniform'
            w_uniform         : float = 0.4,          # mixture weight: full-box coverage
            w_tube            : float = 0.4,          # mixture weight: optimal-trajectory tube
            tube_sigma        : float = 0.25,         # tube jitter width
            eq_sigma          : float = 0.4,          # equilibrium-cluster width
            n_tube_ref        : int = 4000,           # reference states defining the tube 
            x1_0              : float = 0.5,          # initial position -- validation rollouts only
            x2_0              : float = 0.0,          # initial velocity -- validation rollouts only
            n_ref_paths       : int = 200,            # EM ensemble size, validation only
            dt_ref            : float = 0.005,        # EM step size, validation only
    ):
        if q1 * q2 < q12 ** 2:
            raise ValueError(f"State-cost matrix Q = [[{q1}, {q12}], [{q12}, {q2}]] is not "
                             f"positive semi-definite (requires q1*q2 >= q12^2); the running "
                             f"cost would not be a valid convex penalty.")
        
        self.mu = mu
        self.sigma = sigma
        self.q1 = q1
        self.q2 = q2
        self.q12 = q12
        self.r = r
        self.x1_target = x1_target
        self.t_start = t_start
        self.t_end = t_end
        self.x1_bounds = x1_bounds
        self.x2_bounds = x2_bounds
        self.anchor_radius = anchor_radius
        self.w_value = w_value
        self.w_grad = w_grad
        self.hessian_rows = hessian_rows
        self.w_hessian = w_hessian
        self.characteristic_ics = characteristic_ics
        self.gridfile = gridfile
        self.w_char_v = w_char_v
        self.w_char_grad_early = w_char_grad_early
        self.w_char_grad_late = w_char_grad_late
        self.char_t_knee = char_t_knee
        self.x1_0 = x1_0
        self.x2_0 = x2_0
        self.n_ref_paths = n_ref_paths
        self.dt_ref = dt_ref
        self.sampling = sampling
        self.w_uniform = w_uniform
        self.w_tube = w_tube
        self.tube_sigma = tube_sigma
        self.eq_sigma = eq_sigma

        A, B, Q, R = _linear_system(mu, x1_target, q1, q2, q12, r)
        taus, Ps, s = _riccati_tables(A, B, Q, R, sigma, t_end - t_start, n_riccati)

        self._A, self._B = A, B
        self._Ps = Ps
        self._tau_grid = jnp.asarray(taus)
        self._P11 = jnp.asarray(Ps[:, 0, 0])
        self._P12 = jnp.asarray(Ps[:, 0, 1])
        self._P22 = jnp.asarray(Ps[:, 1, 1])
        self._s = jnp.asarray(s)

        # Fixed anchor cloud, drawn once here rather than resampled per step, so build_supervised() 
        # needs no PRNG key and stays jit-safe under the trainer's existing (params, apply_fn) call 
        # signature.
        if anchor == 'hyperbolic':
            self._anchor_pts = _sample_hyperbolic(
                mu, float(Ps[:, 0, 1].max()), float(Ps[:, 1, 1].max()),
                n_anchor, eps_valid, hyper_x1_cap, hyper_x2_cap, t_start, t_end, x1_target, anchor_seed
            )
        elif anchor == 'ball':
            a = anchor_radius
            self._anchor_pts = jax.random.uniform(
                jax.random.PRNGKey(anchor_seed), (n_anchor, 3),
                minval=jnp.array([x1_target - a, -a, t_start]),
                maxval=jnp.array([x1_target + a, a, t_end])
            )
        else:
            raise ValueError(f"anchor must be 'hyperbolic' or 'ball', got {anchor!r}")

        # Hessian cross-term anchor points, on a small box about the equilibrium.
        if hessian_rows:
            rh = hessian_radius
            self._hess_pts = jax.random.uniform(
                jax.random.PRNGKey(anchor_seed + 7), (n_hessian, 3),
                minval=jnp.array([x1_target - rh, -rh, t_start]),
                maxval=jnp.array([x1_target + rh, rh, t_end])
            )

        # Characteristic anchors along grid-optimal trajectories (far-field branch selection). 
        # Requires a saved grid solution; this is the method's one dependence on the classical 
        # solver (see class docstring).
        if self.characteristic_ics:
            if gridfile is None:
                raise ValueError(
                    "characteristic_ics were given but gridfile is None; "
                    "characteristic anchoring needs a saved grid solution "
                    "(see hjb_pinn/grid.py to generate one)."
                )

            self._char_pts, self._char_dvdx2, self._char_v = _characteristics(
                self, self.characteristic_ics, gridfile, n_char_per_ic, char_early_frac, r
            )
        
        # Reference states defining the optimal-trajectory tube for adaptive sampling. Built from 
        # the LQR closed-loop ensemble, which is already required as the validation baseline. 
        # Note this makes the sampler dependent on the classical solution -- it places collocation 
        # points, never supplies a target, but the dependency is real and is recorded as a limitation 
        # in the research notes.
        if sampling == 'adaptive':
            ref = self.true_solution()
            ens = np.array(ref['ensemble'])
            states = ens.reshape(-1, 2)
            times = np.tile(np.array(ref['t_grid']), ens.shape[0])
            sel = np.random.default_rng(anchor_seed).choice(
                states.shape[0], size=min(n_tube_ref, states.shape[0]), replace=False
            )
            self._tube_x = jnp.asarray(states[sel])
            self._tube_t = jnp.asarray(times[sel])

    # Thin wrappers binding this problem's configuration to the module-level functions above
    def value(self, params, apply_fn, pt):
        """Network value function at pt = [x1, x2, t], terminal condition enforced."""

        return _value(params, apply_fn, pt, self.t_end)
    
    def P_of_t(self, t):
        """(P11, P12, P22, s) of the linearised problem at time t."""

        return _interp_P(self.t_end - t, self._tau_grid, self._P11, self._P12, self._P22, self._s)
    
    def V_linear(self, x1, x2, t):
        """Exact value function of the linearised stochastic problem."""
        p11, p12, p22, s = self.P_of_t(t)

        return _V_linear(x1 - self.x1_target, x2, p11, p12, p22, s)
    
    def grad_V_linear(self, x1, x2, t):
        """Exact (dV/dx1, dV/dx2) of the linearised stochastic problem."""
        p11, p12, p22, _ = self.P_of_t(t)

        return _grad_V_linear(x1 - self.x1_target, x2, p11, p12, p22)
    
    def u_linear(self, x1, x2, t):
        """Exact optimal control of the linearised problem, u = -(1/2r) dV/dx2."""

        return -self.grad_V_linear(x1, x2, t)[1] / (2.0 * self.r)
    
    def u_star(self, params, apply_fn, x1, x2, t):
        """Optimal control induced by the TRAINED value function."""
        pt = jnp.array([x1, x2, t])
        v_fn = lambda z: self.value(params, apply_fn, z)

        return -jax.grad(v_fn)(pt)[1] / (2.0 * self.r)

    # DEProblem interface
    def sample_collocation(self, key, n):
        """
        Collocation points for the residual loss. trainer.py calls this if it
        exists and falls back to a uniform box draw otherwise.
 
        With sampling='adaptive' (default), points are concentrated toward the
        optimal-trajectory tube; see _mixture_sample. Uniform sampling over this
        box places most points where the trajectory never goes, which at mu=10
        was the difference between a wrong-signed control and a working one.
        """
        d = self.domain()
        lb = jnp.asarray(d['lb'])
        ub = jnp.asarray(d['ub'])

        if self.sampling != 'adaptive':
            return jax.random.uniform(key, (n, 3), minval=lb, maxval=ub)
        
        return _mixture_sample(key, n, lb, ub, self._tube_x, self._tube_t, 
                               jnp.array([self.x1_target, 0.0]), self.w_uniform, self.w_tube,
                               self.tube_sigma, self.eq_sigma)

    def domain(self):
        """3-D collocation box (x1, x2, t); time is the last coordinate."""

        return {
            'lb': [self.x1_bounds[0], self.x2_bounds[0], self.t_start],
            'ub': [self.x1_bounds[1], self.x2_bounds[1], self.t_end]
        }
    
    def residual(self, params, apply_fn, xt):
        """
        HJB residual, evaluated on the hard-terminal-constrained value function.
 
        xt: (batch, 3) collocation points [x1, x2, t]. Returns (batch, 1).
 
            dV/dt + f1*dV/dx1 + f2*dV/dx2 + (1/2)*sigma^2*d2V/dx2^2 + l(x,u*) = 0
            u* = -1/(2r) * dV/dx2,   f1 = x2,   f2 = mu*(1-x1^2)*x2 - x1 + u*
        """
        
        def res_single(pt):
            x1, x2 = pt[0], pt[1]
            
            v_fn = lambda z: self.value(params, apply_fn, z)
            grad = jax.grad(v_fn)(pt)
            hess = jax.hessian(v_fn)(pt)

            dVdx1, dVdx2, dVdt = grad[0], grad[1], grad[2]
            d2Vdx2_2 = hess[1, 1]

            u_star = -dVdx2 / (2.0 * self.r)

            f1 = x2
            f2 = self.mu * (1.0 - x1 ** 2) * x2 - x1 + u_star
            z1 = x1 - self.x1_target
            running_cost = (self.q1 * z1 ** 2 + self.q2 * x2 **2 + 2.0 * self.q12 * z1 * x2
                            + self.r * u_star ** 2)
            
            return (dVdt + f1 * dVdx1 + f2 * dVdx2 + 0.5 * self.sigma ** 2 * d2Vdx2_2 + running_cost)
        
        return jax.vmap(res_single)(xt).reshape(-1, 1)
    
    def build_supervised(self, params, apply_fn):
        """
        Equilibrium anchor: match V and grad(V) to the exact local solution on a
        small box around the target, selecting the stabilising solution that the
        residual alone leaves undetermined.
 
        Returns (pred, target, weights), each (3*n_anchor, 1) -- one V row and
        two grad rows per anchor point -- in the same convention HHProblem uses,
        so trainer.py consumes this unchanged.
 
        The anchor radius must stay inside the region where the linearisation is
        accurate. The relevant criterion is that the linearised solution's own
        residual under the true nonlinear operator, |L[V_lin]| = |2*mu*P12*x1^3*x2
        + 2*mu*P22*x1^2*x2^2|, stay at or below the network's achievable residual
        floor. At the default settings that crossover is at |x| ~ 0.32, hence the
        default radius of 0.35 (where |L[V_lin]| ~ 0.3); the residual is ~1e-4 only
        very near the origin, not throughout the anchor box.
        """
        v_fn = lambda pt: self.value(params, apply_fn, pt)

        pred_v = jax.vmap(v_fn)(self._anchor_pts).reshape(-1, 1)
        tgt_v = jax.vmap(
            lambda pt: self.V_linear(pt[0], pt[1], pt[2])
        )(self._anchor_pts).reshape(-1, 1)

        pred_g = jax.vmap(
            lambda pt: jax.grad(v_fn)(pt)[:2]
        )(self._anchor_pts).reshape(-1, 1)
        tgt_g = jax.vmap(
            lambda pt: self.grad_V_linear(pt[0], pt[1], pt[2])
        )(self._anchor_pts).reshape(-1, 1)

        pred = jnp.concatenate([pred_v, pred_g], axis=0)
        tgt = jnp.concatenate([tgt_v, tgt_g], axis=0)
        weights = jnp.concatenate([
            jnp.full_like(pred_v, self.w_value),
            jnp.full_like(pred_g, self.w_grad)
        ], axis=0)

        # Hessian cross-term rows: d2V/dx1dx2 = 2*P12(tau), across the horizon.
        if self.hessian_rows:
            pred_h = jax.vmap(
                lambda pt: jax.hessian(v_fn)(pt)[0, 1]
            )(self._hess_pts).reshape(-1, 1)
            tgt_h = jax.vmap(
                lambda pt: 2.0 * self.P_of_t(pt[2])[1]
            )(self._hess_pts).reshape(-1, 1)

            pred = jnp.concatenate([pred, pred_h], axis=0)
            tgt = jnp.concatenate([tgt, tgt_h], axis=0)
            weights = jnp.concatenate([weights, jnp.full_like(pred_h, self.w_hessian)], axis=0)

        # Characteristic rows: V (grid-robust) and dV/dx2 (branch selection), along the grid-optimal 
        # trajectories; grad rows time-weighted so the exact residual leads where the grid gradient 
        # is least reliable (late).
        if self.characteristic_ics:
            pred_cv = jax.vmap(v_fn)(self._char_pts).reshape(-1, 1)
            tgt_cv = self._char_v.reshape(-1, 1)
            pred_cg = jax.vmap(lambda pt: jax.grad(v_fn)(pt)[1])(self._char_pts).reshape(-1, 1)
            tgt_cg = self._char_dvdx2.reshape(-1, 1)
            w_cg = jnp.where(
                self._char_pts[:, 2:3] < self.char_t_knee,
                self.w_char_grad_early, self.w_char_grad_late
            )
            pred = jnp.concatenate([pred, pred_cv, pred_cg], axis=0)
            tgt = jnp.concatenate([tgt, tgt_cv, tgt_cg], axis=0)
            weights = jnp.concatenate([weights, jnp.full_like(pred_cv, self.w_char_v), w_cg], axis=0)

        return pred, tgt, weights
    
    # Validation (never used in the training loss)
    def _validation_grid(self):
        """Time grid shared by both validation rollouts."""

        return jnp.arange(self.t_start, self.t_end + self.dt_ref, self.dt_ref)
    
    def true_solution(self, t_arr=None, key=None):
        """
        Network-independent reference: the exact finite-horizon LQR solution of
        the linearised problem, plus a closed-loop ensemble of the TRUE nonlinear
        plant driven by the time-varying law u(x,t) = -(1/2r) dV_linear/dx2.
        Plays the role HH's Radau reference played.
 
        t_arr is accepted for interface consistency but unused; the ensemble is
        generated on this problem's own dt_ref grid.
 
        Returns {P0, s0, V_ic, u_ic, t_grid, mean, std, ensemble}.
        """
        if key is None:
            key = jax.random.PRNGKey(0)

        P0 = self._Ps[-1]
        s0 = float(self._s[-1])
        z0 = np.array([self.x1_0 - self.x1_target, self.x2_0])
        V_ic = float(z0 @ P0 @ z0) + s0
        u_ic = float(-(1.0 / self.r) * (self._B.T @ P0 @ z0).ravel()[0])

        t_grid = self._validation_grid()
        ensemble = _em_ensemble(self.u_linear, jnp.array([self.x1_0, self.x2_0]), t_grid, self.mu,
                                self.sigma, self.n_ref_paths, key)
        
        out = _ensemble_stats(t_grid, ensemble)
        out.update({'P0': P0, 's0': s0, 'V_ic': V_ic, 'u_ic': u_ic})

        return out
    
    def closed_loop_rollout(self, params, apply_fn, key=None, x0=None):
        """
        Closed-loop ensemble of the TRUE nonlinear plant driven by the control
        derived from a TRAINED value function, u*(x,t) = -1/(2r) dV_theta/dx2.
 
        Same return format as true_solution() for direct comparison. Unlike the
        LQR baseline the control is recomputed from a fresh network gradient at
        every step, and depends on t as well as state.
        """
        if key is None:
            key = jax.random.PRNGKey(0)

        if x0 is None:
            x0 = jnp.array([self.x1_0, self.x2_0])
        
        t_grid = self._validation_grid()
        u_fn = lambda x1, x2, t: self.u_star(params, apply_fn, x1, x2, t)
        ensemble = _em_ensemble(u_fn, x0, t_grid, self.mu, self.sigma, self.n_ref_paths, key)

        return _ensemble_stats(t_grid, ensemble)


# The initial conditions whose optimal trajectories are used as characteristic anchors in the 
# final configuration: the nominal and near-nominal corridor (fixing the on-target closed loop) 
# plus a spread of far ICs (fixing the far-field first-action failure). See the research notes.
_FINAL_CHARACTERISTIC_ICS = (
    (0.5, 0.0), (0.7, 0.0),
    (1.2, -2.0), (-1.3, 2.0), (1.0, 0.0), (1.4, 0.0),
    (-1.0, 0.0), (-1.4, 0.0), (0.0, 2.5), (0.0, -2.5),
    (0.9, 0.0), (-0.9, 0.0), (1.2, 2.0), (-1.2, -2.0)
)

def final_config(gridfile, **overrides):
    """
    The converged configuration reported in the README and research notes: hyperbolic equilibrium 
    anchor + Hessian cross-term rows + characteristic anchoring along the grid-optimal trajectories 
    (value and time-weighted gradient). Requires a saved grid solution (see solve_grid_hjb / grid.py).
 
    Reaches a realized cost of ~114 against the LQR baseline's ~187 over the stress battery, 
    beating LQR at every tested condition, with the learned value function within a few percent of 
    the grid solver over the trajectory corridor.
 
    Trained in three LR stages (1e-3 -> 5e-4 -> 2e-4), batch 224, residual_weight=1.0, 
    supervised_weight=200.0, grad_clip_norm=2.0; warm-start is optional. Pass **overrides to 
    change any HJBControlProblem argument.
    """
    cfg = dict(
        anchor='hyperbolic',
        hessian_rows=True,
        characteristic_ics=_FINAL_CHARACTERISTIC_ICS,
        gridfile=gridfile 
    )
    cfg.update(overrides)

    return HJBControlProblem(**cfg)