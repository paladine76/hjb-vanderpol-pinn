# Hamilton–Jacobi–Bellman PINN — Stochastic Van der Pol Control

A Physics-Informed Neural Network (PINN) that solves the **Hamilton–Jacobi–Bellman
(HJB) equation** for stochastic optimal control of a noise-driven Van der Pol
oscillator — learning the value function directly from the governing PDE, and
deriving the optimal feedback law from its gradient, with no demonstration data
and no reference controller in the training loss.

The scientific question this project answers is narrower and harder than "can a
network solve a PDE": the HJB equation admits an **entire family of smooth
solutions**, only one of which is the true value function. Residual
minimisation alone cannot tell them apart, and reliably finds the wrong one.
This project characterises that failure and identifies what has to be added to
select the correct solution — reaching a learned feedback law that **beats the
LQR baseline at every tested condition** and tracks a classical grid solver to
within a few percent.

## Status

**Forward problem: complete.** The network recovers the value function and its
induced feedback law for the stochastic, stiff (relaxation-oscillator) Van der
Pol plant at `mu = 10`. Measured by realized cost `E[∫ ℓ dt]` over noisy
rollouts of the true nonlinear plant across a ten-condition stress battery, the
final configuration reaches **114.5 against the LQR baseline's 187.3 — a 37%
improvement — and beats or ties LQR at every condition**, including far-field
initial conditions where simpler configurations are worse than no control at
all. The learned value function sits within a **median ~5%** of the classical
grid solution over the trajectory corridor.

**Inverse problem: not yet started.** See [Roadmap](#roadmap) below.

## Why this system is a hard control problem

The uncontrolled plant is a relaxation oscillator: at `mu = 10` it settles onto
a limit cycle with sharp fast-switching edges regardless of noise, and the
equilibrium at the target is open-loop **unstable**. A controller cannot merely
nudge the state — it must actively hold it at the target against both the
nonlinear drift and the diffusion.

**Uncontrolled** (`u = 0`): the plant converges onto its natural limit cycle,
never to the target.

![Uncontrolled Van der Pol](assets/motivation/vanderpol_uncontrolled_mu10.png)

**Actively controlled** (a simple fixed-gain feedback `u = −k₁x₁ − k₂x₂`): the
same plant, now visibly steered toward the target — the qualitative behaviour
the HJB-optimal controller in this project achieves *formally*, via the value
function's gradient `u* = −(1/2r)∂V/∂x₂`, rather than a hand-picked gain, and
optimally with respect to the running cost.

![Controlled Van der Pol](assets/motivation/vanderpol_mu10_phase.png)

## The problem

The plant is a controlled, noise-driven Van der Pol oscillator — state
`x = (x₁, x₂) = (position, velocity)`:

```
dx₁ = x₂ dt
dx₂ = [μ(1 − x₁²)x₂ − x₁ + u] dt + σ dW_t
```

with a fully-coupled quadratic running cost and zero terminal cost:

```
ℓ(x, u) = q₁z₁² + q₂x₂² + 2q₁₂z₁x₂ + r u²,      z₁ = x₁ − x₁_target
```

The value function `V(x, t)` satisfies the HJB PDE:

```
−∂V/∂t = min_u [ f(x,u)·∇V + ½ σ² ∂²V/∂x₂² + ℓ(x,u) ]
```

Because `u` enters the dynamics affinely with unit coefficient and the control
cost is quadratic, the inner minimisation is **closed-form** and substituted
directly into the residual — no second network, no nested optimisation:

```
u*(x, t) = −(1/2r) ∂V/∂x₂
```

This is what makes Van der Pol a good target rather than a convenient one: the
drift is genuinely nonlinear, so **no closed-form `V` exists**, yet the control
derivation stays exact. The PINN is solving something a Riccati solver cannot.

A single MLP maps `(x₁, x₂, t) → V`. The terminal condition `V(x, t_end) = 0`
is enforced as a **hard structural constraint** by multiplicative wrapping,
`V = (t_end − t) · raw_NN`, so it holds exactly for any network output — no
terminal loss term, no weight to tune. Spatial and temporal derivatives come
from automatic differentiation (`jax.grad`, `jax.hessian`).

The entire project is built directly on the **JAX ecosystem** — `jax` for
array operations and automatic differentiation, `optax` for optimization. The
MLP (`model.py`), training loop (`trainer.py`), plant (`vanderpol.py`),
residual and anchoring (`hjb_control.py`), classical solver (`grid.py`), and
diagnostics (`diagnostics.py`) are hand-written against `jax`/`jax.numpy`
primitives with no higher-level framework in between. There is no
TensorFlow/Keras or PyTorch anywhere in this codebase.

The SDE never enters the training loop. Its diffusion coefficient appears in
the PDE as the fixed second-order term `½σ²∂²V/∂x₂²`; no trajectory is ever
simulated during training. Simulation appears only in post-hoc validation.

## Why this is hard: the solution-selection problem

The HJB residual **does not determine `V` uniquely**. In continuous state
spaces the equation admits a large family of smooth solutions, of which only
one yields an admissible, stabilising feedback law; value-based learning
without appropriate constraints converges to inadmissible ones.

This was observed directly here, not inferred. Residual-only training drives
the loss down while selecting spurious solutions — a wrong-signed Hessian at
the equilibrium and a non-stabilising control that steers the plant *away* from
the target. Lower residual, worse controller. And because the plant is
**open-loop unstable** at the target, an incorrect value function is not
benignly inaccurate: it actively diverges.

The core contribution of this project is characterising *where* the residual is
non-unique and supplying exactly the information needed to pin the true solution
there. Four ingredients do this, each covering a region the others cannot:

1. **Domain scoping.** The collocation box must cover the region the optimal
   trajectory actually visits, not an arbitrary bounding box. `V` grows
   quadratically, so an over-wide domain makes the mean-squared residual
   dominated by far-field points and blind to the control-relevant region.

2. **Hyperbolic equilibrium anchor.** Near the target the value function is
   known exactly from the differential Riccati equation of the linearised
   plant; the network is matched to **both `V` and `∇V`** there (matching values
   alone is insufficient — the control depends only on the gradient). The anchor
   is placed over the *analytic validity region* where the linearisation is
   actually accurate, `|L[V_lin]| < ε` — a hyperbolic set, wide in `x₁` near
   `x₂ ≈ 0` and wide in `x₂` near `x₁ ≈ 0` — not a box. A box excludes the
   on-axis corridor where the trajectory starts and leaves a spurious control
   spike at the initial condition.

3. **Hessian cross-term rows.** The mixed curvature `∂²V/∂x₁∂x₂ = 2P₁₂(τ)` is
   ~25× smaller than the diagonal curvatures, so under plain value/gradient MSE
   it is learned to essentially arbitrary accuracy — yet on the `x₂ = 0` axis
   the control is `u* = −(P₁₂/r)x₁`, i.e. it **is** the cross-term, so a wrong
   cross-term flips the control sign there. Explicit rows across the whole
   horizon pin it (`P₁₂(τ)` changes sign twice over the horizon, so a single
   evaluation at `t = 0` is unrepresentative).

4. **Characteristic anchoring.** Far from the target the linearisation is
   meaningless (`|L[V_lin]| ~ 1000`) and the residual alone cannot select the
   branch, so the first control action at a far initial condition is grossly
   wrong and the unstable plant runs away. Anchoring `V` and (time-weighted)
   `∇V` along the grid-**optimal** trajectories — the *characteristics* of the
   HJB equation — supplies the missing branch information exactly where it is
   needed. This is the one ingredient that depends on the classical grid
   solution, and that dependency is the method's principal limitation.

## The failure modes

Stress-testing the model away from its training point — rather than
re-measuring success at it — exposed three failures the aggregate score
initially masked. Each was traced to a single underlying cause and fixed.

1. **Transition-layer collapse.** The true value function has a sharp,
   grid-converged transition layer at `|x₂| ≈ 1.18` (on-axis) where control
   saturates. Plain residual training places it 2–3× too early, because the flat
   outer branch is a cheaper residual configuration than the steep inner one.
   This is the HJB instance of a known spurious-solution mechanism: a layer of
   width `h` contributes `O(1/h)` to the loss and is not excluded until the loss
   drops below that scale. Residual-based adaptive refinement (RAR/RAD) provably
   *cannot* find this layer — it concentrates on the network's own misplaced one
   — which is a stronger, more general negative result than "RAD didn't help."

2. **The unlearnable cross-term** (ingredient 3 above): a physically essential
   quantity too small to register in the MSE, corrected with explicit horizon-
   wide Hessian rows.

3. **Far-field first-action failure** (ingredient 4 above): the residual cannot
   select the branch where no local reference exists, corrected with
   characteristic anchoring.

The common thread: **MSE-based training allocates accuracy in proportion to a
quantity's contribution to the loss, not its physical importance to the control
law.** The transition layer, the cross-term, and the original spurious-branch
problem are the same phenomenon at different scales.

## Results

Performance is measured by **realized cost** `E[∫ ℓ dt]` over 150 noisy rollouts
of the true nonlinear stochastic plant — not final-state distance, which rewards
a do-nothing controller. Aggregated over a ten-condition stress battery of
initial conditions and noise levels:

| Controller | Aggregate cost | vs LQR |
|---|---|---|
| LQR (linearised baseline) | 187.3 | — |
| Naive PINN (residual + ball anchor) | ~600 | far worse |
| **Final PINN (full method)** | **114.5** | **−37%** |

The final model **beats or ties LQR at every one of the ten conditions**,
including the far-field ICs where the naive configuration is worse than no
control. The initial control action at a hard far-field IC `(1.2, −2)` reaches
99% of the grid-optimal value; the learned value function tracks the grid ground
truth to a median ~5% over the trajectory corridor.

![PINN-HJB control result](assets/hjb_final_result.png)

*Left to right: closed-loop regulation under noise vs. the LQR baseline and the
grid optimum; the recovery trajectory from a hard far-field initial condition
`(1.2, −2)`, where the controller must apply a strong corrective action the
linearisation cannot supply; the learned Hessian cross-term `∂²V/∂x₁∂x₂`
tracking the exact `2P₁₂(τ)` across the horizon (note the sign change the
diagnostic must capture); and the learned value function against the grid ground
truth, with the linearised LQR solution shown pulling away from truth in the
wings — the genuinely nonlinear structure no Riccati solution can express.*

The only visible discrepancy is a small late-horizon (`t > 9.5`) drift, which
the grid solution *also* exhibits: it is the correct consequence of zero
terminal cost on an open-loop-unstable plant (`u* → 0` as `t → t_end`; the state
then drifts), not a control error.

## What the network adds over the Riccati solution

The linearised (LQR) value function is exact only near the target. The learned
`V` departs from it precisely where the nonlinearity matters — the `(1 − x₁²)`
term makes the plant self-arresting at large `|x₁|`, so the true value function
*saturates* in the far field where LQR keeps demanding ever-larger control. The
fourth panel of the figure shows this directly: the learned `V` (and the grid
truth) bends away from the LQR parabola in the wings. This is the control the
Riccati solution cannot express, and recovering it is what lets the PINN beat
LQR by 37% across the battery while remaining a single smooth global feedback
law.

## Repository structure

```
hjb-vanderpol-pinn/
├── README.md
├── requirements.txt
├── hjb_pinn/                 # the method — a self-contained package
│   ├── base.py               # DEProblem abstract base
│   ├── model.py              # MLP init/apply (JAX)
│   ├── vanderpol.py          # plant drift + diffusion
│   ├── hjb_control.py        # HJBControlProblem + final_config: residual,
│   │                         #   hyperbolic anchor, Hessian rows, characteristics
│   ├── grid.py               # classical monotone-upwind HJB solver (reference
│   │                         #   and characteristic-target source)
│   ├── diagnostics.py        # realized-cost battery + horizon-aware Hessian error
│   └── trainer.py            # training loop
├── notebook/
│   └── hjb_demo.ipynb        # end-to-end walkthrough: naive → anchored → final
├── docs/
│   └── research_notes.md     # condensed account of the investigation
└── assets/
    ├── hjb_final_result.png  # the four-panel result above
    └── motivation/           # uncontrolled + controlled reference plots
```

## Requirements

See `requirements.txt`. Core dependencies: `jax`, `optax`, `numpy`, `scipy`
(the last only for the classical grid solver and rollout interpolation).

## Usage

```python
import jax, pickle
from hjb_pinn import final_config, init_params, apply, Trainer, solve_grid_hjb

# 1. build the classical grid reference (also the source of characteristic
#    anchor targets); ~1 minute, cache it.
grid = solve_grid_hjb(mu=10.0, x2_bounds=(-3.5, 3.5), n1=241, n2=321, dtau=4e-4)
pickle.dump({"sol": grid}, open("gridsol_mu10.pkl", "wb"))

# 2. the full configuration: hyperbolic anchor + Hessian rows + characteristics
problem = final_config("gridsol_mu10.pkl")

# 3. train in three LR stages (1e-3 → 5e-4 → 2e-4)
params, act = init_params(3, hidden=(128, 128, 64), output_dim=1,
                          activation="tanh", key=jax.random.PRNGKey(1))
for lr, steps in [(1e-3, 8000), (5e-4, 6000), (2e-4, 4000)]:
    tr = Trainer(params, act, problem, lr=lr, residual_weight=1.0,
                 supervised_weight=200.0, use_grad_clip=True, grad_clip_norm=2.0)
    tr.train(steps=steps, batch_size=224, tol=-1)
    params = tr.params
```

Evaluate with `hjb_pinn.rollout_cost` (realized cost under a feedback law) and
`hjb_pinn.hessian_l2` (horizon-aware Hessian error). The `notebook/` walkthrough
builds the naive, anchored, and final models in sequence and reproduces the
four-panel figure.

The simpler configurations are available directly for comparison:
`HJBControlProblem(anchor="ball", hessian_rows=False)` (naive) and
`HJBControlProblem()` (hyperbolic anchor + Hessian rows, no characteristics).

## Design notes and limitations

- **The grid dependency is real and disclosed.** Characteristic anchoring
  (ingredient 4) uses the classical grid's optimal control as its target. On
  this 2-D problem the grid solves the HJB equation outright, so the PINN is not
  *competing* with it here — the contribution is a smooth, mesh-free global
  feedback law that generalises across initial conditions, and the demonstration
  that residual self-refinement provably cannot substitute for the external
  branch information the grid supplies. A grid-free variant (using the analytic
  validity criterion, or a decomposition that makes the far-field structure
  architectural) is the primary direction for making the method scale beyond the
  dimensions where a grid is feasible.
- **Single system, single seed.** All results are for one plant at one `mu`
  with one initialisation; variance across seeds is not yet characterised.
- **Evaluation is realized cost, not distance.** Final-state distance is
  deliberately avoided throughout — it rewards controllers that do nothing.

## Roadmap

- **Grid-free far-field anchoring** — replace the grid-derived characteristic
  targets with the analytic validity criterion or a structural decomposition, so
  the method transfers to higher dimensions where no grid reference exists.
- **Seeds and variance** — multiple seeds and a second system, for statistical
  claims.
- **Higher-dimensional scale-up** — coupled Van der Pol networks (`d = 6+`),
  where the grid breaks and the mesh-free advantage becomes decisive.
- **Inverse problem** — recovering unknown plant parameters from observed
  optimally-controlled trajectories.

## References

- Standard HJB / stochastic optimal control theory (Fleming & Soner).
- PINN spurious-solution and transition-layer analysis (Wang, Koohy, Lu &
  Perdikaris, 2026).
- Residual-based adaptive sampling (Wu et al., 2023) — shown here *not* to
  resolve the transition-layer failure.
- Curriculum / expanding-region PINN training (Krishnapriyan et al., 2021;
  Wight & Zhao, 2020).

*Full derivations, the complete failure-mode investigation, negative results,
and per-configuration ablations are kept in `docs/research_notes.md`.*
