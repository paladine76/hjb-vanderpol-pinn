# Research Notes — HJB PINN for Stochastic Van der Pol Control

A condensed account of the method and the reasoning behind it. This is a
high-level record; the exhaustive experiment log (every configuration, ablation,
negative result, and diagnostic) is kept separately.

---

## 1. Problem and approach

We solve the Hamilton–Jacobi–Bellman (HJB) equation for stochastic optimal
control of a noise-driven Van der Pol oscillator in the relaxation regime
(`mu = 10`), open-loop unstable at the target:

```
dx1 = x2 dt
dx2 = [mu(1 - x1^2) x2 - x1 + u] dt + sigma dW
```

with quadratic running cost `l = q1 z1^2 + q2 x2^2 + 2 q12 z1 x2 + r u^2`
(`z1 = x1 - x1_target`) and zero terminal cost. A single MLP represents the
value function `V(x1, x2, t)`. Because the control enters affinely and its cost
is quadratic, the optimal control is closed-form,
`u* = -(1/2r) dV/dx2`, and is substituted directly into the HJB residual — no
second network. The terminal condition is enforced structurally,
`V = (t_end - t) * NN`, so it holds exactly. All derivatives are taken by
automatic differentiation; the SDE is never simulated in the training loop (its
diffusion enters only as the fixed term `0.5 sigma^2 d2V/dx2^2`).

The implementation is pure JAX/Optax — hand-written MLP, training loop, plant,
residual, classical solver, and diagnostics, with no higher-level framework.

## 2. The core difficulty: solution selection

The HJB residual does not determine `V` uniquely. The equation admits a family
of smooth solutions, of which only one is the true (stabilising) value function.
Residual minimisation alone reliably converges to a spurious member of that
family: the loss falls while the value function's Hessian at the equilibrium
takes the wrong sign and the induced control fails to stabilise. Because the
plant is open-loop unstable, a wrong value function does not merely mis-estimate
cost — it produces a controller that drives the state away from the target.

The whole method is therefore about supplying correct information wherever the
residual is non-unique, so that the true solution is selected. A single
principle underlies the failures we found and fixed:

> **Mean-squared residual and anchor training allocate fitting accuracy in
> proportion to a quantity's contribution to the loss, not its physical
> importance to the control law.**

Three consequences of this principle each required a targeted fix.

**(a) A misplaced transition layer.** The true value function has a sharp,
grid-converged transition at `|x2| ~ 1.18` (on-axis) where the optimal control
saturates: beyond it the `(1 - x1^2)` term makes the plant self-arresting, so
control is nearly unnecessary and `V` grows only linearly. Plain residual
training places this layer 2–3x too early, because the flat outer branch is a
cheaper residual configuration than the steep inner one. (This is the HJB
instance of a general spurious-solution mechanism in PINNs, in which a
transition layer of width `h` contributes order `1/h` to the residual loss and
is not excluded until the loss falls below that scale.)

**(b) An unlearnable Hessian cross-term.** The mixed curvature
`d2V/dx1dx2 = 2 P12(tau)` is roughly 25x smaller than the diagonal curvatures,
so under plain value/gradient matching it is learned to almost arbitrary
accuracy. Yet on the `x2 = 0` axis the control is exactly `u* = -(P12/r) x1` —
it *is* the cross-term — so getting it wrong flips the control sign there. The
quantity is small in the loss but decisive for the control.

**(c) A far-field first-action failure.** At initial conditions far from the
target, the linearised solution is meaningless and the residual alone cannot
select the branch, so the first control action is grossly wrong (an order of
magnitude too weak) and the unstable plant escapes before feedback recovers it.

## 3. The method: four ingredients

Each ingredient supplies correct information in a region the others do not
reach; together they select the true solution across the whole relevant domain.

1. **Domain scoping.** The collocation box is scoped to the region the optimal
   trajectory actually visits. Since `V` grows quadratically, an over-wide box
   makes the mean-squared residual dominated by far-field points and blind to
   the control-relevant region near the target.

2. **Hyperbolic equilibrium anchor.** Near the target `V` is known exactly from
   the differential Riccati equation of the linearised plant. The network is
   matched to both `V` and `grad(V)` there — matching values alone is
   insufficient, since the control depends only on the gradient. The anchor is
   placed over the *analytic validity region* where the linearisation is
   actually accurate, `|L[V_lin]| < eps`, which is hyperbolic in shape (wide in
   x1 near x2 = 0, wide in x2 near x1 = 0), not a box. This both selects the
   branch near the target and fixes the on-axis control corridor where the
   trajectory starts. It addresses failure (a): with the linearisation pinned
   over its true validity region, the transition layer lands at its correct
   position.

3. **Hessian cross-term rows.** Explicit supervision of `d2V/dx1dx2 = 2 P12(tau)`
   on a small ball about the equilibrium, sampled across the whole horizon
   (`P12(tau)` changes sign twice over the horizon, so a single-time constraint
   is unrepresentative). This addresses failure (b) and restores the correct
   control sign on the axis.

4. **Characteristic anchoring.** The optimal trajectories are the
   characteristics of the HJB equation; along them the value function propagates
   smoothly even where the linearisation is invalid, and the optimal control
   there is exactly the branch information the residual lacks in the far field.
   We anchor both `V` (robust) and `grad(V)` (time-weighted: strong early, where
   control is large and the reference is most reliable; weak late) along the
   optimal trajectories from a spread of far initial conditions, plus the
   nominal corridor. This addresses failure (c).

Ingredient 4 draws its targets from a classical grid solution of the same HJB
equation. This is the method's one dependence on an external solver, and its
principal limitation (Section 5).

Training proceeds in three learning-rate stages (`1e-3 -> 5e-4 -> 2e-4`), batch
224, with the residual and the anchor terms combined in a single weighted loss;
the far-field characteristic stage is warm-started from the anchored interior.

## 4. Results

Performance is measured by **realized cost** `E[integral l dt]` over noisy
rollouts of the true nonlinear stochastic plant — deliberately not final-state
distance, which rewards a do-nothing controller. Over a ten-condition stress
battery (a sweep of initial conditions and noise levels):

| Controller | Aggregate realized cost |
|---|---|
| LQR (linearised baseline) | 187.3 |
| PINN, residual + basic anchor only | ~600 |
| **PINN, full method** | **114.5** |

The full method beats or ties LQR at **every** one of the ten conditions,
including the far-field initial conditions where the basic configuration is
worse than applying no control at all. The initial control action at a hard
far-field IC reaches ~99% of the grid-optimal value, and the learned value
function tracks the classical grid solution to within a median of a few percent
over the trajectory corridor. Diagnostics — the closed-loop trajectories, the
Hessian cross-term over the horizon, and the value-function slice — agree with
the grid reference; the only visible discrepancy is a small late-horizon drift
that the grid solution also exhibits, which is the correct consequence of zero
terminal cost on an open-loop-unstable plant (the control vanishes as
`t -> t_end` and the state then drifts).

Validation uses a classical monotone-upwind finite-difference HJB solver as
ground truth. On this 2-D problem the grid solves the equation outright, so the
PINN is not competing with it on accuracy; the contribution is a smooth,
mesh-free global feedback law, and a characterisation of exactly what
information must be supplied to select the correct solution.

## 5. Key design choices and limitations

- **Realized cost, not distance.** Every performance number is realized control
  cost under the true stochastic plant. Final-state distance was avoided
  throughout because it rewards controllers that do nothing.

- **The grid dependency is real.** Characteristic anchoring uses the classical
  grid's optimal control as its target. We found that purely residual-driven
  adaptive refinement cannot substitute for this — the information needed to
  locate the correct far-field branch is not present in the training residual
  itself — so some external reference is necessary, not merely convenient. A
  grid-free variant (using the analytic validity criterion, or a structural
  decomposition that makes the far-field behaviour architectural) is the primary
  direction for scaling the method to dimensions where a grid is infeasible.

- **Single system, single seed.** All results are for one plant at one `mu` with
  one initialisation; variance across seeds and systems is not yet
  characterised.

- **No architecture tuning was needed.** The network (a plain tanh MLP) was left
  unchanged throughout. A direct test confirmed the remaining discrepancies are
  not representational bottlenecks; every improvement came from *where*
  information was supplied to the loss, not from the network or raw training
  budget.

## 6. Directions for further work

- A grid-free version of the far-field remedy, to remove the external-solver
  dependency.
- Multiple seeds and a second control system, for statistical claims.
- Higher-dimensional scale-up (coupled Van der Pol networks, `d = 6+`), where a
  grid becomes infeasible and the mesh-free advantage becomes decisive.
- The inverse problem: recovering unknown plant parameters from observed
  optimally-controlled trajectories.
