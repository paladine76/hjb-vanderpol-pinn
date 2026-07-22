from abc import ABC, abstractmethod


class DEProblem(ABC):
    """
    Abstract interface for a DE problem (ODE or PDE; any output dimension).
    Strictly PINN: the network's output IS the candidate solution, and
    residual() penalises how badly it violates the known equation, via
    autodiff, at collocation points.
 
    Subclasses implement:
        - residual(params, apply_fn, t): ODE/PDE residual array (required)
        - constraints(params, apply_fn): (predicted, target) for IC/BC --
          optional; not every problem has boundary/initial constraints in
          this simple form (e.g. VanDerPolProblem uses build_supervised()
          instead, same pattern HHProblem already established)
        - domain(): sampling bounds dict consumed by the trainer (required)
        - true_solution (optional): callable for error evaluation
 
    The interface supports scalar and vector-valued systems. For a system
    with k state variables, residual() should return shape (batch, k) and
    the network should have output_dim=k.
    """

    @abstractmethod
    def residual(self, params: dict, apply_fn: callable, t):
        """
        Compute PDE/ODE residuals at collocation points.
 
        Parameters:
            - params: pytree -- network parameters
            - apply_fn: callable -- network forward pass
            - t: jnp.ndarray, shape (batch, input_dim)
 
        Returns:
            jnp.ndarray, shape (batch, output_dim)
        """
    
    def constraints(self, params: dict, apply_fn: callable):
        """
        Returns (prediction, target) for boundary / initial conditions.
 
        Returns:
            - pred: jnp.ndarray, shape (n_constraints, 1)
            - target: jnp.ndarray, shape (n_constraints, 1)
 
        Optional -- not every problem expresses its constraints in this
        flat form. Subclasses may instead implement build_supervised(),
        which the trainer prefers when present (HHProblem and
        VanDerPolProblem both do this rather than overriding constraints()).
        """

        raise NotImplementedError(
            f"{type(self).__name__} does not define constraints(); "
            f"implement build_supervised() instead."
        )
    
    @abstractmethod
    def domain(self):
        """
        Return domain bounds as a dict.
 
        For 1-D ODE: {'lb': 0.0, 'ub': T}
        For 2-D PDE: {'lb': [x_lo, t_lo], 'ub': [x_hi, t_hi]}
        For 3-D PDE (e.g. VanDerPolProblem's Fokker-Planck formulation):
            {'lb': [x1_lo, x2_lo, t_lo], 'ub': [x1_hi, x2_hi, t_hi]}
        """
    
    def true_solution(self, t_arr):
        """Optional: numerical reference solution for validation."""
        
        return None