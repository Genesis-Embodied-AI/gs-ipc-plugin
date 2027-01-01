"""Options configuring the Incremental Potential Contact (IPC) coupler."""

from pydantic import StrictBool

import genesis as gs
from genesis.typing import PositiveFloat, PositiveInt

__all__ = [
    "IPCCouplerOptions",
]


class IPCCouplerOptions(gs.options.BaseCouplerOptions):
    """
    Options configuring the Incremental Potential Contact (IPC) coupler for cloth and rigid-body coupling.

    Parameters
    ----------
    d_hat : float, optional
        Contact activation distance in meters. Larger values separate surfaces earlier and ease line-search
        convergence, at the cost of a wider visible contact gap and more active pairs. Defaults to 1e-3.
    kappa : float | None, optional
        Contact barrier stiffness in Pa. Larger values keep contact gaps closer to the contact thickness at the cost of
        stiffer linear solves. If None, resolved from the material stiffness. Defaults to None.
    velocity_tol : float, optional
        Newton convergence threshold on vertex and body velocity updates in m/s. Smaller values improve resting
        accuracy at the cost of extra Newton iterations per substep. Defaults to 1e-2.
    max_iterations : int, optional
        Maximum Newton iterations per substep. Larger values let difficult impacts converge at the cost of higher
        worst-case substep latency. Defaults to 100.
    pcg_tol : float, optional
        Relative residual tolerance of the inner Preconditioned Conjugate Gradient (PCG) linear solve. Smaller values
        produce more accurate Newton directions at the cost of extra linear iterations. Defaults to 1e-3.
    pcg_max_iterations : int, optional
        Maximum inner PCG iterations per Newton step. Larger values handle ill-conditioned contact patches at the cost
        of higher linear-solve time. Defaults to 500.
    enable_self_collision : bool, optional
        Whether each cloth entity collides with itself. Disabling it speeds up scenes where self-contact cannot occur,
        at the cost of allowing self-penetration. Distinct cloth entities still collide. Defaults to True.
    intersection_check : bool, optional
        Whether to check initial surfaces for edge-triangle intersections at build time. Disabling it skips build-time
        checking at the cost of accepting intersecting inputs. Pre-step external position changes are always checked.
        Defaults to True.
    """

    d_hat: PositiveFloat = 1e-3
    kappa: PositiveFloat | None = None
    velocity_tol: PositiveFloat = 1e-2
    max_iterations: PositiveInt = 100
    pcg_tol: PositiveFloat = 1e-3
    pcg_max_iterations: PositiveInt = 500
    enable_self_collision: StrictBool = True
    intersection_check: StrictBool = True
