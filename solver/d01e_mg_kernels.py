"""Multigrid preconditioning for the displacement and hydrogen linear solves of the counted kernels."""

from functools import partial

from d01e_counted import (
    bicgstab_counted, build_counted_kernels as build_diagonal_kernels,
    cg_counted, jax, jnp,
)
from d01e_mg import build_multigrid


LINEAR_TOL = 1e-9


def build_mg_kernels(n, a=0.5, notch=True, hydrogen_left=False, *,
                     linear_tol=LINEAR_TOL, mg_u=True, mg_c=True,
                     precondition_precision="fp64"):
    """Return a dictionary with the structure of the counted kernels; four outer tolerances are fixed at 1e-9 and the two MG switches change only the preconditioner."""
    if linear_tol is None or float(linear_tol) != LINEAR_TOL:
        raise ValueError("Stage3 requires the fixed relative linear tolerance 1e-9")
    if not isinstance(mg_u, bool) or not isinstance(mg_c, bool):
        raise TypeError("mg_u and mg_c must be bool")
    if precondition_precision not in ("fp64", "fp32"):
        raise ValueError("precondition_precision must be 'fp64' or 'fp32'")
    base = build_diagonal_kernels(n, a, notch, hydrogen_left, linear_tol=LINEAR_TOL)
    result = dict(base)
    free_u = base["free_u"]
    node_mask = base["active_nodes"].astype(jnp.float64)
    crack_nodes = base["crack_nodes"]
    free_c = (base["active_nodes"] & ~crack_nodes).astype(jnp.float64)

    def residual(operator, solution, rhs):
        # As in the counted kernels: true residual of the original FP64 operator, evaluated before clipping c or projecting d.
        return jnp.linalg.norm(operator(solution) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

    if mg_u:
        displacement_mg = build_multigrid(n, components=2, precision=precondition_precision)

        @jax.jit
        def solve_u(d, s, u0):
            matrix, rhs, initial, _ = base["prepare_u"](d, s, u0)
            operator = lambda value: base["matvec_u"](matrix, value)
            # The hierarchy depends only on the current Ke; it is fixed within one CG solve, independent of residual or iteration count.
            hierarchy = displacement_mg["setup"](matrix, free_u)
            precondition = lambda value: displacement_mg["apply"](hierarchy, value)
            correction, k, breakdown = cg_counted(
                operator, rhs, x0=initial, tol=LINEAR_TOL, atol=0.0,
                maxiter=10000, M=precondition,
            )
            boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
            return boundary + free_u * correction, residual(operator, correction, rhs), k, breakdown

        result["solve_u"] = solve_u

    if mg_c:
        concentration_mg = build_multigrid(n, components=1, precision=precondition_precision)
        zeros = jnp.zeros_like(node_mask)
        # With zero stress gradient the original prepare_c gives exactly D_H*gradient + 1e-14*mass.
        # cb affects only the right-hand side and boundary values; only Ke is taken here, keeping the original free_c with the Dirichlet notch interior.
        diffusion_matrix, _, _, _ = base["prepare_c"](zeros, 1.0, zeros)
        diffusion_hierarchy = concentration_mg["setup"](diffusion_matrix, free_c)

        @partial(jax.jit, static_argnames=("clip",))
        def solve_c(sigma_node, cb, c0, clip=True):
            matrix, rhs, initial, _ = base["prepare_c"](sigma_node, cb, c0)
            # The drift matrix stays in the outer operator; the fixed diffusion hierarchy is used only as the BiCGStab preconditioner M.
            operator = lambda value: base["matvec_c"](matrix, value)
            precondition = lambda value: concentration_mg["apply"](diffusion_hierarchy, value)
            correction, k, breakdown = bicgstab_counted(
                operator, rhs, x0=initial, tol=LINEAR_TOL, atol=0.0,
                maxiter=10000, M=precondition,
            )
            scale = jnp.maximum(cb, 1e-30)
            boundary = crack_nodes.astype(jnp.float64) * jnp.where(cb > 0.0, 1.0, 0.0)
            concentration = node_mask * scale * (boundary + free_c * correction)
            if clip:
                concentration = jnp.clip(concentration, 0.0, 4.0 * jnp.maximum(cb, 0.0))
            return concentration, residual(operator, correction, rhs), k, breakdown

        result["solve_c"] = solve_c

    return result
