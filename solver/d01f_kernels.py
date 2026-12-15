"""Frozen linear-solver configuration and regular-grid multigrid hierarchy."""

from functools import partial

from d01e_counted import build_counted_kernels as build_diagonal_kernels, bicgstab_counted, cg_counted, jax, jnp
from d01e_mg import build_multigrid
from d01e_mg_kernels import LINEAR_TOL


# Each level still halves. N=512 keeps the seven-level structure; N=768 adds one level and keeps a 6x6 coarse grid.
MG_COARSE_N = {384: 6, 512: 8, 768: 6}


def build_grid_kernels(n, a):
    """Return a kernel dictionary with the structure of the multigrid kernels."""
    if n not in MG_COARSE_N:
        raise ValueError("D01f requires N in (384, 512, 768)")
    coarse_n = MG_COARSE_N[n]
    base = build_diagonal_kernels(n, a, linear_tol=LINEAR_TOL)
    free_u = base["free_u"]
    node_mask = base["active_nodes"].astype(jnp.float64)
    crack_nodes = base["crack_nodes"]
    free_c = (base["active_nodes"] & ~crack_nodes).astype(jnp.float64)

    def residual(operator, solution, rhs):
        # The true residual uses the original FP64 operator, evaluated before concentration clipping.
        return jnp.linalg.norm(operator(solution) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

    displacement_mg = build_multigrid(n, components=2, coarse_n=coarse_n, precision="fp32")

    @jax.jit
    def solve_u(d, s, u0):
        matrix, rhs, initial, _ = base["prepare_u"](d, s, u0)
        operator = lambda value: base["matvec_u"](matrix, value)
        hierarchy = displacement_mg["setup"](matrix, free_u)
        precondition = lambda value: displacement_mg["apply"](hierarchy, value)
        correction, k, breakdown = cg_counted(
            operator, rhs, x0=initial, tol=LINEAR_TOL, atol=0.0,
            maxiter=10000, M=precondition,
        )
        boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
        return boundary + free_u * correction, residual(operator, correction, rhs), k, breakdown

    concentration_mg = build_multigrid(n, components=1, coarse_n=coarse_n, precision="fp32")
    zeros = jnp.zeros_like(node_mask)
    # Preconditioned on the constant-diffusion hierarchy; the outer operator keeps the original drift term.
    diffusion_matrix, _, _, _ = base["prepare_c"](zeros, 1.0, zeros)
    diffusion_hierarchy = concentration_mg["setup"](diffusion_matrix, free_c)

    @partial(jax.jit, static_argnames=("clip",))
    def solve_c(sigma_node, cb, c0, clip=True):
        matrix, rhs, initial, _ = base["prepare_c"](sigma_node, cb, c0)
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

    return dict(base, solve_u=solve_u, solve_c=solve_c)
