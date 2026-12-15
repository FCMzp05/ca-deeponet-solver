"""Q4 geometry with an oblique notch and the frozen solver kernels.

The field kernels, counted wrappers and MG builders originally captured a horizontal geometry in their closures.
The local builders below keep the original discrete arithmetic and add the analytic mask and mixed-mode constraints; the iterative algorithms are still imported from the original modules.
"""

from functools import partial
import math

from d01_q4 import gather, scatter
from d01c_kernels import BETA, D_H, GC0, KAPPA, K_BULK, L0, LAMBDA, MU
from d01e_counted import bicgstab_counted, bicgstab_counted_restarting, cg_counted, jax, jnp
from d01e_mg import build_multigrid
from d01e_mg_kernels import LINEAR_TOL
from d01f_kernels import MG_COARSE_N


def notch_mask(x, y, a, psi):
    xc = 0.5 * (x[:-1, :-1] + x[1:, 1:])
    yc = 0.5 * (y[:-1, :-1] + y[1:, 1:])
    if psi == 0.0:
        return (xc < a) & (jnp.abs(yc - 0.5) < 0.01)
    theta = math.radians(psi)
    cosine, sine = math.cos(theta), math.sin(theta)
    dx, dy = xc - a, yc - 0.5
    t = -dx*cosine - dy*sine
    p = jnp.abs(dx*sine - dy*cosine)
    return (t > 0.0) & (p < 0.01)


def build_angled_physics(n, a, psi, symmetric, *, gamma=None):
    if n < 2 or not 0.0 < a < 1.0:
        raise ValueError("Require N >= 2 and 0 < a < 1")
    if gamma is not None and (symmetric or not math.isfinite(gamma)):
        raise ValueError("Shear requires finite gamma and the standard bottom clamp")
    h = 1.0 / n
    axis = jnp.linspace(0.0, 1.0, n + 1, dtype=jnp.float64)
    x, y = jnp.meshgrid(axis, axis, indexing="xy")
    void = notch_mask(x, y, a, psi)
    active = ~void
    active_float = active.astype(jnp.float64)
    corners_one = jnp.ones((1, 1, 4), dtype=jnp.float64)
    active_nodes = scatter(active_float[..., None] * corners_one) > 0.0
    void_nodes = scatter(void[..., None] * corners_one) > 0.0
    # Hydrogen boundary values are still applied only at nodes where the void meets material.
    crack_nodes = void_nodes & active_nodes
    node_mask = active_nodes.astype(jnp.float64)
    free_u = jnp.broadcast_to(node_mask[..., None], (n + 1, n + 1, 2))
    if symmetric:
        # The centre node of the even mesh is invariant under y -> 1-y; the single ux constraint only removes rigid-body translation.
        free_u = free_u.at[0, :, 1].set(0.0).at[-1, :, 1].set(0.0)
        free_u = free_u.at[n//2, n//2, 0].set(0.0)
    else:
        free_u = free_u.at[0, :, :].set(0.0).at[-1, :, 1].set(0.0)
    if gamma is not None:
        free_u = free_u.at[-1, :, 0].set(0.0)

    def boundary_u(s, u0):
        boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
        if gamma is not None:
            boundary = boundary.at[-1, :, 0].set(gamma*s)
        return boundary

    corners = jnp.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], dtype=jnp.float64)
    q = corners / jnp.sqrt(3.0)
    shape = (1.0 + q[:, 0, None] * corners[None, :, 0]) * (
        1.0 + q[:, 1, None] * corners[None, :, 1]) / 4.0
    gx = corners[None, :, 0] * (1.0 + q[:, 1, None] * corners[None, :, 1]) / (2.0 * h)
    gy = corners[None, :, 1] * (1.0 + q[:, 0, None] * corners[None, :, 0]) / (2.0 * h)
    zero = jnp.zeros_like(gx)
    bmat = jnp.stack((jnp.stack((gx, zero), -1), jnp.stack((zero, gy), -1),
                      jnp.stack((gy, gx), -1)), axis=1).reshape(4, 3, 8)
    constitutive = jnp.array([[LAMBDA + 2.0 * MU, LAMBDA, 0.0],
                             [LAMBDA, LAMBDA + 2.0 * MU, 0.0],
                             [0.0, 0.0, MU]], dtype=jnp.float64)
    weight = h * h / 4.0
    stiffness_q = weight * jnp.einsum("qia,ij,qjb->qab", bmat, constitutive, bmat)

    def displacement_matrix(d):
        dq = jnp.einsum("qa,...a->...q", shape, gather(d))
        g = (1.0 - dq)**2 + KAPPA
        return active_float[..., None, None] * jnp.einsum("...q,qab->...ab", g, stiffness_q)

    def displacement_apply(matrix, u):
        local = jnp.einsum("...ab,...b->...a", matrix, gather(u).reshape(n, n, 8))
        return scatter(local.reshape(n, n, 4, 2))

    @jax.jit
    def strain(u):
        # The third component is the engineering shear strain gamma_xy = 2*epsilon_xy.
        return jnp.einsum("qia,...a->...qi", bmat, gather(u).reshape(n, n, 8))

    @jax.jit
    def apply_u(u, d):
        return displacement_apply(displacement_matrix(d), u)

    def stress_components(eps, dq):
        ex, ey, gamma = eps[..., 0], eps[..., 1], eps[..., 2]
        trace = ex + ey
        positive_volume = K_BULK * jnp.maximum(trace, 0.0)
        negative_volume = K_BULK * jnp.minimum(trace, 0.0)
        g = (1.0 - jnp.clip(dq, 0.0, 1.0))**2 + KAPPA
        # The reference output stress keeps the undegraded compressive volumetric term, distinct from the linear displacement matrix.
        sxx = g * (positive_volume + 2.0 * MU * (ex - trace / 3.0)) + negative_volume
        syy = g * (positive_volume + 2.0 * MU * (ey - trace / 3.0)) + negative_volume
        sxy = g * MU * gamma
        return sxx, syy, sxy

    @jax.jit
    def update_fields(u, d, history):
        eps = strain(u)
        dq = jnp.einsum("qa,...a->...q", shape, gather(d))
        sxx, syy, _ = stress_components(eps, dq)
        sigma_cell = active_float * jnp.mean((sxx + syy) / 3.0, axis=-1)
        ex, ey, gamma = eps[..., 0], eps[..., 1], eps[..., 2]
        trace = ex + ey
        dev2 = ((ex - trace / 3.0)**2 + (ey - trace / 3.0)**2
                + (trace / 3.0)**2 + 0.5 * gamma**2)
        psi = 0.5 * K_BULK * jnp.maximum(trace, 0.0)**2 + MU * dev2
        history_new = active_float * jnp.maximum(history, jnp.max(psi, axis=-1))
        return sigma_cell, history_new

    @jax.jit
    def reaction(u, d):
        xi = jnp.array([-1.0, 1.0]) / jnp.sqrt(3.0)
        edge_shape = jnp.stack((jnp.zeros_like(xi), jnp.zeros_like(xi),
                                (1.0 + xi) / 2.0, (1.0 - xi) / 2.0), axis=1)
        edge_gx = jnp.broadcast_to(jnp.array([0.0, 0.0, float(n), -float(n)]), (2, 4))
        edge_gy = n * jnp.stack((-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi), axis=1) / 2.0
        ue = gather(u)[-1]
        grad_x = jnp.einsum("qa,eac->eqc", edge_gx, ue)
        grad_y = jnp.einsum("qa,eac->eqc", edge_gy, ue)
        eps = jnp.stack((grad_x[..., 0], grad_y[..., 1], grad_x[..., 1] + grad_y[..., 0]), axis=-1)
        dq = jnp.einsum("qa,ea->eq", edge_shape, gather(d)[-1])
        _, syy, sxy = stress_components(eps, dq)
        traction = jnp.stack((sxy, syy), axis=-1)
        integrated = jnp.sum(active_float[-1, :, None, None] * traction, axis=(0, 1)) / (2.0 * n)
        internal = apply_u(u, d)
        return integrated, jnp.sum(internal[-1], axis=0), jnp.sum(internal[0], axis=0)

    physics = {
        "active": active, "active_nodes": active_nodes, "crack_nodes": crack_nodes,
        "x": x, "y": y, "free_u": free_u, "boundary_u": boundary_u,
        "update_fields": update_fields, "reaction": reaction,
        "strain": strain, "apply_u": apply_u,
    }
    if gamma is not None:
        # Cell centres of the nearest row take the shorter distance to the corners on both sides; top and bottom rows share the same vertical distance.
        xc = (jnp.arange(n, dtype=jnp.float64)+0.5)*h
        eligible = jnp.minimum(xc, 1.0-xc)**2 + (0.5*h)**2 >= 0.1**2

        @jax.jit
        def horizontal_edge_damage(d):
            bottom = 0.25*(d[0, :-1] + d[0, 1:] + d[1, :-1] + d[1, 1:])
            top = 0.25*(d[-2, :-1] + d[-2, 1:] + d[-1, :-1] + d[-1, 1:])
            return jnp.stack((jnp.max(jnp.where(eligible & active[-1], top, 0.0)),
                              jnp.max(jnp.where(eligible & active[0], bottom, 0.0))))

        physics["horizontal_edge_damage"] = horizontal_edge_damage
    return physics


def build_angled_diagonal(n, a, psi, symmetric=False, *, linear_tol=LINEAR_TOL, gamma=None):
    """Return field, true residual, k and breakdown flag; the optional tolerance does not replace the true-residual acceptance gate of the driver."""
    if linear_tol is not None:
        linear_tol = float(linear_tol)
        if not math.isfinite(linear_tol) or linear_tol <= 0.0:
            raise ValueError("linear_tol must be a positive finite float")
    # Default values are unchanged; drivers reusing this kernel must verify accuracy independently.
    u_tol = projection_tol = d_tol = 1e-12 if linear_tol is None else linear_tol
    c_tol = 1e-13 if linear_tol is None else linear_tol
    standard = build_angled_physics(n, a, psi, symmetric, gamma=gamma)
    active_float = standard["active"].astype(jnp.float64)
    node_mask = standard["active_nodes"].astype(jnp.float64)
    crack_nodes = standard["crack_nodes"]
    free_c = (standard["active_nodes"] & ~crack_nodes).astype(jnp.float64)
    free_u = standard["free_u"]
    boundary_u = standard["boundary_u"]
    h = 1.0 / n
    corners = jnp.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], dtype=jnp.float64)
    q = corners / jnp.sqrt(3.0)
    shape = (1.0 + q[:, 0, None] * corners[None, :, 0]) * (
        1.0 + q[:, 1, None] * corners[None, :, 1]) / 4.0
    gx = corners[None, :, 0] * (1.0 + q[:, 1, None] * corners[None, :, 1]) / (2.0 * h)
    gy = corners[None, :, 1] * (1.0 + q[:, 0, None] * corners[None, :, 0]) / (2.0 * h)
    zero = jnp.zeros_like(gx)
    bmat = jnp.stack((jnp.stack((gx, zero), -1), jnp.stack((zero, gy), -1),
                      jnp.stack((gy, gx), -1)), axis=1).reshape(4, 3, 8)
    constitutive = jnp.array([[LAMBDA + 2.0 * MU, LAMBDA, 0.0],
                             [LAMBDA, LAMBDA + 2.0 * MU, 0.0],
                             [0.0, 0.0, MU]], dtype=jnp.float64)
    weight = h * h / 4.0
    stiffness_q = weight * jnp.einsum("qia,ij,qjb->qab", bmat, constitutive, bmat)
    mass = weight * (shape.T @ shape)
    gradient = weight * (gx.T @ gx + gy.T @ gy)
    load_shape = weight * jnp.sum(shape, axis=0)

    def scalar_apply(matrix, field):
        return scatter(jnp.einsum("...ab,...b->...a", matrix, gather(field)))

    def displacement_apply(matrix, u):
        local = jnp.einsum("...ab,...b->...a", matrix, gather(u).reshape(n, n, 8))
        return scatter(local.reshape(n, n, 4, 2))

    def matvec_u(matrix, value):
        return free_u * displacement_apply(matrix, free_u * value) + (1.0 - free_u) * value

    def matvec_c(matrix, value):
        return free_c * scalar_apply(matrix, free_c * value) + (1.0 - free_c) * value

    def matvec_scalar(matrix, value):
        return scalar_apply(matrix, node_mask * value) + (1.0 - node_mask) * value

    def residual(operator, solution, rhs):
        return jnp.linalg.norm(operator(solution) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

    def prepare_u(d, s, u0):
        dq = jnp.einsum("qa,...a->...q", shape, gather(d))
        g = (1.0 - dq)**2 + KAPPA
        matrix = active_float[..., None, None] * jnp.einsum("...q,qab->...ab", g, stiffness_q)
        boundary = boundary_u(s, u0)
        rhs = -free_u * displacement_apply(matrix, boundary)
        diagonal = free_u * scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1).reshape(n, n, 4, 2)) + 1.0 - free_u
        return matrix, rhs, free_u * u0, diagonal

    def prepare_project(cell_values, initial):
        matrix = active_float[..., None, None] * mass
        rhs = scatter((active_float * cell_values)[..., None] * load_shape)
        diagonal = scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - node_mask
        return matrix, rhs, node_mask * initial, diagonal

    def prepare_c(sigma_node, cb, c0):
        sigma_local = gather(sigma_node)
        sigma_x = jnp.einsum("qa,...a->...q", gx, sigma_local)
        sigma_y = jnp.einsum("qa,...a->...q", gy, sigma_local)
        drift = weight * (jnp.einsum("qa,...q,qb->...ab", gx, sigma_x, shape)
                          + jnp.einsum("qa,...q,qb->...ab", gy, sigma_y, shape))
        matrix = active_float[..., None, None] * (D_H * gradient - D_H * BETA * drift + 1e-14 * mass)
        scale = jnp.maximum(cb, 1e-30)
        boundary = crack_nodes.astype(jnp.float64) * jnp.where(cb > 0.0, 1.0, 0.0)
        rhs = -free_c * scalar_apply(matrix, boundary)
        diagonal = free_c * scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - free_c
        diagonal = jnp.where(jnp.abs(diagonal) > 1e-30, diagonal, 1.0)
        return matrix, rhs, free_c * c0 / scale, diagonal

    def prepare_d(history, factor, d0):
        matrix = active_float[..., None, None] * (
            (factor * GC0 / L0 + 2.0 * history)[..., None, None] * mass
            + (factor * GC0 * L0)[..., None, None] * gradient)
        rhs = scatter((active_float * 2.0 * history)[..., None] * load_shape)
        diagonal = scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - node_mask
        return matrix, rhs, node_mask * d0, diagonal

    @jax.jit
    def solve_u(d, s, u0):
        matrix, rhs, initial, diagonal = prepare_u(d, s, u0)
        operator = lambda value: matvec_u(matrix, value)
        correction, k, breakdown = cg_counted(operator, rhs, x0=initial, tol=u_tol,
                                               atol=0.0, maxiter=10000, M=lambda r: r / diagonal)
        boundary = boundary_u(s, u0)
        return boundary + free_u * correction, residual(operator, correction, rhs), k, breakdown

    @jax.jit
    def project(cell_values, initial):
        matrix, rhs, x0, diagonal = prepare_project(cell_values, initial)
        operator = lambda value: matvec_scalar(matrix, value)
        projected, k, breakdown = cg_counted(operator, rhs, x0=x0, tol=projection_tol,
                                              atol=0.0, maxiter=1000, M=lambda r: r / diagonal)
        return node_mask * projected, residual(operator, projected, rhs), k, breakdown

    @partial(jax.jit, static_argnames=("clip",))
    def solve_c(sigma_node, cb, c0, clip=True):
        matrix, rhs, initial, diagonal = prepare_c(sigma_node, cb, c0)
        operator = lambda value: matvec_c(matrix, value)
        correction, k, breakdown = bicgstab_counted(operator, rhs, x0=initial, tol=c_tol,
                                                     atol=0.0, maxiter=10000, M=lambda r: r / diagonal)
        scale = jnp.maximum(cb, 1e-30)
        boundary = crack_nodes.astype(jnp.float64) * jnp.where(cb > 0.0, 1.0, 0.0)
        concentration = node_mask * scale * (boundary + free_c * correction)
        if clip:
            concentration = jnp.clip(concentration, 0.0, 4.0 * jnp.maximum(cb, 0.0))
        return concentration, residual(operator, correction, rhs), k, breakdown

    @jax.jit
    def solve_d(history, factor, d0):
        matrix, rhs, initial, diagonal = prepare_d(history, factor, d0)
        operator = lambda value: matvec_scalar(matrix, value)
        trial, k, breakdown = cg_counted(operator, rhs, x0=initial, tol=d_tol,
                                         atol=0.0, maxiter=5000, M=lambda r: r / diagonal)
        damage = node_mask * jnp.clip(jnp.maximum(trial, d0), 0.0, 1.0)
        return damage, residual(operator, trial, rhs), k, breakdown

    result = dict(standard)
    result.update({
        "solve_u": solve_u, "project": project, "solve_c": solve_c, "solve_d": solve_d,
        "prepare_u": jax.jit(prepare_u), "prepare_project": jax.jit(prepare_project),
        "prepare_c": jax.jit(prepare_c), "prepare_d": jax.jit(prepare_d),
        "matvec_u": jax.jit(matvec_u), "matvec_c": jax.jit(matvec_c),
        "matvec_scalar": jax.jit(matvec_scalar),
    })
    return result


def build_grid_kernels(n, a, psi, *, symmetric=False, gamma=None, hydrogen_restarts=False, hydrogen_gmres=False):
    """Keep the two precision levels and the frozen V-cycle configuration."""
    if n not in (384, 512):
        raise ValueError("D03 requires N in (384, 512)")
    if hydrogen_gmres and not hydrogen_restarts:
        raise ValueError("The D05 GMRES fallback requires BiCGStab restarts")
    if hydrogen_gmres:
        from d05_gmres import recover_with_gmres
    coarse_n = MG_COARSE_N[n]
    base = build_angled_diagonal(n, a, psi, symmetric, gamma=gamma)
    free_u = base["free_u"]
    boundary_u = base["boundary_u"]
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
        boundary = boundary_u(s, u0)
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
        if hydrogen_restarts:
            correction, cr, k, breakdown, restarts = bicgstab_counted_restarting(
                operator, rhs, initial, lambda value: residual(operator, value, rhs),
                tol=LINEAR_TOL, maxiter=10000, M=precondition,
            )
        else:
            correction, k, breakdown = bicgstab_counted(
                operator, rhs, x0=initial, tol=LINEAR_TOL, atol=0.0,
                maxiter=10000, M=precondition,
            )
            cr = residual(operator, correction, rhs)
        if hydrogen_gmres:
            correction, cr, k, breakdown, gmres = recover_with_gmres(
                operator, precondition, rhs, initial, (correction, cr, k, breakdown), LINEAR_TOL)
        scale = jnp.maximum(cb, 1e-30)
        boundary = crack_nodes.astype(jnp.float64) * jnp.where(cb > 0.0, 1.0, 0.0)
        concentration = node_mask * scale * (boundary + free_c * correction)
        if clip:
            concentration = jnp.clip(concentration, 0.0, 4.0 * jnp.maximum(cb, 0.0))
        result = concentration, cr, k, breakdown
        if hydrogen_gmres:
            return *result, restarts, gmres
        return (*result, restarts) if hydrogen_restarts else result

    return dict(base, solve_u=solve_u, solve_c=solve_c)
