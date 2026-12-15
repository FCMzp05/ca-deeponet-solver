#!/usr/bin/env python3
"""Q4 GPU kernels for hydrogen-assisted phase-field fracture; the equations match the Julia reference implementation."""

from functools import partial

from d01_q4 import gather, scatter
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab, cg


E = 210000.0
NU = 0.3
LAMBDA = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E / (2.0 * (1.0 + NU))
K_BULK = LAMBDA + 2.0 * MU / 3.0
GC0 = 2.7
L0 = 0.01
KAPPA = 1e-5
CH_ENV = 5.5e-6
D_H = 0.0127
V_H = 2000.0
R_GAS = 8.314
TEMPERATURE = 300.0
DELTA_GB = 30000.0
CHI = 0.89
BETA = V_H / (R_GAS * 1e3 * TEMPERATURE)


@jax.jit
def hydrogen_factor(c_mean):
    theta = c_mean / (c_mean + jnp.exp(-DELTA_GB / (R_GAS * TEMPERATURE)))
    return jnp.clip(1.0 - CHI * theta, 0.0, 1.0)


def build_kernels(n, a=0.5, notch=True, hydrogen_left=False):
    if n < 2 or not 0.0 < a < 1.0:
        raise ValueError("Require N >= 2 and 0 < a < 1")
    h = 1.0 / n
    axis = jnp.linspace(0.0, 1.0, n + 1, dtype=jnp.float64)
    x, y = jnp.meshgrid(axis, axis, indexing="xy")
    xc = 0.5 * (x[:-1, :-1] + x[1:, 1:])
    yc = 0.5 * (y[:-1, :-1] + y[1:, 1:])
    void = (xc < a) & (jnp.abs(yc - 0.5) < 0.01) if notch else jnp.zeros((n, n), dtype=bool)
    active = ~void
    active_float = active.astype(jnp.float64)
    corners_one = jnp.ones((1, 1, 4), dtype=jnp.float64)
    active_nodes = scatter(active_float[..., None] * corners_one) > 0.0
    void_nodes = scatter(void[..., None] * corners_one) > 0.0
    # Production boundaries contain only nodes where the void meets material; the rectangular analytic check uses the left edge separately.
    crack_nodes = (x == 0.0) & active_nodes if hydrogen_left else void_nodes & active_nodes
    node_mask = active_nodes.astype(jnp.float64)
    free_c = (active_nodes & ~crack_nodes).astype(jnp.float64)
    free_u = jnp.broadcast_to(node_mask[..., None], (n + 1, n + 1, 2))
    free_u = free_u.at[0, :, :].set(0.0).at[-1, :, 1].set(0.0)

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

    def displacement_matrix(d):
        dq = jnp.einsum("qa,...a->...q", shape, gather(d))
        g = (1.0 - dq)**2 + KAPPA
        return active_float[..., None, None] * jnp.einsum("...q,qab->...ab", g, stiffness_q)

    def displacement_apply(matrix, u):
        local = jnp.einsum("...ab,...b->...a", matrix, gather(u).reshape(n, n, 8))
        return scatter(local.reshape(n, n, 4, 2))

    def relative_residual(operator, solution, rhs):
        return jnp.linalg.norm(operator(solution) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

    @jax.jit
    def strain(u):
        # The third component is the engineering shear strain gamma_xy = 2*epsilon_xy.
        return jnp.einsum("qia,...a->...qi", bmat, gather(u).reshape(n, n, 8))

    @jax.jit
    def apply_u(u, d):
        return displacement_apply(displacement_matrix(d), u)

    @jax.jit
    def solve_u(d, s, u0):
        matrix = displacement_matrix(d)
        boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
        rhs = -free_u * displacement_apply(matrix, boundary)
        diagonal = free_u * scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1).reshape(n, n, 4, 2)) + 1.0 - free_u

        def operator(value):
            return free_u * displacement_apply(matrix, free_u * value) + (1.0 - free_u) * value

        correction, _ = cg(operator, rhs, x0=free_u * u0, tol=1e-12, atol=0.0,
                           maxiter=10000, M=lambda r: r / diagonal)
        return boundary + free_u * correction, relative_residual(operator, correction, rhs)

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
    def project(cell_values, initial):
        # L2 projection with the consistent mass matrix; nodes not connected to material get an identity row fixed to zero.
        matrix = active_float[..., None, None] * mass
        rhs = scatter((active_float * cell_values)[..., None] * load_shape)
        diagonal = scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - node_mask

        def operator(value):
            return scalar_apply(matrix, node_mask * value) + (1.0 - node_mask) * value

        projected, _ = cg(operator, rhs, x0=node_mask * initial, tol=1e-12,
                          atol=0.0, maxiter=1000, M=lambda r: r / diagonal)
        return node_mask * projected, relative_residual(operator, projected, rhs)

    @partial(jax.jit, static_argnames=("clip",))
    def solve_c(sigma_node, cb, c0, clip=True):
        sigma_local = gather(sigma_node)
        sigma_x = jnp.einsum("qa,...a->...q", gx, sigma_local)
        sigma_y = jnp.einsum("qa,...a->...q", gy, sigma_local)
        # Rows are test functions, columns are concentration; the drift term is -D*beta*N_b*grad(sigma).grad(N_a).
        drift = weight * (jnp.einsum("qa,...q,qb->...ab", gx, sigma_x, shape)
                          + jnp.einsum("qa,...q,qb->...ab", gy, sigma_y, shape))
        matrix = active_float[..., None, None] * (D_H * gradient - D_H * BETA * drift + 1e-14 * mass)
        # Solve for c/cb so the concentration magnitude does not affect the stopping criterion; cb=0 keeps zero concentration.
        scale = jnp.maximum(cb, 1e-30)
        boundary = crack_nodes.astype(jnp.float64) * jnp.where(cb > 0.0, 1.0, 0.0)
        rhs = -free_c * scalar_apply(matrix, boundary)
        diagonal = free_c * scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - free_c
        diagonal = jnp.where(jnp.abs(diagonal) > 1e-30, diagonal, 1.0)

        def operator(value):
            return free_c * scalar_apply(matrix, free_c * value) + (1.0 - free_c) * value

        correction, _ = bicgstab(operator, rhs, x0=free_c * c0 / scale,
                                 tol=1e-13, atol=0.0, maxiter=10000, M=lambda r: r / diagonal)
        residual = relative_residual(operator, correction, rhs)
        concentration = node_mask * scale * (boundary + free_c * correction)
        if clip:
            concentration = jnp.clip(concentration, 0.0, 4.0 * jnp.maximum(cb, 0.0))
        return concentration, residual

    @jax.jit
    def solve_d(history, factor, d0):
        matrix = active_float[..., None, None] * (
            (factor * GC0 / L0 + 2.0 * history)[..., None, None] * mass
            + (factor * GC0 * L0)[..., None, None] * gradient)
        rhs = scatter((active_float * 2.0 * history)[..., None] * load_shape)
        diagonal = scatter(jnp.diagonal(matrix, axis1=-2, axis2=-1)) + 1.0 - node_mask

        def operator(value):
            return scalar_apply(matrix, node_mask * value) + (1.0 - node_mask) * value

        trial, _ = cg(operator, rhs, x0=node_mask * d0, tol=1e-12,
                      atol=0.0, maxiter=5000, M=lambda r: r / diagonal)
        residual = relative_residual(operator, trial, rhs)
        # d0 is the current staggered state; the caller rolls back the whole step when a load step is rejected.
        damage = node_mask * jnp.clip(jnp.maximum(trial, d0), 0.0, 1.0)
        return damage, residual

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

    return {
        "active": active, "active_nodes": active_nodes, "crack_nodes": crack_nodes,
        "x": x, "y": y, "free_u": free_u,
        "solve_u": solve_u, "solve_c": solve_c, "solve_d": solve_d,
        "update_fields": update_fields, "project": project, "reaction": reaction,
        "strain": strain, "apply_u": apply_u,
    }
