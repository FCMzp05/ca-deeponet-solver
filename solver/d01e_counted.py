# Copyright 2020 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Counted Krylov solvers with identical arithmetic; default tolerances are unchanged and the iteration count k is also returned."""

from functools import partial
import math

from d01_q4 import gather, scatter
from d01c_kernels import (
    BETA, D_H, GC0, KAPPA, L0, LAMBDA, MU,
    build_kernels as build_standard_kernels,
)
import jax
import jax.numpy as jnp
from jax import lax
from jax._src.scipy.sparse import linalg as _jax_linalg


if jax.__version__ != "0.11.0":
    raise RuntimeError("Counted replay requires the audited JAX 0.11.0 implementation")

# Source: jax/_src/scipy/sparse/linalg.py (_cg_solve / _bicgstab_solve) of the installed JAX.
# https://github.com/jax-ml/jax/blob/jax-v0.11.0/jax/_src/scipy/sparse/linalg.py
# SHA256 of that source file: 7086241a5f809a0dd0fa74dac3c437cf3f93ceee92d3c92418f1acb54a66d69d.
# These internal helpers keep the original HIGHEST dot-product precision, tree structure and dtype casting.
_vdot_real_tree = _jax_linalg._vdot_real_tree
_vdot_tree = _jax_linalg._vdot_tree
_add = _jax_linalg._add
_sub = _jax_linalg._sub
_mul = _jax_linalg._mul
_identity = _jax_linalg._identity
tree_leaves = _jax_linalg.tree_leaves
tree_map = _jax_linalg.tree_map
dtypes = _jax_linalg.dtypes
lax_internal = _jax_linalg.lax_internal


def cg_counted(A, b, x0=None, *, maxiter, tol=1e-5, atol=0.0, M=_identity):
    bs = _vdot_real_tree(b, b)
    atol2 = jnp.maximum(jnp.square(tol) * bs, jnp.square(atol))

    def cond_fun(value):
        _, r, gamma, _, k = value
        rs = gamma.real if M is _identity else _vdot_real_tree(r, r)
        return (rs > atol2) & (k < maxiter)

    def body_fun(value):
        x, r, gamma, p, k = value
        Ap = A(p)
        alpha = gamma / _vdot_real_tree(p, Ap).astype(dtype)
        x_ = _add(x, _mul(alpha, p))
        r_ = _sub(r, _mul(alpha, Ap))
        z_ = M(r_)
        gamma_ = _vdot_real_tree(r_, z_).astype(dtype)
        beta_ = gamma_ / gamma
        p_ = _add(z_, _mul(beta_, p))
        return x_, r_, gamma_, p_, k + 1

    r0 = _sub(b, A(x0))
    p0 = z0 = M(r0)
    dtype = dtypes.result_type(*tree_leaves(p0))
    gamma0 = _vdot_real_tree(r0, z0).astype(dtype)
    initial_value = (x0, r0, gamma0, p0, 0)
    final_value = lax.while_loop(cond_fun, body_fun, initial_value)
    # The original returns only final_value[0]; here k, which already enters the loop condition, is also returned.
    return final_value[0], final_value[-1], jnp.zeros_like(final_value[-1])


def bicgstab_counted(A, b, x0=None, *, maxiter, tol=1e-5, atol=0.0, M=_identity, keep_valid=False):
    bs = _vdot_real_tree(b, b)
    atol2 = jnp.maximum(jnp.square(tol) * bs, jnp.square(atol))

    def cond_fun(value):
        x, r, *_, k = value
        rs = _vdot_real_tree(r, r)
        return (rs > atol2) & (k < maxiter) & (k >= 0)

    def body_fun(value):
        x, r, rhat, alpha, omega, rho, p, q, k = value
        rho_ = _vdot_tree(rhat, r)
        beta = rho_ / rho * alpha / omega
        p_ = _add(r, _mul(beta, _sub(p, _mul(omega, q))))
        phat = M(p_)
        q_ = A(phat)
        alpha_ = rho_ / _vdot_tree(rhat, q_)
        s = _sub(r, _mul(alpha_, q_))
        exit_early = _vdot_real_tree(s, s) < atol2
        shat = M(s)
        t = A(shat)
        omega_ = _vdot_tree(t, s) / _vdot_tree(t, t)
        x_ = tree_map(partial(jnp.where, exit_early),
                     _add(x, _mul(alpha_, phat)),
                     _add(x, _add(_mul(alpha_, phat), _mul(omega_, shat))))
        r_ = tree_map(partial(jnp.where, exit_early), s, _sub(s, _mul(omega_, t)))
        k_ = jnp.where((omega_ == 0) | (alpha_ == 0), -11, k + 1)
        k_ = jnp.where((rho_ == 0), -10, k_)
        return x_, r_, rhat, alpha_, omega_, rho_, p_, q_, k_

    r0 = _sub(b, A(x0))
    rho0 = alpha0 = omega0 = lax_internal._convert_element_type(
        1, *dtypes.lattice_result_type(*tree_leaves(b)))
    initial_value = (x0, r0, r0, alpha0, omega0, rho0, r0, r0, 0)
    if keep_valid:
        # A breakdown round may produce NaN or a trial value far from the solution; keep the input iterate and the count of that round.
        def body_with_previous(carry):
            current, _, _ = carry
            return body_fun(current), current[0], current[-1]

        final_value, previous_x, previous_k = lax.while_loop(
            lambda carry: cond_fun(carry[0]), body_with_previous, (initial_value, x0, 0))
        k = final_value[-1]
        solution = tree_map(partial(jnp.where, k < 0), previous_x, final_value[0])
        return solution, k, jnp.where(k < 0, k, 0), jnp.where(k < 0, previous_k, k)
    final_value = lax.while_loop(cond_fun, body_fun, initial_value)
    # The original encodes breakdown as negative k; the count is then unknown and the negative value is not read as a count.
    k = final_value[-1]
    return final_value[0], k, jnp.where(k < 0, k, 0)


def bicgstab_counted_restarting(A, b, x0, true_residual, *, maxiter, tol, M=_identity):
    """On breakdown of the hydrogen solve, fall back to the input iterate and rebuild the BiCGStab state from the new residual."""
    def solve(x):
        return bicgstab_counted(A, b, x, maxiter=maxiter, tol=tol, M=M, keep_valid=True)

    correction, _, initial_code, used = solve(x0)

    def restart_needed(carry):
        x, code, _, restarts = carry
        return lax.cond((code < 0) & (restarts < 3),
                        lambda: jnp.all(jnp.isfinite(x)), lambda: jnp.bool_(False))

    def restart(carry):
        x, _, used, restarts = carry
        x, _, code, count = solve(x)
        return x, code, used+count, restarts+1

    correction, code, used, restarts = lax.while_loop(
        restart_needed, restart, (correction, initial_code, used, jnp.int64(0)))
    residual = true_residual(correction)
    # A successful exit also verifies the true residual after restart; on mismatch the original breakdown code is kept.
    residual_failed = ~jnp.isfinite(residual) | (residual > tol)
    code = jnp.where((restarts > 0) & (code == 0) & residual_failed, initial_code, code)
    return correction, residual, jnp.where(code < 0, code, used), code, restarts


def build_counted_kernels(n, a=0.5, notch=True, hydrogen_left=False, *, linear_tol=None):
    """Return field, true residual, k and breakdown flag; the optional tolerance does not replace the true-residual acceptance gate of the driver."""
    if linear_tol is not None:
        linear_tol = float(linear_tol)
        if not math.isfinite(linear_tol) or linear_tol <= 0.0:
            raise ValueError("linear_tol must be a positive finite float")
    # Default values are unchanged; drivers reusing this kernel must verify accuracy independently.
    u_tol = projection_tol = d_tol = 1e-12 if linear_tol is None else linear_tol
    c_tol = 1e-13 if linear_tol is None else linear_tol
    standard = build_standard_kernels(n, a, notch, hydrogen_left)
    active_float = standard["active"].astype(jnp.float64)
    node_mask = standard["active_nodes"].astype(jnp.float64)
    crack_nodes = standard["crack_nodes"]
    free_c = (standard["active_nodes"] & ~crack_nodes).astype(jnp.float64)
    free_u = standard["free_u"]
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
        boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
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
        boundary = jnp.zeros_like(u0).at[-1, :, 1].set(s)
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
