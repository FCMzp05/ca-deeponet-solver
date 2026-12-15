"""Right-preconditioned restarted GMRES with a bounded residual history."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular


RESTART = 60
MAXITER = 3000
CYCLES = MAXITER // RESTART


def empty_gmres_telemetry():
    return (jnp.bool_(False), jnp.int64(0), jnp.zeros(6, dtype=jnp.float64),
            jnp.zeros(MAXITER, dtype=jnp.float64), jnp.full((CYCLES+1, 2), -1., dtype=jnp.float64))


def right_gmres(operator, precondition, rhs, initial, tol):
    """Arnoldi on A(Mv); update the original variable with the stored Mv and check the residual of the original system."""
    shape = rhs.shape
    n = rhs.size
    b = rhs.reshape(n)
    x0 = initial.reshape(n)
    scale = jnp.maximum(jnp.linalg.norm(b), 1e-30)
    indices = jnp.arange(RESTART)
    precision = lax.Precision.HIGHEST

    def apply(x):
        return operator(x.reshape(shape)).reshape(n)

    def apply_preconditioner(x):
        return precondition(x.reshape(shape)).reshape(n)

    def true_residual(x):
        r = b-apply(x)
        return r, jnp.linalg.norm(r)

    def rotate_column(h, c, s, j):
        def rotate(i, column):
            u, v = column[i], column[i+1]
            return column.at[i].set(c[i]*u+s[i]*v).at[i+1].set(-s[i]*u+c[i]*v)

        return lax.fori_loop(0, j, rotate, h)

    def restart(carry):
        x, r, beta, total, cycle, _, estimates, true_history = carry
        basis = jnp.zeros((RESTART+1, n), dtype=b.dtype).at[0].set(r/beta)
        # The MG preconditioner uses FP32 internally; storing each column Mv avoids changing rounding on reconstruction.
        preconditioned = jnp.zeros((RESTART, n), dtype=b.dtype)
        upper = jnp.eye(RESTART, dtype=b.dtype)
        rotations = jnp.zeros((2, RESTART), dtype=b.dtype)
        g = jnp.zeros(RESTART+1, dtype=b.dtype).at[0].set(beta)

        def arnoldi_continue(data):
            return ~data[6]

        def arnoldi(data):
            basis, preconditioned, upper, rotations, g, j, _, _, estimates, _, _, _ = data
            z = apply_preconditioner(basis[j])
            w = apply(z)
            # Two Gram-Schmidt passes keep FP64 orthogonality; unfilled basis vectors stay zero.
            h1 = jnp.dot(basis, w, precision=precision)
            w = w-jnp.dot(h1, basis, precision=precision)
            h2 = jnp.dot(basis, w, precision=precision)
            w = w-jnp.dot(h2, basis, precision=precision)
            next_norm = jnp.linalg.norm(w)
            h = (h1+h2).at[j+1].set(next_norm)
            h = rotate_column(h, rotations[0], rotations[1], j)
            pivot = jnp.hypot(h[j], h[j+1])
            valid = jnp.isfinite(pivot) & (pivot > 0.)
            divisor = jnp.where(valid, pivot, 1.)
            c, s = jnp.where(valid, h[j]/divisor, 1.), jnp.where(valid, h[j+1]/divisor, 0.)
            rotations = rotations.at[:, j].set(jnp.stack((c, s)))
            g_j = g[j]
            g = g.at[j].set(c*g_j).at[j+1].set(-s*g_j)
            upper_column = jnp.where(indices < j, h[:RESTART], 0.).at[j].set(pivot)
            upper = upper.at[:, j].set(jnp.where(valid, upper_column, upper[:, j]))
            preconditioned = preconditioned.at[j].set(jnp.where(valid, z, 0.))
            has_next = valid & jnp.isfinite(next_norm) & (next_norm > 0.)
            basis = basis.at[j+1].set(jnp.where(has_next, w/jnp.where(has_next, next_norm, 1.), 0.))
            estimate = jnp.where(valid, jnp.abs(g[j+1])/scale, jnp.inf)
            estimates = estimates.at[total+j].set(estimate)
            at_end = (j+1 == RESTART) | (total+j+1 == MAXITER) | ~has_next

            def check_candidate():
                known = j+valid.astype(j.dtype)
                projected_rhs = jnp.where(indices < known, g[:RESTART], 0.)
                coefficients = solve_triangular(upper, projected_rhs, lower=False)
                candidate = x+jnp.dot(coefficients, preconditioned, precision=precision)
                residual, norm = true_residual(candidate)
                return candidate, residual, norm

            candidate, residual, norm = lax.cond(at_end | (estimate <= tol), check_candidate,
                                                  lambda: (x, r, beta))
            stop = at_end | (norm/scale <= tol) | ~jnp.isfinite(norm)
            return (basis, preconditioned, upper, rotations, g, j+1, stop, has_next,
                    estimates, candidate, residual, norm)

        _, _, _, _, _, niter, _, has_next, estimates, x, r, beta = lax.while_loop(
            arnoldi_continue, arnoldi, (basis, preconditioned, upper, rotations, g, jnp.int64(0),
                                      jnp.bool_(False), jnp.bool_(True), estimates, x, r, beta))
        total, cycle = total+niter, cycle+1
        true_history = true_history.at[cycle].set(jnp.stack((total, beta/scale)))
        return x, r, beta, total, cycle, has_next, estimates, true_history

    def needs_restart(carry):
        _, _, norm, total, _, has_next, _, _ = carry
        return (total < MAXITER) & has_next & jnp.isfinite(norm) & (norm/scale > tol)

    r0, beta0 = true_residual(x0)
    _, _, _, estimates, true_history = empty_gmres_telemetry()
    true_history = true_history.at[0].set(jnp.stack((0., beta0/scale)))
    x, r, beta, total, _, _, estimates, true_history = lax.while_loop(
        needs_restart, restart, (x0, r0, beta0, jnp.int64(0), jnp.int64(0), jnp.bool_(True), estimates, true_history))
    norms = jnp.stack((beta0, jnp.linalg.norm(apply_preconditioner(r0)),
                       beta, jnp.linalg.norm(apply_preconditioner(r))))
    return x.reshape(shape), beta/scale, total, norms, estimates, true_history


def recover_with_gmres(operator, precondition, rhs, initial, bicgstab_result, tol):
    """Keep the BiCGStab result if its true residual passes, otherwise fall back from the original linear initial guess."""
    correction, residual, count, code = bicgstab_result

    def fallback():
        value, actual, iterations, norms, estimates, true_history = right_gmres(
            operator, precondition, rhs, initial, tol)
        passed = jnp.isfinite(actual) & (actual <= tol)
        failure = jnp.where(code != 0, code, -12)
        new_code = jnp.where(passed, 0, failure)
        total = jnp.where(passed, jnp.maximum(count, 0)+iterations, failure)
        metrics = jnp.concatenate((norms, jnp.stack((residual, code))))
        return value, actual, total, new_code, (jnp.bool_(True), iterations, metrics, estimates, true_history)

    failed = (code != 0) | ~jnp.isfinite(residual) | (residual > tol)
    return lax.cond(failed, fallback, lambda: (*bicgstab_result, empty_gmres_telemetry()))
