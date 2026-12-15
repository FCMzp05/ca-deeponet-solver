"""Blocked device-side staggered iterations, allowing wall-clock and crack-front checks between attempts."""

from d01_q4 import gather, jax, jnp


STAGGER_MAX = 8000
STAGGER_BLOCK = 50
FRONT_FIELDS = (
    "iteration", "eu", "ed", "ec", "max_d", "max_d_x", "max_d_y",
    "d50_xmin", "d50_xmax", "d50_ymin", "d50_ymax", "d95_count", "right_edge_d95",
)


def build_staggered_step(iteration, statistics, active, *, hydrogen_restarts=False, hydrogen_gmres=False):
    """Return four kernels: step initialisation, 50 further iterations, final summary and optional front statistics."""
    if hydrogen_gmres:
        from d05_gmres import empty_gmres_telemetry

    n = active.shape[0]
    edges = jnp.arange(n+1, dtype=jnp.float64)/n

    @jax.jit
    def initialize(state):
        diagnostic = jnp.full((7,), jnp.inf, dtype=jnp.float64)
        zeros = jnp.zeros((4,), dtype=jnp.int64)
        history = jnp.zeros((STAGGER_MAX, 7), dtype=jnp.float64)
        count_history = jnp.zeros((STAGGER_MAX, 4), dtype=jnp.int64)
        breakdown_history = jnp.zeros((STAGGER_MAX, 4), dtype=jnp.int64)
        carry = (state, jnp.array(0, dtype=jnp.int32), diagnostic, zeros, zeros, zeros, zeros,
                 jnp.zeros((4,), dtype=jnp.float64), history, count_history, breakdown_history, jnp.array(True))
        if hydrogen_restarts:
            carry = (*carry, jnp.array(0, dtype=jnp.int64))
        if hydrogen_gmres:
            carry = (*carry, jnp.zeros(2, dtype=jnp.int64), jnp.array(0, dtype=jnp.int32), empty_gmres_telemetry())
        return carry

    def controls(carry):
        _, count, diag, _, _, _, _, _, _, _, _, linear_ok = carry[:12]
        converged = linear_ok & (count >= 2) & (jnp.max(diag[:3]) < 1e-4)
        return jnp.array([count, converged, linear_ok], dtype=jnp.float64)

    @jax.jit
    def advance(carry, target):
        limit = jnp.minimum(carry[1]+STAGGER_BLOCK, STAGGER_MAX)

        def condition(current):
            _, count, diag, _, _, _, _, _, _, _, _, linear_ok = current[:12]
            return (count < limit) & linear_ok & ((count < 2) | (jnp.max(diag[:3]) >= 1e-4))

        def body(current):
            state_i, count, _, totals, maxima, _, _, res_max, hist, khist, bhist, _ = current[:12]
            result = iteration(state_i, target)
            state_new, diag, counts, breakdowns = result[:4]
            linear_ok = (jnp.all(jnp.isfinite(diag)) & (jnp.max(diag[3:]) <= 1e-7)
                         & jnp.all(breakdowns == 0) & jnp.all(counts >= 0))
            known = jnp.maximum(counts, 0)
            updated = (state_new, count+1, diag, totals+known, jnp.maximum(maxima, known), counts, breakdowns,
                       jnp.maximum(res_max, diag[3:]), hist.at[count].set(diag),
                       khist.at[count].set(counts), bhist.at[count].set(breakdowns), linear_ok)
            # Accumulates diagnostics only; does not change the staggered acceptance condition or any arithmetic other than restarts.
            if hydrogen_restarts:
                updated = (*updated, current[12]+result[4])
            if hydrogen_gmres:
                totals_gmres, last_round, last_gmres = current[13:]
                gmres = result[5]
                used, iterations = gmres[:2]
                totals_gmres = totals_gmres+jnp.stack((used.astype(jnp.int64), iterations))
                last_round = jnp.where(used, count+1, last_round)
                last_gmres = jax.lax.cond(used, lambda: gmres, lambda: last_gmres)
                updated = (*updated, totals_gmres, last_round, last_gmres)
            return updated

        carry = jax.lax.while_loop(condition, body, carry)
        return carry, controls(carry)

    @jax.jit
    def finalize(carry):
        state, _, diag, totals, maxima, last, breakdowns, res_max, hist, khist, bhist, _ = carry[:12]
        stats = statistics(*state[:3])
        payload = jnp.concatenate((diag, stats, controls(carry), res_max, totals, maxima, last, breakdowns))
        if hydrogen_restarts:
            payload = jnp.concatenate((payload, jnp.reshape(carry[12], (1,))))
        histories = (hist, khist, bhist)
        if hydrogen_gmres:
            totals_gmres, last_round, last_gmres = carry[13:]
            payload = jnp.concatenate((payload, totals_gmres, jnp.reshape(last_round, (1,))))
            histories = (*histories, last_gmres)
        return state, payload, histories

    @jax.jit
    def front(carry):
        state, count, diag, _, _, _, _, _, _, _, _, _ = carry[:12]
        damage = jnp.mean(gather(state[1]), axis=2)
        masked_damage = jnp.where(active, damage, -jnp.inf)
        location = jnp.argmax(masked_damage)
        iy, ix = location//n, location % n
        max_x = (ix+0.5)/n
        max_y = (iy+0.5)/n
        fractured50 = active & (damage >= 0.5)
        fractured95 = active & (damage >= 0.95)
        columns = jnp.any(fractured50, axis=0)
        rows = jnp.any(fractured50, axis=1)
        # The bounding box uses actual cell edges; the maximum-damage location uses cell centres. Empty sets give NaN bounds.
        box = jnp.array([
            jnp.min(jnp.where(columns, edges[:-1], jnp.inf)),
            jnp.max(jnp.where(columns, edges[1:], -jnp.inf)),
            jnp.min(jnp.where(rows, edges[:-1], jnp.inf)),
            jnp.max(jnp.where(rows, edges[1:], -jnp.inf)),
        ])
        box = jnp.where(jnp.any(columns), box, jnp.nan)
        return jnp.concatenate((jnp.array([count], dtype=jnp.float64), diag[:3],
                                jnp.array([masked_damage[iy, ix], max_x, max_y]), box,
                                jnp.array([jnp.sum(fractured95), jnp.any(fractured95[:, -1])], dtype=jnp.float64)))

    return initialize, advance, finalize, front
