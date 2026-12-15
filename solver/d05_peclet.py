"""Measure the element Peclet number at the Gauss points of the hydrogen drift term."""

import math

from d01_q4 import gather, jax, jnp, q4_data
from d01c_kernels import BETA


@jax.jit
def _peclet_peak(sigma_node, active):
    n = active.shape[0]
    _, b, _, _, _ = q4_data(n)
    sigma_local = gather(sigma_node)
    # The two normal-strain rows of the Q4 strain matrix contain the gx, gy used by the hydrogen drift term.
    gx = jnp.einsum("qa,...a->...q", b[:, 0, ::2], sigma_local)
    gy = jnp.einsum("qa,...a->...q", b[:, 1, 1::2], sigma_local)
    peclet = abs(BETA) / n * jnp.hypot(gx, gy)
    active_peclet = jnp.where(active[..., None], peclet, -jnp.inf)
    peak = jnp.argmax(active_peclet)
    return active_peclet.ravel()[peak], peak, gx.ravel()[peak], gy.ravel()[peak]


def measure_peclet(sigma_node, active):
    """Return only the maximum and its location, keeping the nodal stress on the device."""
    n = active.shape[0]
    if active.shape != (n, n) or sigma_node.shape != (n+1, n+1):
        raise ValueError("Peclet diagnostic requires a square Q4 mesh and its nodal stress")
    value, index, grad_x, grad_y = jax.device_get(_peclet_peak(sigma_node, active))
    report = dict(pe_h_max=None, h_mm=1./n, beta_per_mpa=BETA, location=None,
                  grad_sigma_h_mpa_per_mm=None, quadrature="Q4 2x2 Gauss points in active cells")
    if math.isfinite(value):
        cell, gauss = divmod(int(index), 4)
        iy, ix = divmod(cell, n)
        # Gauss point order matches the Q4 nodes: bottom-left, bottom-right, top-right, top-left.
        shift = .5 / math.sqrt(3.)
        x = (ix+.5+(-shift if gauss in (0, 3) else shift)) / n
        y = (iy+.5+(-shift if gauss < 2 else shift)) / n
        report.update(pe_h_max=float(value), location=dict(cell_ij=[ix, iy], gauss_index=gauss, xy_mm=[x, y]),
                      grad_sigma_h_mpa_per_mm=[float(grad_x), float(grad_y)])
    return report
