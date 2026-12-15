"""Geometric multigrid: local Galerkin coarsening, bilinear transfer and a fixed symmetric V-cycle."""

import math

from d01_q4 import gather, scatter, jax, jnp


def prolong(coarse, fine_free, coarse_free):
    """Bilinear prolongation on free space; node axes are y, x and remaining axes are kept."""
    coarse = coarse*coarse_free
    fine = jnp.zeros(fine_free.shape, dtype=coarse.dtype)
    fine = fine.at[::2, ::2].set(coarse)
    fine = fine.at[::2, 1::2].set(0.5*(coarse[:, :-1]+coarse[:, 1:]))
    fine = fine.at[1::2, ::2].set(0.5*(coarse[:-1]+coarse[1:]))
    fine = fine.at[1::2, 1::2].set(0.25*(coarse[:-1, :-1]+coarse[:-1, 1:]
                                                   +coarse[1:, :-1]+coarse[1:, 1:]))
    return fine*fine_free


def restrict(fine, fine_free, coarse_free):
    """Exact transpose of the prolongation, without the extra full-weighting scaling."""
    fine = fine*fine_free
    coarse = fine[::2, ::2]
    horizontal = 0.5*fine[::2, 1::2]
    coarse = coarse.at[:, :-1].add(horizontal)
    coarse = coarse.at[:, 1:].add(horizontal)
    vertical = 0.5*fine[1::2, ::2]
    coarse = coarse.at[:-1].add(vertical)
    coarse = coarse.at[1:].add(vertical)
    center = 0.25*fine[1::2, 1::2]
    coarse = coarse.at[:-1, :-1].add(center)
    coarse = coarse.at[:-1, 1:].add(center)
    coarse = coarse.at[1:, :-1].add(center)
    coarse = coarse.at[1:, 1:].add(center)
    return coarse*coarse_free


def build_multigrid(n, components=1, *, coarse_n=6, precision="fp64", smooth_steps=2, omega=0.4):
    """setup(Ke, free) builds the hierarchy; apply(hierarchy, r) returns one V-cycle preconditioned result."""
    if components not in (1, 2) or precision not in ("fp32", "fp64"):
        raise ValueError("Require components=1 or 2 and precision='fp32' or 'fp64'")
    if not isinstance(smooth_steps, int) or smooth_steps < 1:
        raise ValueError("smooth_steps must be a positive integer")
    if not math.isfinite(omega) or not 0.0 < omega < 0.5:
        raise ValueError("Require 0 < omega < 0.5 for conservative Q4 block-Jacobi damping")
    if not isinstance(n, int) or not isinstance(coarse_n, int) or coarse_n < 1 or n < coarse_n:
        raise ValueError("Require integer n >= coarse_n >= 1")
    sizes = [n]
    while sizes[-1] > coarse_n and sizes[-1] % 2 == 0:
        sizes.append(sizes[-1]//2)
    if sizes[-1] != coarse_n:
        raise ValueError("n/coarse_n must be a power of two")
    sizes = tuple(sizes)
    dtype = jnp.float32 if precision == "fp32" else jnp.float64
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    transfers = []
    for dy in (0, 1):
        for dx in (0, 1):
            scalar = []
            for cx, cy in corners:
                x, y = (dx+cx)/2., (dy+cy)/2.
                scalar.append(((1.-x)*(1.-y), x*(1.-y), x*y, (1.-x)*y))
            transfers.append(jnp.kron(jnp.array(scalar, dtype=jnp.float64), jnp.eye(components)))

    def apply_elements(matrix, field):
        m = matrix.shape[0]
        local = gather(field).reshape(m, m, 4*components)
        product = jnp.einsum("...ab,...b->...a", matrix, local)
        product = product.reshape((m, m, 4) if components == 1 else (m, m, 4, components))
        return scatter(product)

    def matvec(matrix, free, field):
        return free*apply_elements(matrix, free*field)+(1.-free)*field

    def node_blocks(matrix):
        m = matrix.shape[0]
        entries = matrix.reshape(m, m, 4, components, 4, components)
        return scatter(jnp.stack([entries[:, :, i, :, i, :] for i in range(4)], axis=2))

    def energetic_free(matrix, free):
        diagonal = jnp.diagonal(node_blocks(matrix), axis1=-2, axis2=-1)
        if components == 1:
            diagonal = diagonal[..., 0]
        # Genuine zero-energy DOFs are excluded from the coarse solve; low-stiffness cracked regions are not removed by a relative threshold.
        return (free.astype(bool) & (diagonal > 0.0)).astype(jnp.float64)

    def inverse_blocks(matrix, free):
        blocks = node_blocks(matrix)
        mask = free[..., None] if components == 1 else free
        blocks = blocks*mask[..., :, None]*mask[..., None, :]
        blocks = blocks+jnp.eye(components)*(1.-mask)[..., :, None]
        if components == 1:
            return 1./blocks[..., 0, 0]
        aa, bb, dd = blocks[..., 0, 0], blocks[..., 0, 1], blocks[..., 1, 1]
        determinant = aa*dd-bb*bb
        return jnp.stack((dd, -bb, -bb, aa), axis=-1).reshape(blocks.shape)/determinant[..., None, None]

    def coarsen(matrix, fine_free, coarse_free):
        m = matrix.shape[0]//2
        fine_local = gather(fine_free).reshape(2*m, 2*m, 4*components)
        coarse_local = gather(coarse_free).reshape(m, m, 4*components)
        coarse_matrix = jnp.zeros((m, m, 4*components, 4*components), dtype=matrix.dtype)
        for dy in (0, 1):
            for dx in (0, 1):
                transfer = transfers[2*dy+dx].astype(matrix.dtype)
                transfer = (transfer*fine_local[dy::2, dx::2, :, None]
                            *coarse_local[..., None, :])
                coarse_matrix = coarse_matrix+jnp.einsum("...ia,...ij,...jb->...ab", transfer,
                                                         matrix[dy::2, dx::2], transfer)
        return 0.5*(coarse_matrix+jnp.swapaxes(coarse_matrix, -1, -2))

    @jax.jit
    def setup(matrix, free):
        expected = (n, n, 4*components, 4*components)
        node_shape = (n+1, n+1) if components == 1 else (n+1, n+1, components)
        if matrix.shape != expected or free.shape != node_shape:
            raise ValueError("Fine matrix or free-mask shape does not match multigrid configuration")
        # Hierarchy assembly and the coarsest direct inverse use FP64; optional FP32 applies only to the preconditioner application.
        matrices = [matrix.astype(jnp.float64)]
        masks = [energetic_free(matrices[0], free)]
        for _ in sizes[1:]:
            coarse_mask = masks[-1][::2, ::2]
            coarse_matrix = coarsen(matrices[-1], masks[-1], coarse_mask)
            coarse_mask = energetic_free(coarse_matrix, coarse_mask)
            matrices.append(coarse_matrix)
            masks.append(coarse_mask)
        blocks = tuple(inverse_blocks(value, mask).astype(dtype) for value, mask in zip(matrices, masks))
        coarse_shape = masks[-1].shape
        dofs = math.prod(coarse_shape)
        basis = jnp.eye(dofs, dtype=jnp.float64).reshape((dofs,)+coarse_shape)
        dense = jax.vmap(lambda value: matvec(matrices[-1], masks[-1], value))(basis).reshape(dofs, dofs).T
        dense = 0.5*(dense+dense.T)
        coarse_inverse = jnp.linalg.inv(dense)
        coarse_inverse = 0.5*(coarse_inverse+coarse_inverse.T)
        return dict(matrices=tuple(value.astype(dtype) for value in matrices),
                    free=tuple(value.astype(dtype) for value in masks), inverse_blocks=blocks,
                    coarse_inverse=coarse_inverse.astype(dtype))

    @jax.jit
    def apply(hierarchy, residual):
        original_dtype = residual.dtype
        matrices, masks = hierarchy["matrices"], hierarchy["free"]
        blocks = hierarchy["inverse_blocks"]

        def block_apply(inverse, value):
            return inverse*value if components == 1 else jnp.einsum("...ab,...b->...a", inverse, value)

        def cycle(level, rhs):
            rhs = masks[level]*rhs
            if level == len(sizes)-1:
                return masks[level]*(hierarchy["coarse_inverse"]@rhs.reshape(-1)).reshape(rhs.shape)
            value = jnp.zeros_like(rhs)
            for _ in range(smooth_steps):
                remainder = rhs-matvec(matrices[level], masks[level], value)
                value = masks[level]*(value+omega*block_apply(blocks[level], remainder))
            remainder = rhs-matvec(matrices[level], masks[level], value)
            coarse_rhs = restrict(remainder, masks[level], masks[level+1])
            correction = cycle(level+1, coarse_rhs)
            value = value+prolong(correction, masks[level], masks[level+1])
            # Same fixed sweep count and symmetric block inverse as pre-smoothing, preserving the symmetry of the V-cycle.
            for _ in range(smooth_steps):
                remainder = rhs-matvec(matrices[level], masks[level], value)
                value = masks[level]*(value+omega*block_apply(blocks[level], remainder))
            return value

        answer = cycle(0, residual.astype(dtype))
        fine_mask = masks[0].astype(original_dtype)
        return fine_mask*answer.astype(original_dtype)+(1.-fine_mask)*residual

    return dict(setup=setup, apply=apply, matvec=jax.jit(matvec), apply_elements=jax.jit(apply_elements),
                coarsen=jax.jit(coarsen), prolong=jax.jit(prolong), restrict=jax.jit(restrict),
                sizes=sizes, precision=precision, smooth_steps=smooth_steps, omega=omega)
