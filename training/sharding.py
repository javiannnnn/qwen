"""Reusable JAX device mesh, 2D FSDP/CP sharding, and rematerialization helpers."""

from __future__ import annotations

from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

RematPolicy = Literal["none", "selective", "full"]


def build_device_mesh(
    fsdp: int = 1,
    cp: int = 1,
    tp: int = 1,
    *,
    devices: list[Any] | None = None,
) -> Mesh:
    """Build a 3D (fsdp, cp, tp) Mesh, cleanly collapsing axes when fewer devices exist."""
    devs = list(devices if devices is not None else jax.devices())
    n_devs = len(devs)
    req_fsdp, req_cp, req_tp = max(int(fsdp), 1), max(int(cp), 1), max(int(tp), 1)

    if req_fsdp * req_cp * req_tp <= n_devs:
        mesh_shape = (req_fsdp, req_cp, req_tp)
        used = devs[: req_fsdp * req_cp * req_tp]
    elif n_devs == 1:
        mesh_shape = (1, 1, 1)
        used = devs
    else:
        eff_tp = min(req_tp, n_devs)
        rem = max(n_devs // eff_tp, 1)
        eff_cp = min(req_cp, rem)
        eff_fsdp = max(rem // eff_cp, 1)
        mesh_shape = (eff_fsdp, eff_cp, eff_tp)
        used = devs[: eff_fsdp * eff_cp * eff_tp]

    return Mesh(np.array(used).reshape(mesh_shape), axis_names=("fsdp", "cp", "tp"))


def _partition_spec_for_leaf(leaf: Any, mesh: Mesh) -> P:
    if not hasattr(leaf, "ndim") or leaf.ndim < 2:
        return P()
    fsdp_size = mesh.shape["fsdp"]
    cp_size = mesh.shape["cp"]
    shard_group = fsdp_size * cp_size
    if shard_group <= 1:
        return P()

    axes: list[str | tuple[str, ...] | None] = [None] * leaf.ndim
    ranked_dims = sorted(range(leaf.ndim), key=lambda d: leaf.shape[d], reverse=True)
    for dim in ranked_dims:
        size = leaf.shape[dim]
        if fsdp_size > 1 and cp_size > 1 and size % shard_group == 0:
            axes[dim] = ("fsdp", "cp")
            return P(*axes)
        if fsdp_size > 1 and size % fsdp_size == 0:
            axes[dim] = "fsdp"
            return P(*axes)
        if cp_size > 1 and size % cp_size == 0:
            axes[dim] = "cp"
            return P(*axes)
    return P()


def make_param_sharding(mesh: Mesh, params: Any) -> Any:
    """Create a NamedSharding PyTree sharding 2D+ tensors across (fsdp, cp)."""
    return jax.tree_util.tree_map(
        lambda leaf: NamedSharding(mesh, _partition_spec_for_leaf(leaf, mesh)),
        params,
    )


def make_batch_sharding(mesh: Mesh) -> NamedSharding:
    """Shard sequence batches along (fsdp, cp) when dimensions are divisible."""
    fsdp_axis = "fsdp" if mesh.shape["fsdp"] > 1 else None
    cp_axis = "cp" if mesh.shape["cp"] > 1 else None
    return NamedSharding(mesh, P(fsdp_axis, cp_axis))


def shard_pytree(tree: Any, mesh: Mesh) -> Any:
    """Place a PyTree onto `mesh` using 2D FSDP/CP parameter sharding."""
    if mesh.size <= 1:
        return tree
    shardings = make_param_sharding(mesh, tree)
    return jax.tree_util.tree_map(
        lambda x, s: jax.device_put(x, s) if hasattr(x, "shape") else x,
        tree,
        shardings,
    )


def apply_remat(fn: Callable[..., Any], policy: RematPolicy) -> Callable[..., Any]:
    """Wrap a layer function with JAX activation checkpointing."""
    if policy == "none":
        return fn
    if policy == "selective":
        return jax.checkpoint(
            fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        )
    if policy == "full":
        return jax.checkpoint(fn, policy=jax.checkpoint_policies.nothing_saveable)
    raise ValueError(f"Unsupported remat policy: {policy}")
