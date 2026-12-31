from __future__ import annotations

import jax
import jax.numpy as jnp

from training.kernels.chunked_gdn import chunkwise_wy_gdn


def _resolve_tokamax_gdn():
    """Return Tokamax Mosaic TPU Gated DeltaNet op if installed, else None."""
    try:
        import tokamax  # type: ignore

        for attr in ("gated_delta_rule", "chunk_gated_delta_rule"):
            fn = getattr(tokamax, attr, None)
            if callable(fn):
                return attr, fn
        ops = getattr(tokamax, "ops", None)
        if ops is not None:
            for attr in ("gated_delta_rule", "chunk_gated_delta_rule", "causal_conv1d_gated_delta_rule"):
                fn = getattr(ops, attr, None)
                if callable(fn):
                    return attr, fn
    except Exception:
        return None
    return None


def tokamax_or_chunkwise_gdn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    segment_ids: jax.Array | None = None,
    chunk_size: int = 64,
    use_tokamax: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Dispatch to Tokamax Mosaic TPU Pallas GDN when available on TPU, else chunkwise_wy_gdn."""
    if use_tokamax and jax.devices()[0].platform == "tpu":
        resolved = _resolve_tokamax_gdn()
        if resolved is not None:
            op_name, op_fn = resolved
            if op_name in ("gated_delta_rule", "chunk_gated_delta_rule"):
                h_k = q.shape[2]
                h_v = v.shape[2]
                repeats = h_v // h_k
                q_hv = jnp.repeat(q, repeats, axis=2) if repeats > 1 else q
                k_hv = jnp.repeat(k, repeats, axis=2) if repeats > 1 else k
                log_g = jnp.log(jnp.clip(decay.astype(jnp.float32), 1e-6, 1.0))
                try:
                    out = op_fn(q_hv, k_hv, v, beta, log_g)
                    if isinstance(out, tuple):
                        return out[0].astype(v.dtype), out[1]
                    return out.astype(v.dtype), jnp.zeros((q.shape[0], h_v, q.shape[-1], q.shape[-1]), dtype=jnp.float32)
                except Exception:
                    pass

    return chunkwise_wy_gdn(
        q,
        k,
        v,
        beta=beta,
        decay=decay,
        segment_ids=segment_ids,
        chunk_size=chunk_size,
        precision=jax.lax.Precision.DEFAULT,
    )
