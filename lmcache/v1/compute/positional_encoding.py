# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Any, Callable, Dict, Optional
import math

# Third Party
from vllm.model_executor.layers.rotary_embedding import get_rope as vllm_get_rope
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)
import torch
import time

# First Party
from lmcache.logging import init_logger

if torch.cuda.is_available():
    # First Party
    import lmcache.c_ops as lmc_ops

logger = init_logger(__name__)

def recovery_magnitude(rope) -> float:
    """Static YaRN uses one position-independent magnitude for Q and K.

    Do not infer support for dynamic/per-position scaling from an arbitrary
    object's attributes. Other existing model paths retain their old behavior.
    """
    if not isinstance(rope, YaRNScalingRotaryEmbedding):
        return 1.0
    scale = float(rope.mscale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Static YaRN recovery requires a finite positive mscale")
    return scale


def recovery_cos_sin_cache(rope):
    """Unit-magnitude rotations for the existing dense AND paged kernels.

    Given K_old = m R(old) K, recovery must apply R(new) R(old)^T;
    multiplying two magnitude-scaled tables would incorrectly add m**2.
    Normalize once, without mutating vLLM's forward table. Static YaRN's
    full extended table supplies the frequencies and position coverage.
    Unscaled RoPE returns the original tensor, preserving the legacy path.
    """
    scale = recovery_magnitude(rope)
    cache = rope.cos_sin_cache
    if scale == 1.0:
        return cache
    # Use the model's own FP32 table computation before its BF16/FP16 cast.
    # Dividing an already-quantized scaled table and casting again introduces
    # a second rounding step and avoidable norm drift on reverse remaps.
    with torch.device(cache.device):
        precise_cache = rope._compute_cos_sin_cache()
    return (precise_cache / scale).to(dtype=cache.dtype).contiguous()


class BasicReverseRope:
    def __init__(self, rope, rotary_dim, is_neox_style):
        self.rope = rope
        self.rotary_dim = rotary_dim
        self.is_neox_style = is_neox_style
        self.magnitude = recovery_magnitude(rope)

    def do_shuffle(self, t):
        original_shape = t.shape
        t = t.reshape(t.shape[0], -1, self.rotary_dim)

        if self.is_neox_style:
            o1, o2 = torch.chunk(t, 2, dim=-1)
        else:
            o1 = t[..., ::2]
            o2 = t[..., 1::2]

        if self.is_neox_style:
            return torch.cat((o2, o1), dim=-1).reshape(original_shape)
        else:
            return torch.stack((o2, o1), dim=-1).reshape(original_shape)

    def reverse_encode(self, positions, q, k):
        sq = self.do_shuffle(q)
        sk = self.do_shuffle(k)
        nq, nk = self.rope(positions, sq, sk)
        fq = self.do_shuffle(nq)
        fk = self.do_shuffle(nk)
        if self.magnitude != 1.0:
            # Conjugation reverses the angle, not the magnitude. The forward
            # and conjugate transforms each contribute one factor of m.
            fq = fq / (self.magnitude ** 2)
            fk = fk / (self.magnitude ** 2)
        return fq, fk

    def __call__(self, positions, q, k):
        return self.reverse_encode(positions, q, k)


class FusedRope:
    """
    Directly use the fused kernel to ratate K cache from
    the old positions to the new positions.
    """

    def __init__(self, rope, is_neox_style):
        self.rope = rope
        self.is_neox_style = is_neox_style
        self.head_size = rope.head_size
        self.cos_sin_cache = recovery_cos_sin_cache(rope)

    def fused_encode(self, old_positions, new_positions, k):
        num_tokens = k.shape[0]
        k = k.view(num_tokens, -1, self.head_size)
        lmc_ops.rotary_embedding_k_fused(
            old_positions,
            new_positions,
            k,
            self.head_size,
            self.cos_sin_cache.to(k.device),
            self.is_neox_style,
        )
        k = k.view(num_tokens, -1)
        return k

    def __call__(self, old_positions, new_positions, k):
        return self.fused_encode(old_positions, new_positions, k)


class PagedRopeInplace:
    """Holds RoPE parameters (cos_sin_cache, is_neox_style) for the fused
    multi-layer kernel called by gpu_connector.rope_correction_inplace.
    """

    def __init__(self, rope, is_neox_style, *, recovery_cache=None):
        self.rope = rope
        self.is_neox_style = is_neox_style
        self.head_size = rope.head_size
        self.cos_sin_cache = (recovery_cos_sin_cache(rope)
                              if recovery_cache is None else recovery_cache)
        self._cos_sin_cache_device = None


def validate_rope_params(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    is_neox_style: bool = True,
    rope_scaling: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
    partial_rotary_factor: float = 1.0,
):
    if rotary_dim != head_size:
        logger.error("Currently KV blending only support rotary_dim == head_size.")
        return False

    if rope_scaling is not None:
        logger.error("Currently KV blending do not support rope scaling.")
        return False

    if partial_rotary_factor != 1.0:
        logger.error(
            "Currently KV blending do not support rotary factor other than 1.0."
        )
        return False

    return True


def validate_reverse_correctness(rope, reverse_rope, fused_rope, head_size, dtype=None) -> bool:
    hidden_dim = head_size * 8
    num_tokens = 10
    if dtype is None:
        dtype = torch.bfloat16

    dumb_q = torch.rand((num_tokens, hidden_dim), device="cuda", dtype=dtype)
    dumb_k = torch.rand((num_tokens, hidden_dim), device="cuda", dtype=dtype)
    positions = torch.arange(num_tokens, device="cuda")

    q1 = dumb_q.clone()
    k1 = dumb_k.clone()
    q1, k1 = rope(positions, q1, k1)
    q1, k1 = reverse_rope(positions, q1, k1)

    max_q_error = (dumb_q - q1).abs().max()
    max_k_error = (dumb_k - k1).abs().max()

    logger.info(f"Max Q error: {max_q_error.item()}")
    logger.info(f"Max K error: {max_k_error.item()}")

    q_no_pos = dumb_q.clone()
    k_no_pos = dumb_k.clone()
    positions2 = torch.arange(100, 100 + num_tokens, device="cuda")
    _, k_pos2 = rope(positions2, q_no_pos, k_no_pos)

    k_no_pos = dumb_k.clone()
    _, k_pos1 = rope(positions, q_no_pos, k_no_pos)
    k_pos2_fused = fused_rope(positions, positions2, k_pos1)

    max_k_error_fused = (k_pos2 - k_pos2_fused).abs().max()

    logger.info(f"Max K error (fused): {max_k_error.item()}")

    return max_q_error < 0.1 and max_k_error < 0.1 and max_k_error_fused < 0.1


# Main interface
def get_fused_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    is_neox_style: bool = True,
    rope_scaling: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
    partial_rotary_factor: float = 1.0,
) -> Optional[Callable[..., Any]]:
    # Validate the ROPE parameters
    if not validate_rope_params(
        head_size,
        rotary_dim,
        max_position,
        base,
        is_neox_style,
        rope_scaling,
        dtype,
        partial_rotary_factor,
    ):
        logger.warning(
            "The rope parameters is not supported! Cannot use cacheblend in this case"
        )
        return None

    rope_parameters = {
        "rope_type": "default",
        "rope_theta": base,
        "partial_rotary_factor": partial_rotary_factor,
    }

    rope = vllm_get_rope(
        head_size,
        max_position,
        is_neox_style=is_neox_style,
        rope_parameters=rope_parameters,
        dtype=dtype,
    )

    reverse_rope = BasicReverseRope(rope, rotary_dim, is_neox_style)
    fused_rope = FusedRope(rope, is_neox_style)

    correct = validate_reverse_correctness(rope, reverse_rope, fused_rope, head_size, dtype=dtype)
    if not correct:
        logger.error(
            "Fused/reverse rotary encoding is not correct! Will disable blending!"
        )
        return None

    return fused_rope


def get_fused_rope_from_rotary_emb(
    rotary_emb,
) -> Optional[Callable[..., Any]]:
    """Create a FusedRope directly from the vLLM model's rotary embedding.

    This avoids recreating the RoPE from scratch (which would require
    knowing all rope parameters including scaling). Instead, we reuse
    the model's existing rotary_emb which already has the correct
    cos_sin_cache with any rope_scaling applied.

    Static YaRN additionally normalizes the recovery table's magnitude.
    This is not a claim of support for arbitrary dynamic/per-position
    scaling. The original model table is never modified.

    :param rotary_emb: The vLLM model's RotaryEmbedding instance
        (from model.layers[0].self_attn.rotary_emb).
    :return: A FusedRope instance, or None if validation fails.
    """
    head_size = rotary_emb.head_size
    rotary_dim = rotary_emb.rotary_dim
    is_neox_style = rotary_emb.is_neox_style
    dtype = rotary_emb.dtype

    if rotary_dim != head_size:
        logger.error(
            "KV blending only supports rotary_dim == head_size. "
            "Got rotary_dim=%d, head_size=%d", rotary_dim, head_size,
        )
        return None

    reverse_rope = BasicReverseRope(rotary_emb, rotary_dim, is_neox_style)
    fused_rope = FusedRope(rotary_emb, is_neox_style)

    correct = validate_reverse_correctness(
        rotary_emb, reverse_rope, fused_rope, head_size, dtype=dtype,
    )
    if not correct:
        logger.error(
            "Fused/reverse rotary encoding is not correct! "
            "Will disable blending!"
        )
        return None

    logger.info(
        "Created FusedRope from vLLM rotary_emb: head_size=%d, "
        "cos_sin_cache positions=%d, is_neox_style=%s",
        head_size, rotary_emb.cos_sin_cache.shape[0], is_neox_style,
    )

    return fused_rope
