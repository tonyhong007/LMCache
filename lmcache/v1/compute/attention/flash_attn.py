# SPDX-License-Identifier: Apache-2.0
# Standard
import os
from typing import TYPE_CHECKING

# Third Party
from vllm.attention.layer import Attention
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata
import torch

# First Party
from lmcache.v1.compute.attention.abstract import AttentionInterface
from lmcache.v1.compute.attention.metadata import LMCFlashAttnMetadata

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.compute.attention.metadata import LMCAttnMetadata


class LMCFlashAttnBackend(AttentionInterface):
    """
    FlashAttention backend for LMCache.
    This backend uses the FlashAttention implementation
    for efficient attention computation.
    """

    def __init__(
        self,
        vllm_attn: Attention,
    ):
        self.vllm_attn = vllm_attn
        self.vllm_attn_impl: FlashAttentionImpl = vllm_attn.impl

        # TODO(Jiayi): remove this hardcode
        self.aot_schedule = False

        idx = torch.cuda.current_device()
        self.device = torch.device(f"cuda:{idx}")

    def forward_contiguous(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: "LMCAttnMetadata",
        **kwargs,
    ) -> torch.Tensor:
        assert isinstance(attn_metadata, LMCFlashAttnMetadata)

        if attn_metadata.original_q_positions is not None:
            return self._position_aware_attention(
                query, key, value, output, attn_metadata,
            )

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        cu_seqlens_k = attn_metadata.cu_seqlens_k
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len

        descale_shape = (cu_seqlens_q.shape[0] - 1, key.shape[1])

        # TODO(Jiayi): Figure out how to use aot_schedule.
        scheduler_metadata = self._schedule(
            batch_size=1,  # NOTE(Jiayi): Assuming batch size is 1,
            # since we are processing request by request.
            cu_query_lens=cu_seqlens_q,
            max_query_len=max_seqlen_q,
            seqlens=seqused_k,
            max_seq_len=max_seqlen_k,
            causal=True,  # Assuming causal attention
        )

        flash_attn_varlen_func(
            q=query,  # contiguous
            k=key,  # contiguous
            v=value,  # contiguous
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_k,
            # seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.vllm_attn_impl.scale,
            causal=True,
            alibi_slopes=self.vllm_attn_impl.alibi_slopes,
            window_size=self.vllm_attn_impl.sliding_window,
            block_table=None,
            softcap=self.vllm_attn_impl.logits_soft_cap,
            scheduler_metadata=scheduler_metadata,
            fa_version=self.vllm_attn_impl.vllm_flash_attn_version,
            q_descale=self.vllm_attn._q_scale.expand(descale_shape),
            k_descale=self.vllm_attn._k_scale.expand(descale_shape),
            v_descale=self.vllm_attn._v_scale.expand(descale_shape),
        )

        return output

    def _position_aware_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        m: LMCFlashAttnMetadata,
    ) -> torch.Tensor:
        """Scattered-slice causal attention via chunked SDPA.

        query: [T_p, H_q, D] at scattered original positions
        m.original_q_positions; key/value: [N, H_kv, D] of full prefix.
        Each query attends causally to keys 0..top_indices[i]. We chunk
        Q so the per-call attention scores tensor stays at
        chunk × N rather than T_p × N — the latter was 22.6K × 113K ≈
        2.5 GB at long context and OOM'd. Per-chunk peak: chunk × N
        bool mask + SDPA's internal scores. Tune via
        SAGE_BLEND_SDPA_CHUNK env (default 1024).

        Uses enable_gqa=True so SDPA's math backend keeps K/V at H_kv
        heads (avoids the 4× repeat_interleave broadcast).
        """
        import torch.nn.functional as F
        H_q = query.shape[1]
        H_kv = key.shape[1]
        T_p, _, D = query.shape
        N = key.shape[0]
        device = query.device
        scale = self.vllm_attn_impl.scale

        # SDPA layout: [B=1, H, S, D]. K/V shared across all chunks;
        # only Q gets sliced.
        k_sdpa = key.transpose(0, 1).unsqueeze(0)    # [1, H_kv, N, D]
        v_sdpa = value.transpose(0, 1).unsqueeze(0)  # [1, H_kv, N, D]

        top_indices = m.original_q_positions.to(
            device=device, dtype=torch.long,
        )
        key_idx = torch.arange(N, device=device)

        chunk_size = int(os.environ.get("SAGE_BLEND_SDPA_CHUNK", "1024"))
        if chunk_size <= 0 or chunk_size > T_p:
            chunk_size = T_p

        for s in range(0, T_p, chunk_size):
            e = min(s + chunk_size, T_p)
            q_chunk = (
                query[s:e].transpose(0, 1).unsqueeze(0)
            )  # [1, H_q, c, D]
            chunk_mask = (
                key_idx.unsqueeze(0) <= top_indices[s:e].unsqueeze(1)
            ).unsqueeze(0).unsqueeze(0)  # [1, 1, c, N]
            attn_out_c = F.scaled_dot_product_attention(
                q_chunk, k_sdpa, v_sdpa,
                attn_mask=chunk_mask,
                is_causal=False,
                scale=scale,
                enable_gqa=(H_q != H_kv),
            )
            # [1, H_q, c, D] -> [c, H_q, D]
            attn_out_c = attn_out_c.squeeze(0).transpose(0, 1).to(query.dtype)
            output[s:e].copy_(attn_out_c)
            # Drop chunk transients before the next iteration.
            del q_chunk, chunk_mask, attn_out_c

        return output

    def _schedule(
        self, batch_size, cu_query_lens, max_query_len, seqlens, max_seq_len, causal
    ):
        if self.aot_schedule:
            return get_scheduler_metadata(
                batch_size=batch_size,
                max_seqlen_q=max_query_len,
                max_seqlen_k=max_seq_len,
                cache_seqlens=seqlens,
                num_heads_q=self.vllm_attn_impl.num_heads_q,
                num_heads_kv=self.vllm_attn_impl.num_heads_kv,
                headdim=self.vllm_attn_impl.headdim,
                page_size=self.vllm_attn_impl.block_size,
                cu_seqlens_q=cu_query_lens,
                causal=causal,
                window_size=self.vllm_attn_impl.aot_sliding_window,
            )
        return None

    def init_attn_metadata(
        self,
        input_ids: torch.tensor,
        num_queries: int = None,
        **kwargs,
    ) -> LMCFlashAttnMetadata:
        seq_len = input_ids.shape[0]
        device = input_ids.device
        # num_queries lets callers specify a different number of query tokens
        # than KV tokens (e.g. compact replay: M queries attending to N keys).
        q_len = num_queries if num_queries is not None else seq_len
        return LMCFlashAttnMetadata(
            query_start_loc=torch.tensor(
                [0, q_len], dtype=torch.int32, device=device
            ),
            seq_lens=torch.tensor([seq_len], device=device),
            cu_seqlens_k=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
            max_query_len=q_len,
            max_seq_len=seq_len,
        )
