# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import time
from typing import Optional, Union

# Third Party
import torch
# First Party
from lmcache.logging import init_logger
from lmcache.v1.compute.attention.metadata import LMCAttnMetadata
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata
from lmcache.v1.compute.models.utils import infer_model_from_vllm
from lmcache.v1.config import LMCacheEngineConfig

logger = init_logger(__name__)


class LMCBlender:
    """
    Cache-blender backend for LMCache.
    This backend uses the Blender implementation for efficient blending computation.
    """

    def __init__(
        self,
        cache_engine,
        gpu_connector,
        vllm_model,
        config: LMCacheEngineConfig,
    ):
        self.cache_engine = cache_engine
        self.gpu_connector = gpu_connector

        enable_sparse = False
        if config.extra_config is not None:
            enable_sparse = config.extra_config.get("enable_sparse", False)

        self.layerwise_model = infer_model_from_vllm(vllm_model, self, enable_sparse)

        # TODO: remove this hardcode
        # self.num_layers = len(vllm_model.model.layers)
        # Use the extracted language model from layerwise_model instead of the original vllm_model
        # This handles multimodal models like PixtralForConditionalGeneration
        self.num_layers = len(self.layerwise_model.vllm_model.model.layers)

        # TODO(Jiayi): support threshold-based blending
        # TODO(Jiayi): support different ratios for different layers
        # TODO(Jiayi): support "skipping blending if hit too short"
        self.common_metadata = LMCBlendCommonMetadata(
            check_layers=config.blend_check_layers,
            recomp_ratios=config.blend_recompute_ratios,
            thresholds=config.blend_thresholds,
        )

        # This will be set during the blending process
        self.metadata = LMCBlendMetadata(
            imp_indices=None,
            attn_mask=None,
            positions=None,
        )

        self.enable_timing = os.getenv("SAGE_ENABLE_TIMING", "0").lower() == "1"
        # Selected token indices from the last process_qkv check layer call.
        # Persisted across metadata resets so the adapter can retrieve which
        # token positions were selected after blend_from_gpu completes.
        self._last_imp_indices: Optional[torch.Tensor] = None
        # Full ranking of all N tokens by diff_k score from the scoring step.
        # The incremental strategy slices this into per-decode-step batches
        # (e.g., tokens ranked 1-500 for step 1, 501-1000 for step 2, etc.).
        self._last_full_importance_ranking: Optional[torch.Tensor] = None
        # Layerwise boundary: M-row hidden states saved at end of pre-TTFT
        # pass (blend_from_gpu with save_boundary=True). Allows fused
        # injection to skip already-processed layers during decode.
        self._scoring_boundary_hidden: Optional[torch.Tensor] = None
        self._scoring_boundary_residual: Optional[torch.Tensor] = None
        self._scoring_boundary_layer: int = 0
        self._scoring_boundary_pos_to_row: Optional[torch.Tensor] = None

    def _get_candidate_indices(
        self,
        attn_mask: Optional[torch.Tensor],
        total_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if attn_mask is None:
            return None
        assert attn_mask.device == device, (
            "Blend candidate mask must be on the same device as tensors: "
            f"mask={attn_mask.device}, tensors={device}"
        )
        assert attn_mask.dtype == torch.bool, (
            "Blend candidate mask must have bool dtype: "
            f"got {attn_mask.dtype}"
        )
        assert attn_mask.ndim == 1 and attn_mask.numel() == total_len, (
            "Blend candidate mask must be 1D with one value per token: "
            f"shape={tuple(attn_mask.shape)}, expected=({total_len},)"
        )
        candidate_indices = torch.nonzero(attn_mask, as_tuple=False).flatten()
        if candidate_indices.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        return candidate_indices

    def _pcp_shard_owned(self, indices: torch.Tensor) -> torch.Tensor:
        """Stage-2 PCP recompute sharding: keep only the selected token
        indices this PCP rank OWNS (global position p stored on rank p%P,
        cp_kv_cache_interleave=1). Each rank recomputes ~M/P of the selected
        tokens over the full (gathered) KV; the blend's write-back scatter
        only writes owned positions, so the union across ranks covers all M.
        Returns indices unchanged when not under PCP or when disabled.

        NOTE: this naive query-sharding is an APPROXIMATION — each rank writes
        only its owned selected tokens' recomputed K back into old_k before the
        recompute attention, so non-owned selected positions keep CACHED K in
        the keys. This changes the blend (breaks ratio=1.0 exactness). Default
        OFF; the faithful sharded version needs a per-layer attn_output/K-V
        gather. Opt in with SAGE_PCP_SHARD_RECOMPUTE=1.
        """
        if os.environ.get("SAGE_PCP_SHARD_RECOMPUTE", "0") != "1":
            return indices
        try:
            from vllm.distributed.parallel_state import get_pcp_group
            _g = get_pcp_group()
            if _g is None or _g.world_size <= 1:
                return indices
            P = _g.world_size
            R = _g.rank_in_group
        except Exception:
            return indices
        return indices[(indices % P) == R]

    def _pcp_fulln_owned(self, n: int, device) -> Optional[torch.Tensor]:
        """Token indices this PCP rank owns out of [0, n) for the FULL-N
        (pre-selection) blend layers, under interleaved 1/P storage (global
        position p on rank p % P). Used to shard the full-N recompute
        attention by owned query: each rank attends only its ~n/P queries
        over the full (gathered) K/V, then the per-layer outputs are
        all-gathered back to global order — exact, just distributed.

        Returns None when not under PCP or when the faithful full-N shard is
        disabled, so the non-PCP / TP / single-GPU path is byte-identical.
        Gate: SAGE_PCP_SHARD_FULLN (default "1") AND pcp world_size > 1.
        """
        if os.environ.get("SAGE_PCP_SHARD_FULLN", "1") != "1":
            return None
        try:
            from vllm.distributed.parallel_state import get_pcp_group
            _g = get_pcp_group()
            if _g is None or _g.world_size <= 1:
                return None
            P = _g.world_size
            R = _g.rank_in_group
        except Exception:
            return None
        return torch.arange(R, n, P, device=device, dtype=torch.long)

    def _ensure_positions(self, device, full_n: int) -> None:
        """Lazily populate self.metadata.positions (the model's M-RoPE 3D
        positions stashed by the adapter, else a 1D arange of length full_n).
        Mirrors the setup inside process_qkv so the PCP pre-check range path
        can apply rotary before process_qkv is first called for the request."""
        if self.metadata.positions is not None:
            return
        stashed = getattr(
            self.layerwise_model.vllm_model,
            "_lmcache_mrope_positions",
            None,
        )
        if stashed is not None:
            self.metadata.positions = stashed.to(
                device, dtype=torch.int64,
            ).contiguous()
        else:
            self.metadata.positions = torch.arange(
                full_n, device=device, dtype=torch.int64,
            )

    def process_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        logger.debug(f"Blender is processing KV for layer {layer_id}")
        timing_enabled = self.enable_timing
        total_t0 = 0.0
        rotary_ms = 0.0
        diff_k_ms = 0.0
        attn_mask = self.metadata.attn_mask
        if timing_enabled:
            if q.is_cuda:
                torch.cuda.synchronize()
            total_t0 = time.perf_counter()

        old_k, old_v = self.gpu_connector.get_kv(layer_id)

        _defer_check_output = (
            attn_output is None
            and layer_id in self.common_metadata.check_layers
        )
        if attn_output is None and not _defer_check_output:
            # Full-N (pre-selection) layers under PCP shard the recompute
            # attention by owned query, so the output buffer only needs the
            # owned shard (~N/P) instead of the full-N (N, q_size) tensor
            # (~2 GiB at 250K). imp_indices is None exactly on the full-N
            # layers; post-check layers (q already sliced to M) keep q.shape.
            _ao_shape = q.shape
            if self.metadata.imp_indices is None:
                _owned = self._pcp_fulln_owned(q.shape[0], q.device)
                if _owned is not None:
                    _ao_shape = (int(_owned.shape[0]),) + tuple(q.shape[1:])
            _attn_chunk = int(os.environ.get("SAGE_BLEND_CHUNK_SIZE", "0"))
            if (
                _ao_shape == q.shape
                and self.metadata.imp_indices is None
                and _attn_chunk > 0
                and q.shape[0] > _attn_chunk
            ):
                # The model executor computes full-prefix attention in query
                # chunks and overwrites Q after each chunk has consumed it.
                # Reusing Q avoids a second full-N q-sized output tensor.
                attn_output = q
            else:
                attn_output = torch.empty(
                    _ao_shape,
                    dtype=q.dtype,
                    device=q.device,
                )

        # perform positional encoding
        if self.metadata.positions is None:
            # SAGE blender on multimodal models (e.g., Qwen3-VL) needs
            # the model's M-RoPE 3D positions (text_pos, h, w), not a
            # 1D arange. The adapter stashes them via
            # `_lmcache_mrope_positions` before calling blend_from_gpu;
            # we pick them up here if present.
            stashed = getattr(
                self.layerwise_model.vllm_model,
                "_lmcache_mrope_positions",
                None,
            )
            if stashed is not None:
                # Ensure contiguous and on the right device.
                self.metadata.positions = stashed.to(
                    q.device, dtype=torch.int64,
                ).contiguous()
                # Diagnostic: dump first/last 8 positions of each axis.
                if os.environ.get("LMC_DEBUG_MROPE", "0") == "1":
                    p = self.metadata.positions
                    for axis in range(p.shape[0]):
                        head = p[axis, :8].tolist()
                        tail = p[axis, -8:].tolist()
                        logger.info(
                            "[BLENDER_POS] axis %d head=%s tail=%s",
                            axis, head, tail,
                        )
                if os.environ.get("LMC_DEBUG_MROPE", "0") == "1":
                    p = self.metadata.positions
                    re = self.layerwise_model.vllm_model.model.layers[
                        layer_id
                    ].self_attn.rotary_emb
                    cache = getattr(re, "cos_sin_cache", None)
                    cache_shape = (
                        tuple(cache.shape) if cache is not None else None
                    )
                    section = getattr(re, "mrope_section", None)
                    logger.info(
                        "[BLENDER_POS] mrope shape=%s dtype=%s "
                        "min=%d max=%d q_len=%d q_shape=%s k_shape=%s "
                        "rotary_emb=%s cache_shape=%s section=%s",
                        tuple(p.shape), p.dtype,
                        int(p.min()), int(p.max()),
                        q.shape[0], tuple(q.shape), tuple(k.shape),
                        type(re).__name__, cache_shape, section,
                    )
            else:
                self.metadata.positions = torch.arange(
                    q.shape[0], device=q.device, dtype=torch.int64
                )
                if os.environ.get("LMC_DEBUG_MROPE", "0") == "1":
                    logger.info(
                        "[BLENDER_POS] FALLBACK to 1D arange q_len=%d",
                        q.shape[0],
                    )
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn

        rotary_t0 = 0.0
        if timing_enabled:
            if q.is_cuda:
                torch.cuda.synchronize()
            rotary_t0 = time.perf_counter()
        # Apply rotary in token chunks (gated by SAGE_BLEND_CHUNK_SIZE) so the
        # kernel's per-call output transient is bounded by chunk_size instead
        # of the full N tokens. Under PCP (tp=1) the unsharded full-N rotary
        # output (N x q_size) is ~2 GiB at 250K and OOMs; chunking caps it to
        # ~chunk_size x q_size. M-RoPE rotates each token independently, so
        # chunking is exact. q/k are views into the pre-allocated qkv buffer,
        # so writing each chunk's result back in place adds no full-N alloc.
        _rope_chunk = int(os.environ.get("SAGE_BLEND_CHUNK_SIZE", "0"))
        _rope_n = q.shape[0]
        if _rope_chunk > 0 and _rope_n > _rope_chunk:
            _pos = self.metadata.positions
            for _s in range(0, _rope_n, _rope_chunk):
                _e = min(_s + _rope_chunk, _rope_n)
                if _pos.ndim == 1:
                    _pos_c = _pos[_s:_e]
                else:
                    _pos_c = _pos[..., _s:_e].contiguous()
                _q_c, _k_c = attn_layer.rotary_emb(
                    _pos_c, q[_s:_e], k[_s:_e]
                )
                q[_s:_e] = _q_c
                k[_s:_e] = _k_c
        else:
            q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)
        if timing_enabled:
            if q.is_cuda:
                torch.cuda.synchronize()
            rotary_ms = (time.perf_counter() - rotary_t0) * 1000.0

        # --- Magnet Stage II: pre-selected indices, slice + write-back per layer ---
        # At layers before check_layer: pass through unchanged (full N tokens).
        # At check_layer: slice q/k/v/residual to the selected K tokens.
        # At all layers: write recomputed K, V back into paged cache at
        # the selected positions.
        if self.metadata.magnet_preselected_indices is not None:
            top_indices = self.metadata.magnet_preselected_indices.to(
                device=q.device, dtype=torch.long,
            )
            if self.metadata.imp_indices is None:
                _slice_at_check = (
                    os.environ.get(
                        "SAGE_MAGNET_SLICE_AT_CHECK_LAYER", "1"
                    ) == "1"
                )
                if (
                    _slice_at_check
                    and not self.metadata.magnet_slice_first_layer
                    and layer_id not in self.common_metadata.check_layers
                ):
                    return q, k, v, residual, attn_output, attn_metadata
                # Stage-2 PCP: shard recompute across ranks by ownership.
                top_indices = self._pcp_shard_owned(top_indices)
                q = q[top_indices]
                k = k[top_indices]
                v = v[top_indices]
                residual = residual[top_indices]
                self.metadata.imp_indices = top_indices
                if self.metadata.positions is not None:
                    # Positions can be 1D (text RoPE) or 2D (M-RoPE: (3, N)).
                    # Slice along the token axis in both cases.
                    if self.metadata.positions.ndim == 1:
                        self.metadata.positions = (
                            self.metadata.positions[top_indices]
                        )
                    else:
                        self.metadata.positions = (
                            self.metadata.positions[:, top_indices]
                        )
                if attn_output is None:
                    attn_output = torch.empty_like(q)
                else:
                    attn_output = attn_output[:top_indices.shape[0]]
                # Dense SDPA mask is needed for chunked-blend accuracy but
                # materializes an [M, N] tensor (~GBs at long context, OOMs
                # at 250K). Default ON for accuracy; set
                # SAGE_MAGNET_USE_SDPA_MASK=0 to skip it for TTFT (memory-
                # efficient flash path, matching cacheblend's default).
                _mag_use_sdpa = (
                    os.environ.get("SAGE_MAGNET_USE_SDPA_MASK", "1") == "1"
                )
                attn_metadata.update_from_top_indices(
                    top_indices, skip_dense_mask=not _mag_use_sdpa,
                )
                self._last_imp_indices = top_indices.detach().clone()
            elif attn_output is None:
                # Already sliced at an earlier layer (budgeted repair slices
                # cut at layer 0, or SAGE_MAGNET_SLICE_AT_CHECK_LAYER=0), so
                # q has M rows. A check layer reaching here deferred its
                # output allocation to the slice step above, which does not
                # run again; compute_layer resets attn_output every layer.
                attn_output = torch.empty_like(q)
            # Write blended K, V back at every layer for selected tokens.
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata

        if layer_id in self.common_metadata.check_layers:
            total_len = q.shape[0]
            suffix_len = self.metadata.suffix_len
            ratio = self.metadata.step_recompute_ratio
            topk_num = 0
            if ratio is None:
                assert self.common_metadata.recomp_ratios is not None
                ratio = self.common_metadata.recomp_ratios[0]

            scoring_only = ratio <= 0.0
            # Fast path: 0% ratio, no suffix, not incremental → skip everything
            if scoring_only and suffix_len == 0 and not self.metadata.capture_full_ranking:
                self.metadata.imp_indices = None
                if attn_output is None:
                    attn_output = torch.empty_like(q)
                return q, k, v, residual, attn_output, attn_metadata
            # Sync cacheblend at 0% with suffix: skip scoring, just recompute suffix
            if scoring_only and suffix_len > 0 and not self.metadata.capture_full_ranking:
                non_suffix_len = total_len - suffix_len
                top_indices = torch.arange(
                    non_suffix_len, total_len, device=q.device,
                )
                # Stage-2 PCP: shard recompute across ranks by ownership.
                top_indices = self._pcp_shard_owned(top_indices)
                k, v = k[top_indices], v[top_indices]
                q = q[top_indices]
                residual = residual[top_indices]
                self.metadata.imp_indices = top_indices
                # Positions can be 1D (text RoPE) or 2D (M-RoPE: (3, N)).
                # Slice along the token axis in both cases.
                if self.metadata.positions.ndim == 1:
                    self.metadata.positions = self.metadata.positions[top_indices]
                else:
                    self.metadata.positions = self.metadata.positions[:, top_indices]
                if attn_output is None:
                    attn_output = torch.empty_like(q)
                else:
                    attn_output = attn_output[:top_indices.shape[0]]
                _cb_use_sdpa = (
                    os.environ.get("LMCACHE_CACHEBLEND_USE_SDPA_MASK", "0")
                    == "1"
                )
                attn_metadata.update_from_top_indices(
                    top_indices, skip_dense_mask=not _cb_use_sdpa,
                )
                self._last_imp_indices = top_indices.detach().clone()
                old_k[top_indices] = k
                old_v[top_indices] = v
                return q, old_k, old_v, residual, attn_output, attn_metadata

            diff_t0 = 0.0
            if timing_enabled:
                if q.is_cuda:
                    torch.cuda.synchronize()
                diff_t0 = time.perf_counter()
            candidate_indices = self._get_candidate_indices(
                attn_mask=attn_mask,
                total_len=total_len,
                device=q.device,
            )
            if candidate_indices is not None and candidate_indices.numel() == 0:
                self.metadata.imp_indices = None
                if attn_output is None:
                    attn_output = torch.empty_like(q)
                return q, k, v, residual, attn_output, attn_metadata

            # Compute diff_k only on non-suffix tokens; suffix is always
            # recomputed (matching original CacheBlend's approach).
            non_suffix_len = total_len - suffix_len
            _dk_chunk = int(os.environ.get("SAGE_BLEND_CHUNK_SIZE", "0"))
            if _dk_chunk > 0 and non_suffix_len > _dk_chunk:
                # Chunk the per-token L2 so the (k - old_k)^2 fp32 intermediate
                # is bounded by chunk_size rows instead of full-N (~1 GiB at
                # 250K, which OOMs under PCP's tight budget). The per-token sum
                # is independent across tokens, so chunking is exact.
                diff_k = torch.empty(
                    non_suffix_len, dtype=torch.float32, device=k.device,
                )
                for _s in range(0, non_suffix_len, _dk_chunk):
                    _e = min(_s + _dk_chunk, non_suffix_len)
                    diff_k[_s:_e] = torch.sum(
                        (k[_s:_e].to(torch.float32)
                         - old_k[_s:_e].to(torch.float32)) ** 2,
                        dim=[1],
                    )
            else:
                diff_k = torch.sum(
                    (k[:non_suffix_len].to(torch.float32)
                     - old_k[:non_suffix_len].to(torch.float32)) ** 2,
                    dim=[1],
                )
            # ── TP fix: diff_k reduces over LOCAL KV heads only. At
            # TP > 1 each rank produces a different per-token L2 score
            # because each holds a different head shard. Without an
            # all-reduce, each rank's topk picks different indices →
            # Pass 2 slices Q/K/V at different rows on each rank →
            # incoherent cross-attention → accuracy collapse. SUM
            # across ranks gives every rank the same global score so
            # topk picks identical indices everywhere. Same fix as the
            # magnet path; topk is scale-invariant so no normalize
            # needed.
            try:
                from vllm.distributed import (
                    get_tensor_model_parallel_world_size, get_tp_group,
                )
                _diff_tp_world = get_tensor_model_parallel_world_size()
            except Exception:
                _diff_tp_world = 1
            if _diff_tp_world > 1:
                try:
                    import torch.distributed as _dist
                    _dist.all_reduce(
                        diff_k, op=_dist.ReduceOp.SUM,
                        group=get_tp_group().device_group,
                    )
                except Exception as _e:
                    logger.warning(
                        "[SAGE_TP_FIX] diff_k all_reduce failed (%s); "
                        "per-rank diff will diverge", _e,
                    )
            # SAGE_DUMP_DIFFK (debug): dump the per-token KV-damage (diff_k) at
            # the check layer to inspect whether a cut's residual damage is
            # CONCENTRATED or DIFFUSE. One file per (request, check-layer call).
            if os.environ.get("SAGE_DUMP_DIFFK", "0") == "1":
                _dd = os.environ.get("SAGE_DUMP_DIFFK_DIR", "/tmp/diffk_dump")
                os.makedirs(_dd, exist_ok=True)
                _n = len([f for f in os.listdir(_dd) if f.endswith(".pt")])
                torch.save({
                    "diff_k": diff_k.detach().float().cpu(),
                    "non_suffix_len": int(non_suffix_len),
                    "layer_id": int(layer_id),
                    "positions": (self.metadata.positions.detach().cpu()
                                  if self.metadata.positions is not None else None),
                }, os.path.join(_dd, f"diffk_{_n:04d}.pt"))
            if self.metadata.capture_full_ranking:
                if candidate_indices is not None:
                    # Filter candidate_indices to non-suffix range
                    cand_mask = candidate_indices < non_suffix_len
                    ns_candidates = candidate_indices[cand_mask]
                    if ns_candidates.numel() > 0:
                        score_view = diff_k[ns_candidates]
                        ranked_local = torch.argsort(score_view, descending=True)
                        full_ranking = ns_candidates[ranked_local]
                    else:
                        full_ranking = torch.argsort(diff_k, descending=True)
                else:
                    full_ranking = torch.argsort(diff_k, descending=True)
                self._last_full_importance_ranking = full_ranking.detach().clone()

            if scoring_only:
                self.metadata.imp_indices = None
                if attn_output is None:
                    attn_output = torch.empty_like(q)
                return q, k, v, residual, attn_output, attn_metadata

            # Select topk from non-suffix tokens only
            base_topk_num = int(non_suffix_len * ratio)
            base_topk_num = max(base_topk_num, 1)
            if candidate_indices is not None:
                cand_mask = candidate_indices < non_suffix_len
                ns_candidates = candidate_indices[cand_mask]
                effective_len = int(ns_candidates.numel())
            else:
                ns_candidates = None
                effective_len = non_suffix_len
            topk_num = min(base_topk_num, effective_len)

            if ns_candidates is not None and ns_candidates.numel() > 0:
                top_local_indices = torch.topk(
                    diff_k[ns_candidates], k=topk_num
                ).indices
                top_indices = ns_candidates[top_local_indices]
            else:
                top_indices = torch.topk(diff_k, k=topk_num).indices

            # Append suffix when all layers are processed in this
            # pass (sync cacheblend or ptt=1.0). For incremental
            # (ptt<1.0), suffix is deferred to the final step to
            # avoid conflicts with the fused inject batch.
            if suffix_len > 0 and self.metadata.include_suffix:
                suffix_indices = torch.arange(
                    non_suffix_len, total_len,
                    device=top_indices.device,
                )
                top_indices = torch.cat([top_indices, suffix_indices])
            top_indices, _ = torch.sort(top_indices)
            # Stage-2 PCP: shard recompute across ranks by storage ownership.
            top_indices = self._pcp_shard_owned(top_indices)

            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]

            self.metadata.imp_indices = top_indices
            if self.metadata.positions.ndim == 1:
                self.metadata.positions = self.metadata.positions[top_indices]
            else:
                self.metadata.positions = self.metadata.positions[:, top_indices]
            if attn_output is None:
                attn_output = torch.empty_like(q)
            else:
                attn_output = attn_output[:len(top_indices)]
            _cb_use_sdpa = (
                os.environ.get("LMCACHE_CACHEBLEND_USE_SDPA_MASK", "0")
                == "1"
            )
            attn_metadata.update_from_top_indices(
                top_indices, skip_dense_mask=not _cb_use_sdpa,
            )
            self._last_imp_indices = self.metadata.imp_indices.detach().clone()
            if timing_enabled:
                if q.is_cuda:
                    torch.cuda.synchronize()
                diff_k_ms = (time.perf_counter() - diff_t0) * 1000.0

        if timing_enabled:
            if q.is_cuda:
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            logger.info(
                "[PROCESS_QKV_TIMING] Layer %d: total=%.3fms, rotary_emb=%.3fms, "
                "diff_k_topk=%.3fms",
                layer_id,
                total_ms,
                rotary_ms,
                diff_k_ms,
            )

        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
        else:
            return q, k, v, residual, attn_output, attn_metadata

    # NOTE(Jiayi): Exposing this `blend_layer` interface as we might
    # want to ochestrate the blending process elsewhere
    def blend_layer(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwiese retrieve + blending.
        """

        # TODO(Jiayi): store is currently not included in this function

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens)
        layerwise_retriever = self.cache_engine.retrieve_layer(tokens, mask, **kwargs)

        next(layerwise_retriever)
        yield

        for layer_id in range(self.num_layers):
            if self.enable_timing:
                retrieve_start = torch.cuda.Event(enable_timing=True)
                retrieve_end = torch.cuda.Event(enable_timing=True)
                compute_start = torch.cuda.Event(enable_timing=True)
                compute_end = torch.cuda.Event(enable_timing=True)
                retrieve_start.record()
            next(layerwise_retriever)
            if self.enable_timing:
                retrieve_end.record()
                compute_start.record()
            next(layerwise_model_executor)
            if self.enable_timing:
                compute_end.record()
                torch.cuda.synchronize()
                logger.info(
                    "[BLEND_LAYER_TIMING] Layer %d: retrieve=%.3fms, compute=%.3fms",
                    layer_id,
                    retrieve_start.elapsed_time(retrieve_end),
                    compute_start.elapsed_time(compute_end),
                )
            yield

        next(layerwise_retriever)
        self.metadata.clean()
        yield

    def blend(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform blending for the given tokens.
        """
        if isinstance(tokens, list):
            tokens = torch.tensor(tokens).cuda()
        self.metadata.attn_mask = mask

        blend_start_event = None
        blend_end_event = None
        blend_wall_t0 = None
        if self.enable_timing:
            blend_start_event = torch.cuda.Event(enable_timing=True)
            blend_end_event = torch.cuda.Event(enable_timing=True)
            blend_start_event.record()
            blend_wall_t0 = time.perf_counter()

        layerwise_blender = self.blend_layer(tokens, mask, **kwargs)

        for i in range(self.num_layers + 2):
            next(layerwise_blender)
        if self.enable_timing and blend_start_event is not None and blend_end_event is not None:
            assert blend_wall_t0 is not None
            blend_end_event.record()
            torch.cuda.synchronize()
            wall_time_ms = (time.perf_counter() - blend_wall_t0) * 1000.0
            gpu_time_ms = blend_start_event.elapsed_time(blend_end_event)
            logger.info(
                "[BLEND_TIMING] blend() wall_time=%.3fms, gpu_time=%.3fms for %d tokens",
                wall_time_ms,
                gpu_time_ms,
                int(tokens.shape[0]),
            )

    def blend_layer_from_gpu(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwise blending by reading KV cache directly from GPU paged memory.
        This is optimized for Sage concurrent prefill where the KV cache is already
        computed and stored in GPU paged memory, avoiding CPU round-trip overhead.

        Unlike blend_layer which fetches from CPU storage via retrieve_layer, this
        uses retrieve_layer_from_gpu to read directly from GPU paged memory.

        The flow for each layer:
        1. Read layer i from paged memory into buffer (via retrieve_layer_from_gpu)
        2. Process layer i (model computes new Q,K,V; blending modifies buffer)
        3. Write layer i back to paged memory (happens on next iteration)
        """
        # TODO(Jiayi): store is currently not included in this function

        max_layers_to_process = int(kwargs.get("max_layers_to_process", self.num_layers))
        if max_layers_to_process <= 0:
            raise ValueError(
                "max_layers_to_process must be >= 1 for blend_layer_from_gpu"
            )
        max_layers_to_process = min(max_layers_to_process, self.num_layers)

        self.metadata.positions = None
        self.metadata.imp_indices = None

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens)

        layerwise_gpu_retriever = self.cache_engine.retrieve_layer_from_gpu(
            tokens, mask,
            **kwargs
        )

        # SAGE blend per-layer timing instrumentation (zero-overhead).
        # Enable with SAGE_BLEND_PHASE_TIMING=1. Uses CUDA events recorded
        # inline (record() is a host-side enqueue, near-free) and syncs
        # ONCE at the very end to query elapsed_time(). Reports per-layer
        # retrieve vs compute_layer wall-time + min/avg/max stats.
        import os as _bdt_os
        import time as _bdt_t
        _bdt_enabled = _bdt_os.environ.get("SAGE_BLEND_PHASE_TIMING", "0") == "1"
        if _bdt_enabled:
            import torch as _bdt_torch
            _mk = lambda: _bdt_torch.cuda.Event(enable_timing=True)
            _ev_first_retr_s = _mk()
            _ev_first_retr_e = _mk()
            _ev_retr_s = [_mk() for _ in range(max_layers_to_process)]
            _ev_retr_e = [_mk() for _ in range(max_layers_to_process)]
            _ev_comp_s = [_mk() for _ in range(max_layers_to_process)]
            _ev_comp_e = [_mk() for _ in range(max_layers_to_process)]
            _ev_final_retr_s = _mk()
            _ev_final_retr_e = _mk()
            _bdt_t0_wall = _bdt_t.perf_counter()
            _ev_first_retr_s.record()
        next(layerwise_gpu_retriever)
        if _bdt_enabled:
            _ev_first_retr_e.record()
        yield

        for layer_id in range(max_layers_to_process):
            if _bdt_enabled:
                _ev_retr_s[layer_id].record()
            next(layerwise_gpu_retriever)
            if _bdt_enabled:
                _ev_retr_e[layer_id].record()
                _ev_comp_s[layer_id].record()
            next(layerwise_model_executor)
            if _bdt_enabled:
                _ev_comp_e[layer_id].record()
            yield

        # Final cleanup (write last layer back and finalize)
        if _bdt_enabled:
            _ev_final_retr_s.record()
        next(layerwise_gpu_retriever)
        if _bdt_enabled:
            _ev_final_retr_e.record()
            # ONE sync at the very end — all prior events have already been
            # enqueued, this just blocks until the GPU drains them so we
            # can call elapsed_time() safely.
            _bdt_torch.cuda.synchronize()
            _bdt_total_wall_ms = (_bdt_t.perf_counter() - _bdt_t0_wall) * 1000
            _bdt_first = _ev_first_retr_s.elapsed_time(_ev_first_retr_e)
            _bdt_final = _ev_final_retr_s.elapsed_time(_ev_final_retr_e)
            _t_retr = [
                _ev_retr_s[i].elapsed_time(_ev_retr_e[i])
                for i in range(max_layers_to_process)
            ]
            _t_comp = [
                _ev_comp_s[i].elapsed_time(_ev_comp_e[i])
                for i in range(max_layers_to_process)
            ]
            _retr_sum = sum(_t_retr) + _bdt_first + _bdt_final
            _comp_sum = sum(_t_comp)
            _L = max_layers_to_process
            logger.warning(
                "[BLEND_PHASE_TIMING] wall=%.0fms gpu_sum=%.0fms "
                "(retr=%.0fms[%.1f%%] comp=%.0fms[%.1f%%]) "
                "| L=%d retr/L: min=%.1f avg=%.1f max=%.1f "
                "| comp/L: min=%.1f avg=%.1f max=%.1f "
                "| first_retr=%.1f final_retr=%.1f",
                _bdt_total_wall_ms,
                _retr_sum + _comp_sum,
                _retr_sum,
                100 * _retr_sum / max(1.0, _bdt_total_wall_ms),
                _comp_sum,
                100 * _comp_sum / max(1.0, _bdt_total_wall_ms),
                _L,
                min(_t_retr), sum(_t_retr) / _L, max(_t_retr),
                min(_t_comp), sum(_t_comp) / _L, max(_t_comp),
                _bdt_first, _bdt_final,
            )

        self.metadata.clean()
        yield

    def blend_from_gpu(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        step_recompute_ratio: Optional[float] = None,
        capture_full_ranking: bool = False,
        save_boundary: bool = False,
        suffix_len: int = 0,
        include_suffix: bool = False,
        **kwargs,
    ):
        """
        Perform blending by reading KV cache directly from GPU paged memory.

        :param save_boundary: If True (layerwise only), save M-row boundary
            hidden states at end of pass for fused injection at the next
            layer group during decode.
        :param suffix_len: Number of suffix tokens (e.g., query) that should
            always be recomputed and excluded from diff_k selection.
        :param include_suffix: If True, append suffix tokens to M selection.
            Set True when all recomputation happens in this pass (no
            incremental steps follow). Set False when incremental steps
            will handle the suffix later.
        """
        if isinstance(tokens, list):
            tokens = torch.tensor(tokens).cuda()
        self.metadata.attn_mask = mask
        self.metadata.step_recompute_ratio = step_recompute_ratio
        self.metadata.capture_full_ranking = capture_full_ranking
        self.metadata.suffix_len = suffix_len
        self.metadata.include_suffix = include_suffix
        self.metadata.imp_indices = None
        self._last_imp_indices = None
        self._last_full_importance_ranking = None
        max_layers_to_process = int(
            kwargs.get("max_layers_to_process", self.num_layers)
        )
        if max_layers_to_process <= 0:
            raise ValueError("max_layers_to_process must be >= 1 in blend_from_gpu")
        max_layers_to_process = min(max_layers_to_process, self.num_layers)

        kwargs["max_layers_to_process"] = max_layers_to_process
        kwargs.pop("selected_token_indices", None)

        layerwise_blender = self.blend_layer_from_gpu(
            tokens,
            mask,
            **kwargs,
        )
        for _ in range(max_layers_to_process + 2):
            next(layerwise_blender)

        # Layerwise boundary: save M-row hidden states at end of pass so
        # fused injection can skip already-processed layers during decode.
        if capture_full_ranking and save_boundary:
            _bnd_h = getattr(self.layerwise_model, "_layerwise_out_hidden", None)
            _bnd_r = getattr(self.layerwise_model, "_layerwise_out_residual", None)
            if _bnd_h is not None and _bnd_r is not None:
                _N_total = int(tokens.shape[0])
                _imp = self._last_imp_indices
                _ranking = self._last_full_importance_ranking
                assert _ranking is not None and _ranking.numel() > 0, (
                    "capture_full_ranking=True but no ranking available"
                )
                _indices = (_imp if _imp is not None and _bnd_h.shape[0] == _imp.numel()
                            else _ranking)
                _indices = _indices.to(device=_bnd_h.device, dtype=torch.long)
                M = int(_indices.numel())
                self._scoring_boundary_hidden = _bnd_h.detach().clone()
                self._scoring_boundary_residual = _bnd_r.detach().clone()
                self._scoring_boundary_layer = max_layers_to_process
                _pos_to_row = torch.full(
                    (_N_total,), -1, dtype=torch.long, device=_bnd_h.device,
                )
                _pos_to_row[_indices] = torch.arange(M, device=_bnd_h.device)
                self._scoring_boundary_pos_to_row = _pos_to_row
