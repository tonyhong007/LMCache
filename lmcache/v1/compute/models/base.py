# SPDX-License-Identifier: Apache-2.0
# Standard
import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

# Third Party
from torch import nn
import torch
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)

logger = logging.getLogger(__name__)

# First Party
from lmcache.v1.compute.attention.utils import infer_attn_backend_from_vllm
from lmcache.v1.compute.positional_encoding import (
    get_fused_rope,
    get_fused_rope_from_rotary_emb,
)

# TODO(Jiayi): A few things need to be tested/supported:
# TP, PP, Multimodal


def _magnet_alpha_block(
    q_grouped: "torch.Tensor",
    k_ctx_heads: "torch.Tensor",
    scale: float,
    bf16_scoring: bool,
) -> "torch.Tensor":
    """Per-key α = mean over (heads, groups, queries) of the softmax
    attention probability. Returns values in [0, 1] — each row of the
    softmax sums to 1, so averaging across all three dims yields a
    probability-scale score independent of Q_s.

    Why mean and not sum over Q_s: top-k is invariant under sum/mean
    (monotonic), but threshold comparisons are not. Sum-over-Q_s makes
    the score range [0, Q_s], so a fixed threshold means different
    things when Q_s changes (pre-TTFT vs decode-time rescoring). Mean
    keeps the threshold Q_s-invariant and interpretable (above 1/N =
    above uniform attention). For top-k mode this is a pure refactor."""
    if not bf16_scoring:
        q_grouped = q_grouped.to(torch.float32)
        k_ctx_heads = k_ctx_heads.to(torch.float32)
    # Block over the query dim: softmax rows are independent per query
    # token, so accumulating per-block partial sums is numerically EXACT
    # (identical fp32 softmax per row). Without blocking the [kv, g, Q_s,
    # ctx] logits tensor is ~6 GB at Q_s~1.7K x ctx~26K on TP=1 (all heads
    # on one GPU) and OOMs 40GB cards. SAGE_MAGNET_QBLOCK=0 disables.
    import os as _os
    _blk = int(_os.environ.get("SAGE_MAGNET_QBLOCK", "256"))
    Q_s = q_grouped.shape[0]
    if _blk <= 0 or Q_s <= _blk:
        logits = torch.einsum(
            "qkgd,nkd->kgqn", q_grouped, k_ctx_heads,
        ) * scale
        probs = torch.softmax(logits.float(), dim=-1)
        return probs.sum(dim=2).mean(dim=(0, 1))
    acc = None
    for _s in range(0, Q_s, _blk):
        logits = torch.einsum(
            "qkgd,nkd->kgqn", q_grouped[_s:_s + _blk], k_ctx_heads,
        ) * scale
        part = torch.softmax(logits.float(), dim=-1).sum(dim=2)
        acc = part if acc is None else acc + part
        del logits
    return acc.mean(dim=(0, 1))

class LMCBaseModel(nn.Module, ABC):
    def __init__(
        self,
        vllm_model,
        blender,
        enable_sparse: bool = False,
    ):
        super().__init__()
        self.vllm_model = vllm_model

        self.num_layers = len(vllm_model.model.layers)

        self.vllm_attn_layers = []
        self.lmc_attn_layers = []
        for i in range(self.num_layers):
            vllm_attn = vllm_model.model.layers[i].self_attn.attn
            self.vllm_attn_layers.append(vllm_attn)

            self.lmc_attn_layers.append(
                infer_attn_backend_from_vllm(vllm_attn, enable_sparse)
            )

        # NOTE(Jiayi): better not to pass the blender in init
        # if we want to make this LMCModel more general.
        self.blender = blender

        # Positional-recovery RoPE. Hybrid-RoPE models (Gemma 3: sliding
        # layers theta=10K vs global layers theta=1M + linear scaling) need
        # a PER-LAYER rope — re-encoding cached K with layer 0's frequencies
        # scrambles the global (retrieval-critical) layers. vLLM's
        # get_rope() LRU-caches rotary objects, so same-rope layers share
        # one object and identity-dedupe detects hybrids cheaply.
        _layer_rembs = [
            _l.self_attn.rotary_emb for _l in vllm_model.model.layers
        ]
        _uniform_rope = all(_r is _layer_rembs[0] for _r in _layer_rembs)

        # fused_rotary_emb_per_layer is None for uniform-RoPE models
        # (Qwen/Llama): they keep the legacy single-rope path below,
        # byte-for-byte. Only hybrid models populate the per-layer list.
        self.fused_rotary_emb_per_layer = None
        if not _uniform_rope:
            _rope_cache: dict = {}
            _per_layer = []
            for _remb in _layer_rembs:
                _key = id(_remb)
                if _key not in _rope_cache:
                    _rope_cache[_key] = get_fused_rope_from_rotary_emb(_remb)
                _per_layer.append(_rope_cache[_key])
            if all(_fr is not None for _fr in _per_layer):
                self.fused_rotary_emb_per_layer = _per_layer
                logger.info(
                    "Hybrid-RoPE model: built %d distinct positional-"
                    "recovery ropes across %d layers.",
                    len(_rope_cache), len(_per_layer),
                )
            else:
                logger.warning(
                    "Hybrid-RoPE model but per-layer FusedRope build "
                    "failed; falling back to layer-0 rope for recovery "
                    "(blend accuracy will be degraded)."
                )

        # remove hard code
        rotary_emb = vllm_model.model.layers[0].self_attn.rotary_emb
        head_dim = rotary_emb.head_size
        max_position_embeddings = rotary_emb.max_position_embeddings
        # Keep the validated unscaled path unchanged; static YaRN must use
        # the model's full extended table and magnitude-aware recovery.
        rope_scaling = None
        base = rotary_emb.base
        is_neox_style = rotary_emb.is_neox_style
        dtype = rotary_emb.dtype
        if self.fused_rotary_emb_per_layer is not None:
            self.fused_rotary_emb = self.fused_rotary_emb_per_layer[0]
        elif isinstance(rotary_emb, YaRNScalingRotaryEmbedding):
            self.fused_rotary_emb = get_fused_rope_from_rotary_emb(rotary_emb)
            if self.fused_rotary_emb is None:
                raise RuntimeError("Static YaRN positional recovery validation failed")
        else:
            self.fused_rotary_emb = get_fused_rope(
                head_dim,
                rotary_dim=head_dim,
                max_position=max_position_embeddings,
                base=base,
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                dtype=dtype,
            )

    @abstractmethod
    def _process_qkv(self, q, k, v, layer):
        """Process QKV tensors. Model-specific implementation."""
        pass

    def embed_tokens_mm_aware(self, input_ids: "torch.Tensor"):
        """Embed token ids, substituting multimodal (vision) embeddings for
        placeholder tokens when the SAGE blender has stashed them.

        Mirrors the mm-substitution side-channel in ``compute_layer`` so that
        layer-0 partition scoring (and the pipelined L0) see real vision
        embeddings instead of ``<|video_pad|>`` vocab noise (Risk R1). Falls
        back to a plain vocab lookup when no mm is stashed (text-only).
        """
        input_ids = input_ids.cuda()
        mm_embeds = getattr(self.vllm_model, "_lmcache_blender_mm_embeds", None)
        is_mm = getattr(self.vllm_model, "_lmcache_blender_is_mm", None)
        outer = getattr(self.vllm_model, "_lmcache_outer_mm_model", None)
        if outer is not None and mm_embeds is not None and is_mm is not None:
            is_mm_dev = is_mm.to(input_ids.device)
            mm_embeds_dev = mm_embeds.to(input_ids.device)
            return outer.embed_input_ids(
                input_ids,
                multimodal_embeddings=(mm_embeds_dev,),
                is_multimodal=is_mm_dev,
            )
        return self.vllm_model.embed_input_ids(input_ids)

    @torch.no_grad()
    def score_layer0_qk(self, token_ids: "torch.Tensor"):
        """Run layer 0 (embed -> LN -> QKV -> RoPE) over ``token_ids`` and
        return post-RoPE GQA-grouped (q0 [N, n_kv, g, d], k0 [N, n_kv, d]).

        Read-only: writes no KV and mutates no per-request state — it only
        materializes the layer-0 query/key vectors used to place smart
        partition cuts for the shared repair machinery.
        """
        layer = self.vllm_model.model.layers[0]
        hidden = self.embed_tokens_mm_aware(token_ids)
        N = int(hidden.shape[0])
        positions = torch.arange(N, device=hidden.device, dtype=torch.long)
        # Layer-0 input layernorm (residual is None at the first layer).
        hidden = layer.input_layernorm(hidden)
        qkv, _ = layer.self_attn.qkv_proj(hidden)
        q, k, v = qkv.split(
            [
                layer.self_attn.q_size,
                layer.self_attn.kv_size,
                layer.self_attn.kv_size,
            ],
            dim=-1,
        )
        q, k, v = self._process_qkv(q, k, v, layer)
        q, k = layer.self_attn.rotary_emb(positions, q, k)
        num_kv_heads = self.vllm_attn_layers[0].num_kv_heads
        num_heads = self.vllm_attn_layers[0].num_heads
        head_size = self.vllm_attn_layers[0].head_size
        g = num_heads // num_kv_heads
        q0 = q.reshape(N, num_kv_heads, g, head_size)
        k0 = k.reshape(N, num_kv_heads, head_size)
        return q0, k0

    def _manual_causal_attn(self, q, k, v, layer_idx, N, band_w=None):
        """Causal attention for the scoring forward (no KV cache / backend).
        q:[N, nh*d] k,v:[N, nkv*d] -> attn_out [N, nh*d]. TP=1 assumed.
        band_w: if set, restrict each query to keys in [i-band_w, i] (local
        window).

        Prefers FlashAttention (the same kernel family vLLM's backend uses):
        native GQA, no N*N mask, and ``window_size`` gives true O(N*w) banded
        attention. Falls back to SDPA (+ explicit mask for the band) when flash
        is unavailable / non-CUDA / fp32."""
        al = self.vllm_attn_layers[layer_idx]
        nh, nkv, hd = al.num_heads, al.num_kv_heads, al.head_size
        try:
            from flash_attn import flash_attn_func as _fa
        except Exception:
            _fa = None
        if _fa is not None and q.is_cuda and q.dtype in (
            torch.float16, torch.bfloat16
        ):
            # flash layout: q[B,S,nh,d], k/v[B,S,nkv,d] (GQA native).
            qf = q.reshape(1, N, nh, hd)
            kf = k.reshape(1, N, nkv, hd)
            vf = v.reshape(1, N, nkv, hd)
            ws = (int(band_w), 0) if band_w is not None else (-1, -1)
            out = _fa(qf, kf, vf, causal=True, window_size=ws)   # [1,N,nh,d]
            return out.reshape(N, nh * hd)
        # ---- SDPA fallback ----
        import torch.nn.functional as F
        g = nh // nkv
        q = q.view(N, nh, hd).transpose(0, 1)             # [nh, N, d]
        k = k.view(N, nkv, hd).repeat_interleave(g, dim=1).transpose(0, 1)
        v = v.view(N, nkv, hd).repeat_interleave(g, dim=1).transpose(0, 1)
        if band_w is None:
            out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True,
            )
        else:
            i = torch.arange(N, device=q.device)
            mask = (i.view(N, 1) >= i.view(1, N)) & \
                   (i.view(1, N) >= i.view(N, 1) - int(band_w))   # causal band
            out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                attn_mask=mask.view(1, 1, N, N),
            )
        return out.squeeze(0).transpose(0, 1).reshape(N, nh * hd)

    def score_layerN_qk(self, token_ids: "torch.Tensor", layer_idx: int,
                        band_w=None):
        """Like score_layer0_qk but runs a real forward through layers
        0..layer_idx-1 (manual attention + MLP) and returns the post-RoPE
        GQA-grouped q/k at ``layer_idx``. Read-only (no KV write). TP=1.
        band_w: if set, intermediate layers use local-window attention
        (cheap-context prototype) instead of dense."""
        if layer_idx <= 0:
            return self.score_layer0_qk(token_ids)
        hidden = self.embed_tokens_mm_aware(token_ids)
        N = int(hidden.shape[0])
        positions = torch.arange(N, device=hidden.device, dtype=torch.long)
        residual = None
        for l in range(layer_idx + 1):
            layer = self.vllm_model.model.layers[l]
            if residual is None:
                residual = hidden
                h = layer.input_layernorm(hidden)
            else:
                h, residual = layer.input_layernorm(hidden, residual)
            qkv, _ = layer.self_attn.qkv_proj(h)
            q, k, v = qkv.split(
                [layer.self_attn.q_size, layer.self_attn.kv_size,
                 layer.self_attn.kv_size], dim=-1,
            )
            q, k, v = self._process_qkv(q, k, v, layer)
            q, k = layer.self_attn.rotary_emb(positions, q, k)
            if l == layer_idx:
                al = self.vllm_attn_layers[l]
                g = al.num_heads // al.num_kv_heads
                qN = q.reshape(N, al.num_kv_heads, g, al.head_size)
                kN = k.reshape(N, al.num_kv_heads, al.head_size)
                return qN, kN
            # finish this layer to feed the next
            attn_out = self._manual_causal_attn(q, k, v, l, N, band_w=band_w)
            out, _ = layer.self_attn.o_proj(attn_out)
            h2, residual = layer.post_attention_layernorm(out, residual)
            hidden = layer.mlp(h2)
        raise RuntimeError("unreachable")

    @torch.compile
    def compute_layer(
        self,
        input_ids: torch.Tensor,
    ):
        input_ids = input_ids.cuda()
        # Multimodal substitution side-channel: when SAGE blender is
        # rerunning the model on a multimodal prompt, the adapter sets
        # `_lmcache_blender_mm_embeds` and `_lmcache_blender_is_mm` on
        # the vllm_model so that vision_pad tokens get their proper
        # encoder embeddings instead of meaningless text vocab lookups.
        # Without this, recompute corrupts vision-token KV at any ratio
        # > 0 because vocab embeddings for `<|video_pad|>` are noise.
        mm_embeds = getattr(self.vllm_model, "_lmcache_blender_mm_embeds", None)
        is_mm = getattr(self.vllm_model, "_lmcache_blender_is_mm", None)
        outer = getattr(self.vllm_model, "_lmcache_outer_mm_model", None)
        # Optional fast path: skip deepstack injection during the
        # blender's recompute. Vision tokens still get their MAIN
        # embedding via masked_scatter; multi-scale deepstack is
        # skipped. Used for TTFT-mode measurements at very long context.
        _skip_deepstack = (
            os.environ.get("LMC_BLENDER_SKIP_DEEPSTACK", "0") == "1"
        )
        # Chunk the embed step for very long contexts to keep the TP
        # all-reduce NCCL transient buffer small (one (N, hidden) all-
        # reduce at 250K = ~3-5 GiB transient; splitting into batches
        # bounds each call's transient at ~chunk_size / N × peak).
        _embed_batch = int(
            os.environ.get("LMC_BLEND_EMBED_BATCH", "0")
        )

        def _chunked_embed(model, ids):
            n = ids.shape[0]
            if _embed_batch <= 0 or n <= _embed_batch:
                return model.embed_input_ids(ids)
            out = None
            for _s in range(0, n, _embed_batch):
                _e = min(_s + _embed_batch, n)
                _c = model.embed_input_ids(ids[_s:_e])
                if out is None:
                    out = torch.empty(
                        n, _c.shape[-1],
                        device=_c.device, dtype=_c.dtype,
                    )
                out[_s:_e].copy_(_c)
                del _c
            return out

        if (
            outer is not None
            and mm_embeds is not None
            and is_mm is not None
        ):
            is_mm_dev = is_mm.to(input_ids.device)
            # Models WITHOUT deepstack (e.g. Qwen2.5-VL) have no `visual_dim`;
            # their mm_embeds are already full hidden width (one row per video
            # token via the video_embeds fallback). They take the direct
            # main-embed substitution path — NOT the //4 deepstack channel slice,
            # and NOT outer.embed_input_ids's deepstack injection.
            _visual_dim = getattr(outer, "visual_dim", None)
            _has_deepstack = _visual_dim is not None
            if _skip_deepstack or not _has_deepstack:
                # Substitute MAIN embedding only (first `visual_dim`
                # channels of the encoder output). Skip the multi-scale
                # deepstack injection. mm_embeds may be CPU (adapter's
                # memory-saving path) or GPU; handle both.
                inner_lm = self.vllm_model
                if _visual_dim is None:
                    # No deepstack: embeds are already full hidden width.
                    _visual_dim = mm_embeds.shape[-1]
                base_embeds = _chunked_embed(inner_lm, input_ids)
                if mm_embeds.is_cuda:
                    if mm_embeds.shape[-1] == _visual_dim:
                        main_embeds = mm_embeds
                    else:
                        main_embeds = mm_embeds[:, :_visual_dim].contiguous()
                    base_embeds[is_mm_dev] = main_embeds.to(base_embeds.dtype)
                else:
                    # Stream MM rows CPU → GPU in batches.
                    mm_indices = is_mm_dev.nonzero(
                        as_tuple=False,
                    ).squeeze(-1)
                    n_mm = int(mm_indices.shape[0])
                    take = min(n_mm, mm_embeds.shape[0])
                    _mm_batch = int(os.environ.get(
                        "LMC_BLENDER_MM_BATCH", "32768"
                    ))
                    for s in range(0, take, _mm_batch):
                        e = min(s + _mm_batch, take)
                        slc = mm_embeds[s:e]
                        if slc.shape[-1] != _visual_dim:
                            slc = slc[:, :_visual_dim]
                        slc_dev = slc.to(
                            input_ids.device, non_blocking=True,
                        ).to(base_embeds.dtype)
                        base_embeds[mm_indices[s:e]] = slc_dev
                        del slc_dev
                hidden_states = base_embeds
            else:
                # Full MM pipeline: substitute + deepstack injection.
                # outer.embed_input_ids needs mm_embeds on GPU.
                mm_embeds_dev = mm_embeds.to(input_ids.device)
                hidden_states = outer.embed_input_ids(
                    input_ids,
                    multimodal_embeddings=(mm_embeds_dev,),
                    is_multimodal=is_mm_dev,
                )
        else:
            hidden_states = _chunked_embed(self.vllm_model, input_ids)
        residual = None

        attn_output = None

        # TODO(Jiayi): Need to build `attn_metadata` more elegantly.
        attn_metadata = self.lmc_attn_layers[0].init_attn_metadata(
            input_ids=input_ids,
        )
        layers = self.vllm_model.model.layers[
            self.vllm_model.model.start_layer : self.vllm_model.model.end_layer
        ]
        last_layer_idx = len(layers) - 1

        # DEBUG: track hidden_states magnitudes at key layers + suffix
        # tokens to spot where chunked recompute diverges from baseline.
        _dbg = os.environ.get("LMC_DEBUG_HS", "0") == "1"
        if _dbg:
            n = hidden_states.shape[0]
            sfx_len = 16  # match probe's suffix_len
            sfx_start = max(0, n - sfx_len)
            logger.info(
                "[DBG_HS] L0_pre n=%d hs_mean_abs=%.4f sfx_mean_abs=%.4f "
                "outer=%s mm_set=%s",
                n,
                hidden_states.abs().mean().item(),
                hidden_states[sfx_start:].abs().mean().item(),
                "yes" if outer is not None else "no",
                "yes" if (mm_embeds is not None and is_mm is not None) else "no",
            )

        # Chunk per-token ops on long prefixes to bound peak memory.
        # Phase A (input_layernorm + qkv_proj + _process_qkv) and Phase B
        # (o_proj + post_attention_layernorm + MLP) are chunked. Blender
        # + flash attention are not chunked — they need full-prefix Q/K/V
        # for diff_k scoring / preselection.
        #
        # DISABLED by default — only needed for very long contexts
        # (e.g. 250K+ video MM) where per-layer (N, hidden) tensors +
        # TP all-reduce transients OOM at the full-N path. Opt-in via
        # `SAGE_BLEND_CHUNK_SIZE=<N>` (e.g. 32768). Default 0 = off.
        chunk_size = int(os.environ.get("SAGE_BLEND_CHUNK_SIZE", "0"))

        # On full-N pre-selection layers, chunked attention may store its
        # output in the consumed Q region of the fused QKV allocation.  Keep
        # that allocation across the layer boundary so Phase B can write its
        # FFN output into Q and the next layer can project in-place, one token
        # chunk at a time.  This removes both the standalone (N, hidden)
        # Phase-B output and the next layer's second fused-QKV allocation.
        # The buffer is cleared as soon as selection changes N to M.
        reusable_qkv_full = None

        # ── PCP range-sharded recompute (full-N layers) ──
        # Before token selection, each PCP rank processes only its contiguous
        # token range [a, b) end-to-end (per-token ops are range-exact), and
        # gathers ONLY the K/V needed as attention keys. This avoids the full-N
        # qkv / hidden / residual tensors that OOM under PCP's unsharded
        # weights. At the check layer we gather q/k/v/residual to full-N and
        # fall into the normal selection path (process_qkv unchanged). Gated on
        # SAGE_PCP_SHARD_FULLN + pcp world_size>1; non-PCP path is untouched.
        _pcp_rg = None
        if os.environ.get("SAGE_PCP_SHARD_FULLN", "1") == "1":
            try:
                from vllm.distributed.parallel_state import get_pcp_group
                _g = get_pcp_group()
                if _g is not None and _g.world_size > 1:
                    _pcp_rg = _g
            except Exception:
                _pcp_rg = None
        _check_layers = set(self.blender.common_metadata.check_layers or [])
        _first_check = min(_check_layers) if _check_layers else -1
        _range_active = False
        _rg_a = _rg_b = _rg_N = 0
        _rg_sizes = None

        for idx, layer in enumerate(layers):
            # Enter range mode at the first full-N layer (before any selection).
            if (
                _pcp_rg is not None
                and not _range_active
                and self.blender.metadata.imp_indices is None
            ):
                _rg_N = hidden_states.shape[0]
                _P = _pcp_rg.world_size
                _R = _pcp_rg.rank_in_group
                _bnd = [(r * _rg_N) // _P for r in range(_P + 1)]
                _rg_sizes = [_bnd[r + 1] - _bnd[r] for r in range(_P)]
                _rg_a, _rg_b = _bnd[_R], _bnd[_R + 1]
                hidden_states = hidden_states[_rg_a:_rg_b].contiguous()
                if residual is not None:
                    residual = residual[_rg_a:_rg_b].contiguous()
                _range_active = True

            num_tokens = hidden_states.shape[0]
            qkv_split_sizes = [
                layer.self_attn.q_size,
                layer.self_attn.kv_size,
                layer.self_attn.kv_size,
            ]

            # --- Phase A: layernorm + QKV projection (per-token, chunked) ---
            if chunk_size <= 0 or num_tokens <= chunk_size:
                if residual is None:
                    residual = hidden_states
                    hidden_states = layer.input_layernorm(hidden_states)
                else:
                    hidden_states, residual = layer.input_layernorm(
                        hidden_states, residual,
                    )

                qkv, _ = layer.self_attn.qkv_proj(hidden_states)
                q, k, v = qkv.split(qkv_split_sizes, dim=-1)
                q, k, v = self._process_qkv(q, k, v, layer)
            else:
                # Pre-allocate one fused (N, q_size + 2*kv_size) buffer
                # for Q/K/V and write each chunk's outputs directly into
                # its slice. Q/K/V become views — no torch.cat, so we
                # never pay the cat-time double allocation. residual is
                # passed through at layer 0 (alias of hidden_states). On
                # later layers fused RMSNorm updates the existing residual
                # slices in place, avoiding another full-context buffer.
                residual_passthrough = residual is None
                q_size = qkv_split_sizes[0]
                kv_size = qkv_split_sizes[1]
                qkv_shape = (num_tokens, q_size + 2 * kv_size)
                if (
                    reusable_qkv_full is not None
                    and tuple(reusable_qkv_full.shape) == qkv_shape
                    and reusable_qkv_full.dtype == hidden_states.dtype
                    and reusable_qkv_full.device == hidden_states.device
                ):
                    qkv_full = reusable_qkv_full
                    reusable_qkv_full = None
                else:
                    # A shape change (normally full N -> selected M) makes
                    # the carried full-context allocation unnecessary.
                    reusable_qkv_full = None
                    qkv_full = torch.empty(
                        qkv_shape,
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                q = qkv_full[:, :q_size]
                k = qkv_full[:, q_size:q_size + kv_size]
                v = qkv_full[:, q_size + kv_size:]
                for start in range(0, num_tokens, chunk_size):
                    end = min(start + chunk_size, num_tokens)
                    hs_c = hidden_states[start:end]

                    if residual_passthrough:
                        hs_c = layer.input_layernorm(hs_c)
                    else:
                        residual_c = residual[start:end]
                        hs_c, res_c = layer.input_layernorm(
                            hs_c, residual_c,
                        )
                        # vLLM's fused residual RMSNorm updates residual_c
                        # in place. Keep a correctness fallback for custom
                        # norms that return a distinct tensor, without
                        # allocating a second full-context residual buffer.
                        if res_c.data_ptr() != residual_c.data_ptr():
                            residual_c.copy_(res_c)

                    qkv_c, _ = layer.self_attn.qkv_proj(hs_c)
                    q_c, k_c, v_c = qkv_c.split(qkv_split_sizes, dim=-1)
                    q_c, k_c, v_c = self._process_qkv(q_c, k_c, v_c, layer)
                    q[start:end] = q_c
                    k[start:end] = k_c
                    v[start:end] = v_c

                if residual_passthrough:
                    residual = hidden_states
                else:
                    del hidden_states

            num_heads = self.vllm_attn_layers[idx].num_heads
            num_kv_heads = self.vllm_attn_layers[idx].num_kv_heads
            head_size = self.vllm_attn_layers[idx].head_size

            # SAGE_PCP_SHARD_FFN: per-layer scratchpad indicating whether we
            # deferred the post-attention all-gather. Must be initialized
            # before the if/else for pre-check vs post-check branches —
            # pre-check branch never sets it, but the last-layer check + the
            # end-of-Phase-B gather below both READ it on every iteration.
            _layer_pcp_shard_state = None
            _attn_output_reuses_q = False
            # SAGE_PCP_ZIGZAG: inverse permutation tensor to restore
            # sorted-by-_imp order after the rank-major all_gather.
            # None means no permutation needed (contiguous-range path
            # produces gathered data that is already in sorted order).
            _zigzag_perm = None

            if _range_active and idx not in _check_layers:
                # ── PCP pre-check range recompute ──
                # q/k/v are this rank's contiguous token range [a,b) (Phase A
                # ran on the range slice — per-token, exact). Rotary on the
                # range positions; gather k/v to full-N for the attention keys;
                # each range query at global pos a+j attends [0, a+j] via flash
                # bottom-right causal (keys truncated to b). Output stays range
                # and Phase B (per-token) runs on the range — no full-N q /
                # hidden / attn_output ever materializes.
                import dataclasses as _dc2
                self.blender._ensure_positions(q.device, _rg_N)
                _pos = self.blender.metadata.positions
                if _pos is not None:
                    _pos_r = (
                        _pos[_rg_a:_rg_b] if _pos.ndim == 1
                        else _pos[:, _rg_a:_rg_b]
                    ).contiguous()
                    q, k = layer.self_attn.rotary_emb(_pos_r, q, k)
                q = q.view(-1, num_heads, head_size)
                k = k.view(-1, num_kv_heads, head_size)
                v = v.view(-1, num_kv_heads, head_size)
                k_full = _pcp_rg.all_gatherv(
                    k.contiguous(), dim=0, sizes=_rg_sizes)
                v_full = _pcp_rg.all_gatherv(
                    v.contiguous(), dim=0, sizes=_rg_sizes)
                _L = _rg_b - _rg_a
                attn_output = k_full.new_empty((_L, num_heads, head_size))
                if _L > 0:
                    _sdt = attn_metadata.query_start_loc.dtype
                    m_range = _dc2.replace(
                        attn_metadata, original_q_positions=None,
                        query_start_loc=torch.tensor(
                            [0, _L], dtype=_sdt, device=k_full.device),
                        cu_seqlens_k=torch.tensor(
                            [0, _rg_b], dtype=_sdt, device=k_full.device),
                        seq_lens=torch.tensor(
                            [_rg_b], dtype=_sdt, device=k_full.device),
                        max_query_len=_L, max_seq_len=_rg_b,
                    )
                    attn_output = self.lmc_attn_layers[idx].forward_contiguous(
                        q.contiguous(), k_full[:_rg_b].contiguous(),
                        v_full[:_rg_b].contiguous(), attn_output, m_range,
                    )
                del k_full, v_full, q, k, v
                try:
                    del qkv_full
                except (UnboundLocalError, NameError):
                    pass
                attn_output = attn_output.view(-1, num_heads * head_size)
            else:
                if _range_active and idx in _check_layers:
                    # ── Check layer: gather this rank's range q/k/v/residual
                    # back to full-N so process_qkv's diff_k + global top-M
                    # selection run unchanged. After selection q/k/v collapse
                    # to the M selected tokens, so the full-N q is transient.
                    q = _pcp_rg.all_gatherv(
                        q.contiguous(), dim=0, sizes=_rg_sizes)
                    k = _pcp_rg.all_gatherv(
                        k.contiguous(), dim=0, sizes=_rg_sizes)
                    v = _pcp_rg.all_gatherv(
                        v.contiguous(), dim=0, sizes=_rg_sizes)
                    residual = _pcp_rg.all_gatherv(
                        residual.contiguous(), dim=0, sizes=_rg_sizes)
                    _range_active = False

                q, k, v, residual, attn_output, attn_metadata = (
                    self.blender.process_qkv(
                        q, k, v, residual, idx, attn_output, attn_metadata
                    )
                )
                _attn_output_reuses_q = (
                    attn_output is not None
                    and q.numel() == attn_output.numel()
                    and q.data_ptr() == attn_output.data_ptr()
                )

                q = q.view(-1, num_heads, head_size)
                k = k.view(-1, num_kv_heads, head_size)
                v = v.view(-1, num_kv_heads, head_size)
                attn_output = attn_output.view(-1, num_heads, head_size)

                # ── Stage-2 PCP recompute sharding (selected M tokens) ──
                # process_qkv already wrote ALL selected tokens' recomputed K/V
                # into old_k, so keys are correct on every rank. Shard the
                # [M x N] attention by a contiguous range of the SORTED selected
                # tokens; truncate keys so flash's bottom-right causal lands at
                # each query's own position; all-gather outputs (rank-major ==
                # sorted == full M).
                _imp = self.blender.metadata.imp_indices
                _pcp_g = None
                if (
                    _imp is not None
                    and os.environ.get("SAGE_PCP_SHARD_ATTN", "1") == "1"
                ):
                    try:
                        from vllm.distributed.parallel_state import get_pcp_group
                        _g = get_pcp_group()
                        if _g is not None and _g.world_size > 1:
                            _pcp_g = _g
                    except Exception:
                        _pcp_g = None
                # SAGE_PCP_SHARD_FFN: when on (default), defer the all-gather
                # from after-attention to after-FFN. Each rank's o_proj +
                # layernorm + MLP then runs on its M/P-shaped partial output
                # instead of the full M, recovering ~4x on FFN compute under
                # PCP=4. The cost is one extra tensor (residual) joining the
                # final all-gather; NCCL volume per layer is roughly the same.
                _shard_ffn = (
                    _pcp_g is not None
                    and os.environ.get("SAGE_PCP_SHARD_FFN", "1") == "1"
                )
                # State passed from this block to the end-of-Phase-B gather.
                # None means "no deferred gather needed".
                _layer_pcp_shard_state = None
                if _pcp_g is not None:
                    import dataclasses as _dc
                    P = _pcp_g.world_size
                    R = _pcp_g.rank_in_group
                    M = int(_imp.shape[0])
                    # SAGE_PCP_ZIGZAG (default OFF): under causal masking,
                    # contiguous-range sharding gives rank R queries at
                    # positions [R*N/P, (R+1)*N/P) — rank P-1's queries
                    # need ~P× the keys of rank 0's (every causal cost
                    # grows with position). The slowest rank determines
                    # wall, so the effective speedup is only (P+1)/(2P)
                    # instead of P (≈62.5% on PCP=4). Zigzag partitions
                    # M into 2P blocks and assigns each rank the pair
                    # {r, 2P-1-r}, equalizing the sum of per-query causal
                    # cost across ranks. Each rank's two segments go
                    # through FA varlen as two sequences (cu_seqlens
                    # encode the segment boundaries), and end-of-layer
                    # gather is followed by a permutation that restores
                    # sorted-by-_imp order so the next layer's Phase A
                    # operates on data aligned with the position vector.
                    _use_zigzag = (
                        os.environ.get("SAGE_PCP_ZIGZAG", "0") == "1"
                        and P >= 2
                        and M >= 2 * P
                        and M % (2 * P) == 0
                    )

                    if _use_zigzag:
                        # bs = block size; B = 2P blocks
                        bs = M // (2 * P)
                        seg1_a = R * bs
                        seg1_b = (R + 1) * bs
                        seg2_a = (2 * P - 1 - R) * bs
                        seg2_b = (2 * P - R) * bs
                        L_r = 2 * bs
                        sizes = [L_r] * P  # uniform across ranks

                        # Inverse permutation: gathered output is in
                        # rank-major × (block-r, block-2P-1-r) order;
                        # permute to sorted-by-_imp order. Built fresh
                        # each layer — cheap (M-sized integer tensor).
                        _bi = torch.arange(
                            M, device=q.device, dtype=torch.long)
                        _block_idx = _bi // bs
                        _off_in_block = _bi % bs
                        _is_first = _block_idx < P
                        _zz_rank = torch.where(
                            _is_first,
                            _block_idx,
                            (2 * P - 1) - _block_idx,
                        )
                        _zz_loc = torch.where(
                            _is_first,
                            _off_in_block,
                            bs + _off_in_block,
                        )
                        _zigzag_perm = _zz_rank * L_r + _zz_loc

                        # Build segmented q/k/v for 2-sequence FA varlen.
                        # Keys are duplicated across the 2 segments — the
                        # first segment's keys are a prefix of the second,
                        # but FA varlen needs them in separate slots since
                        # cu_seqlens_k indexes contiguous regions.
                        K_r1 = int(_imp[seg1_b - 1].item()) + 1
                        K_r2 = int(_imp[seg2_b - 1].item()) + 1
                        q_seg = torch.cat(
                            [q[seg1_a:seg1_b], q[seg2_a:seg2_b]], dim=0
                        ).contiguous()
                        k_seg = torch.cat(
                            [k[:K_r1], k[:K_r2]], dim=0
                        ).contiguous()
                        v_seg = torch.cat(
                            [v[:K_r1], v[:K_r2]], dim=0
                        ).contiguous()

                        out_range = q.new_empty((L_r, num_heads, head_size))
                        if L_r > 0:
                            _sdt = attn_metadata.query_start_loc.dtype
                            m_range = _dc.replace(
                                attn_metadata,
                                original_q_positions=None,
                                query_start_loc=torch.tensor(
                                    [0, bs, 2 * bs],
                                    dtype=_sdt, device=q.device),
                                cu_seqlens_k=torch.tensor(
                                    [0, K_r1, K_r1 + K_r2],
                                    dtype=_sdt, device=q.device),
                                seq_lens=torch.tensor(
                                    [K_r1, K_r2],
                                    dtype=_sdt, device=q.device),
                                max_query_len=bs,
                                max_seq_len=max(K_r1, K_r2),
                            )
                            out_range = self.lmc_attn_layers[
                                idx
                            ].forward_contiguous(
                                q_seg, k_seg, v_seg, out_range, m_range,
                            )

                        if _shard_ffn:
                            attn_output = out_range
                            residual = torch.cat(
                                [residual[seg1_a:seg1_b],
                                 residual[seg2_a:seg2_b]],
                                dim=0,
                            ).contiguous()
                            _layer_pcp_shard_state = (
                                _pcp_g, sizes, 0, L_r, L_r,
                            )
                        else:
                            # Gather + permute to sorted order inline.
                            _gathered = _pcp_g.all_gatherv(
                                out_range, dim=0, sizes=sizes)
                            attn_output = _gathered.index_select(
                                0, _zigzag_perm,
                            ).contiguous()
                            _zigzag_perm = None  # already consumed
                    else:
                        bounds = [(r * M) // P for r in range(P + 1)]
                        sizes = [bounds[r + 1] - bounds[r] for r in range(P)]
                        a, b = bounds[R], bounds[R + 1]
                        L_r = b - a
                        out_range = q.new_empty(
                            (L_r, num_heads, head_size))
                        if L_r > 0:
                            _sdt = attn_metadata.query_start_loc.dtype
                            K_r = int(_imp[b - 1].item()) + 1
                            q_range = q[a:b].contiguous()
                            k_tr = k[:K_r].contiguous()
                            v_tr = v[:K_r].contiguous()
                            m_range = _dc.replace(
                                attn_metadata,
                                original_q_positions=None,
                                query_start_loc=torch.tensor(
                                    [0, L_r], dtype=_sdt, device=q.device),
                                cu_seqlens_k=torch.tensor(
                                    [0, K_r], dtype=_sdt, device=q.device),
                                seq_lens=torch.tensor(
                                    [K_r], dtype=_sdt, device=q.device),
                                max_query_len=L_r,
                                max_seq_len=K_r,
                            )
                            out_range = self.lmc_attn_layers[
                                idx
                            ].forward_contiguous(
                                q_range, k_tr, v_tr, out_range, m_range,
                            )
                        if _shard_ffn:
                            # Keep partial; slice residual to match. The
                            # gather of hidden_states + residual happens
                            # at end of Phase B.
                            attn_output = out_range  # (L_r, H, D)
                            residual = residual[a:b].contiguous()
                            _layer_pcp_shard_state = (
                                _pcp_g, sizes, a, b, L_r)
                        else:
                            attn_output = _pcp_g.all_gatherv(
                                out_range, dim=0, sizes=sizes)
                else:
                    if _attn_output_reuses_q and chunk_size > 0:
                        # Full-N causal attention without a second full-N
                        # output tensor. For query range [start, end), using
                        # keys [0, end) makes FlashAttention's bottom-right
                        # causal alignment map the chunk back to its original
                        # global positions exactly. Q for a completed chunk is
                        # no longer needed, so its storage becomes the output.
                        import dataclasses as _dc3
                        _sdt = attn_metadata.query_start_loc.dtype
                        _full_n = q.shape[0]
                        for start in range(0, _full_n, chunk_size):
                            end = min(start + chunk_size, _full_n)
                            length = end - start
                            out_c = torch.empty_like(q[start:end])
                            m_chunk = _dc3.replace(
                                attn_metadata,
                                original_q_positions=None,
                                query_start_loc=torch.tensor(
                                    [0, length], dtype=_sdt, device=q.device,
                                ),
                                cu_seqlens_k=torch.tensor(
                                    [0, end], dtype=_sdt, device=q.device,
                                ),
                                seq_lens=torch.tensor(
                                    [end], dtype=_sdt, device=q.device,
                                ),
                                max_query_len=length,
                                max_seq_len=end,
                            )
                            self.lmc_attn_layers[idx].forward_contiguous(
                                q[start:end], k[:end], v[:end], out_c,
                                m_chunk,
                            )
                            attn_output[start:end].copy_(out_c)
                    else:
                        attn_output = self.lmc_attn_layers[
                            idx
                        ].forward_contiguous(
                            q, k, v, attn_output, attn_metadata
                        )

                attn_output = attn_output.view(-1, num_heads * head_size)
                k = k.view(-1, num_kv_heads * head_size)
                v = v.view(-1, num_kv_heads * head_size)

            _reuse_qkv_for_phase_b = (
                _attn_output_reuses_q
                and chunk_size > 0
                and attn_output.shape[-1] == residual.shape[-1]
                and "qkv_full" in locals()
            )

            if idx == last_layer_idx:
                # Phase B is skipped for the last layer. If we deferred the
                # post-attention all-gather (SAGE_PCP_SHARD_FFN path), gather
                # attn_output here so anything downstream sees full M.
                # Residual stays full-M (we only sliced it when we'd run the
                # FFN, which we don't here — restore via gather if sliced).
                if _layer_pcp_shard_state is not None:
                    _g_, sizes, a, b, L_r = _layer_pcp_shard_state
                    attn_output = _g_.all_gatherv(
                        attn_output.view(-1, num_heads, head_size).contiguous(),
                        dim=0, sizes=sizes,
                    ).view(-1, num_heads * head_size)
                    residual = _g_.all_gatherv(
                        residual.contiguous(), dim=0, sizes=sizes)
                    if _zigzag_perm is not None:
                        # Restore sorted-by-_imp order after the gather.
                        attn_output = attn_output.index_select(
                            0, _zigzag_perm,
                        ).contiguous()
                        residual = residual.index_select(
                            0, _zigzag_perm,
                        ).contiguous()
                yield
                continue

            # Free per-layer transients before recursing into the next
            # layer's allocations. Python generators retain all locals
            # across `yield`, so without these dels layer N's qkv_full
            # / q / k / v stay alive while layer N+1 allocates its own,
            # nearly doubling peak activation footprint at long context.
            if not _reuse_qkv_for_phase_b:
                try:
                    del qkv_full
                except (UnboundLocalError, NameError):
                    pass
            try:
                del q, k, v  # pre-check branch already freed these
            except (UnboundLocalError, NameError):
                pass

            # --- Phase B: o_proj + post_attention_layernorm + MLP ---
            # Runs on whatever attn_output/residual the branch above produced:
            # the rank's token range for pre-check layers (residual is already
            # the range slice), or the M selected tokens for check/post-check.
            # All per-token, so the range/M result equals the full-N slice.
            num_tokens_post = attn_output.shape[0]
            if chunk_size <= 0 or num_tokens_post <= chunk_size:
                hidden_states, _ = layer.self_attn.o_proj(attn_output)
                hidden_states, residual = layer.post_attention_layernorm(
                    hidden_states, residual,
                )
                hidden_states = layer.mlp(hidden_states)
            else:
                # Pre-allocate hidden-state output and write each chunk
                # directly. Fused RMSNorm advances the existing residual
                # slices in place, so it does not need a second full-context
                # residual output buffer.
                hidden = residual.shape[-1]
                if _reuse_qkv_for_phase_b:
                    # Attention has consumed Q, so its storage can now hold
                    # the post-FFN hidden states.  Each chunk is read through
                    # o_proj before the corresponding Q rows are overwritten.
                    hidden_states_out = attn_output
                else:
                    hidden_states_out = torch.empty(
                        (num_tokens_post, hidden),
                        dtype=residual.dtype, device=residual.device,
                    )
                for start in range(0, num_tokens_post, chunk_size):
                    end = min(start + chunk_size, num_tokens_post)

                    hs_c, _ = layer.self_attn.o_proj(attn_output[start:end])
                    residual_c = residual[start:end]
                    hs_c, res_c = layer.post_attention_layernorm(
                        hs_c, residual_c,
                    )
                    if res_c.data_ptr() != residual_c.data_ptr():
                        residual_c.copy_(res_c)
                    hs_c = layer.mlp(hs_c)

                    hidden_states_out[start:end] = hs_c

                hidden_states = hidden_states_out

            if _reuse_qkv_for_phase_b:
                reusable_qkv_full = qkv_full

            if _attn_output_reuses_q:
                # hidden_states either owns a standalone output or occupies
                # Q inside reusable_qkv_full.  Drop this extra view before
                # yielding; the live owner(s) above preserve what is needed.
                attn_output = None

            # SAGE_PCP_SHARD_FFN: gather the post-FFN hidden_states + residual
            # back to full M before stashing / handing off to the next layer.
            # Phase B ran on (L_r, hidden) — this restores (M, hidden) so the
            # next iteration's QKV projection sees the full M input as usual.
            if _layer_pcp_shard_state is not None:
                _g_, sizes, _a, _b, _L_r = _layer_pcp_shard_state
                hidden_states = _g_.all_gatherv(
                    hidden_states.contiguous(), dim=0, sizes=sizes)
                residual = _g_.all_gatherv(
                    residual.contiguous(), dim=0, sizes=sizes)
                if _zigzag_perm is not None:
                    # SAGE_PCP_ZIGZAG: gathered tensor is in
                    # rank-major × (block r, block 2P-1-r) order;
                    # permute to sorted-by-_imp order so the next
                    # layer's Phase A sees data aligned with the
                    # position vector (self.metadata.positions).
                    hidden_states = hidden_states.index_select(
                        0, _zigzag_perm,
                    ).contiguous()
                    residual = residual.index_select(
                        0, _zigzag_perm,
                    ).contiguous()

            if _dbg and idx in (0, last_layer_idx // 2, last_layer_idx):
                n_dbg = hidden_states.shape[0]
                sfx_start_dbg = max(0, n_dbg - 16)
                logger.info(
                    "[DBG_HS] L%d_post hs_mean_abs=%.4f sfx_mean_abs=%.4f",
                    idx,
                    hidden_states.abs().mean().item(),
                    hidden_states[sfx_start_dbg:].abs().mean().item(),
                )

            self._layerwise_out_hidden = hidden_states
            self._layerwise_out_residual = residual

            # Drop attn_output before yielding — same reason as the dels
            # above, the generator otherwise carries it into the next
            # layer's allocation. Set to None (not del) so blender's
            # `if attn_output is None: alloc` path triggers cleanly on
            # the next layer instead of UnboundLocalError.
            attn_output = None

            yield

    def _magnet_query_positions(self, start: int, count: int, device):
        """Use the same positional coordinates as the cached context keys.

        A multimodal prompt's token offsets are not its M-RoPE coordinates.
        The adapter stashes canonical full-prompt positions for both scoring
        and repair, and releases them at the end of the request's repair pass.
        """
        if start < 0 or count <= 0:
            raise ValueError("Invalid Magnet query token range")
        positions = getattr(self.vllm_model, "_lmcache_mrope_positions", None)
        if positions is not None:
            if (positions.ndim != 2 or positions.shape[0] != 3
                    or positions.shape[1] < start + count):
                raise ValueError("Multimodal positions do not cover Magnet query")
            return positions[:, start:start + count].to(
                device=device, dtype=torch.int64).contiguous()
        if getattr(self.vllm_model, "_lmcache_blender_mm_embeds", None) is not None:
            raise ValueError("Multimodal Magnet scoring requires canonical positions")
        return torch.arange(start, start + count, device=device, dtype=torch.int64)

    def magnet_query_only_score(
        self,
        query_token_ids: "torch.Tensor",
        context_slot_mapping: "torch.Tensor",
        context_len: int,
        query_position_start: int,
        kvcaches: list,
        gpu_connector,
    ) -> "torch.Tensor":
        """ProphetKV Stage I: query-only scoring pass.

        Runs ONLY the query tokens through all L layers with attention
        against the cached context K'. Per-layer cost O(|Q_s| × s) for
        the Q_s @ K' matmul plus O(|Q_s| × d^2) for the forward, avoiding
        the O(s^2) self-attention cost of a full-context pass.

        Returns: fused importance score ᾱ(t) = (1/L) Σ α_l(t) of shape
        [context_len]. Caller applies threshold to select anchors.
        """
        import math
        import os
        import lmcache.c_ops as _lmc_ops
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        device = query_token_ids.device
        Q_s = int(query_token_ids.shape[0])
        layers = self.vllm_model.model.layers
        L = len(layers)

        q_positions = self._magnet_query_positions(query_position_start, Q_s, device)

        # Embed query tokens.
        hidden_states = self.vllm_model.embed_input_ids(query_token_ids.cuda())
        residual = None

        # Head config (constant across all layers).
        vimpl0 = self.vllm_attn_layers[0]
        num_heads = vimpl0.num_heads
        num_kv_heads = vimpl0.num_kv_heads
        head_dim = vimpl0.head_size
        group_size = num_heads // num_kv_heads
        scale = 1.0 / math.sqrt(head_dim)

        # Single fused scratch buffer: [2, context_len + Q_s, H_kv * D].
        # single_layer_kv_transfer writes the first `context_len` rows of
        # buf[0] (K) and buf[1] (V) from the paged cache. We then write
        # K_self / V_self into the tail rows [context_len:] directly, so
        # no second copy into a separate k_combined/v_combined is needed.
        kv0 = kvcaches[0]
        hidden_kv = num_kv_heads * head_dim
        combined_buf = torch.empty(
            2, context_len + Q_s, hidden_kv,
            dtype=kv0.dtype, device=device,
        )
        k_full = combined_buf[0]  # [N+Q_s, H_kv*D]
        v_full = combined_buf[1]
        cu_seqlens_q = torch.tensor([0, Q_s], device=device, dtype=torch.int32)
        cu_seqlens_k = torch.tensor(
            [0, context_len + Q_s], device=device, dtype=torch.int32,
        )

        # bf16 matmul for α scoring (softmax still in fp32 for stability).
        bf16_scoring = os.environ.get("SAGE_MAGNET_BF16_SCORING", "1") == "1"

        # Hybrid-attention models (Gemma 3): sliding-window layers have no
        # trained QK geometry beyond their window, so their long-range α
        # scores are noise that dilutes the fused average (40 local vs 8
        # global on Gemma-3-12B). Score α on GLOBAL layers only, and window
        # the local layers' propagation attention to match the model's real
        # computation. Uniform-attention models (Qwen/Llama: no per-layer
        # window) take the legacy path untouched.
        def _layer_window_left(i):
            sw = getattr(self.vllm_attn_layers[i].impl, "sliding_window", None)
            if sw is None:
                return None
            if isinstance(sw, (tuple, list)):
                return int(sw[0]) if int(sw[0]) >= 0 else None
            return int(sw) if int(sw) > 0 else None
        _layer_windows = [_layer_window_left(i) for i in range(L)]
        _is_hybrid = any(w is not None for w in _layer_windows)
        _n_scoring = (
            sum(1 for w in _layer_windows if w is None) if _is_hybrid else L
        )
        if _n_scoring == 0:
            # Degenerate (all layers windowed): fall back to scoring all.
            _is_hybrid = False
            _n_scoring = L

        accumulated_alpha = None

        for idx, layer in enumerate(layers):
            # LayerNorm + residual.
            if residual is None:
                residual = hidden_states
                hidden_states = layer.input_layernorm(hidden_states)
            else:
                hidden_states, residual = layer.input_layernorm(
                    hidden_states, residual,
                )

            # QKV projection (only for query tokens).
            qkv, _bias = layer.self_attn.qkv_proj(hidden_states)
            q, k_self, v_self = qkv.split(
                [
                    layer.self_attn.q_size,
                    layer.self_attn.kv_size,
                    layer.self_attn.kv_size,
                ],
                dim=-1,
            )
            q, k_self, v_self = self._process_qkv(q, k_self, v_self, layer)

            # RoPE for query Q and its own K.
            q, k_self = layer.self_attn.rotary_emb(q_positions, q, k_self)

            # Read context K'/V' at this layer directly into the head of
            # the combined buffer. Only the first `context_len` rows of
            # buf[0] (K) and buf[1] (V) are written.
            kv = kvcaches[idx]
            _lmc_ops.single_layer_kv_transfer(
                combined_buf, kv, context_slot_mapping[:context_len],
                True, False, gpu_connector.vllm_two_major,
                gpu_connector.use_mla,
            )
            # Write K_self / V_self into the tail rows of the same buffer.
            k_full[context_len:].copy_(k_self.view(Q_s, hidden_kv))
            v_full[context_len:].copy_(v_self.view(Q_s, hidden_kv))

            # NOTE: K in paged cache already has absolute-position RoPE at
            # this point — the rope_prepass_and_remap runs BEFORE magnet
            # scoring. No RoPE correction needed here.

            # Compute α_l(t) via grouped einsum (skips GQA repeat_interleave).
            q_grouped = q.view(Q_s, num_kv_heads, group_size, head_dim)
            k_ctx_heads = k_full[:context_len].view(
                context_len, num_kv_heads, head_dim,
            )
            if not _is_hybrid or _layer_windows[idx] is None:
                alpha_l = _magnet_alpha_block(
                    q_grouped, k_ctx_heads, scale, bf16_scoring,
                )
                if accumulated_alpha is None:
                    accumulated_alpha = alpha_l
                else:
                    accumulated_alpha = accumulated_alpha + alpha_l

            # Forward through the rest of this layer via flash_attn_varlen,
            # reading K/V directly from the combined buffer (no extra copy).
            k_view = k_full.view(context_len + Q_s, num_kv_heads, head_dim)
            v_view = v_full.view(context_len + Q_s, num_kv_heads, head_dim)
            q_h = q.view(Q_s, num_heads, head_dim)

            _w = _layer_windows[idx]
            attn_out = flash_attn_varlen_func(
                q=q_h,
                k=k_view,
                v=v_view,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=Q_s,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_k=context_len + Q_s,
                softmax_scale=scale,
                causal=True,
                window_size=(_w, 0) if _w is not None else (-1, -1),
            )
            attn_out = attn_out.reshape(Q_s, num_heads * head_dim).to(q.dtype)

            # O-proj + norm + MLP (model-specific structure).
            hidden_states, residual = self._stage_i_post_attn(
                layer, attn_out, residual,
            )

        fused = accumulated_alpha / float(_n_scoring)
        return fused

    def _stage_i_post_attn(
        self,
        layer,
        attn_out: "torch.Tensor",
        residual: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Post-attention norm + MLP for Stage I scoring.

        Override in model-specific subclasses (e.g. Gemma 3's 4-norm).
        Returns (hidden_states, residual).
        """
        hidden_states, _ = layer.self_attn.o_proj(attn_out)
        hidden_states, residual = layer.post_attention_layernorm(
            hidden_states, residual,
        )
        hidden_states = layer.mlp(hidden_states)
        return hidden_states, residual
