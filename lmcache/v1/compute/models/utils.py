# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Dict

# Third Party
from torch import nn

# First Party
from lmcache.logging import init_logger

logger = init_logger(__name__)


def infer_model_from_vllm(vllm_model, blender, enable_sparse: bool = False):
    model_name = type(vllm_model).__name__

    # Handle multimodal models that wrap a language model
    # Check if the model has a get_language_model method (e.g., PixtralForConditionalGeneration)
    if hasattr(vllm_model, "get_language_model"):
        language_model = vllm_model.get_language_model()
        logger.info(
            f"Extracting language model from multimodal model {model_name}: "
            f"{type(language_model).__name__}"
        )
        # Recursively infer the language model
        return infer_model_from_vllm(language_model, blender, enable_sparse)

    if model_name == "LlamaForCausalLM":
        # First Party
        from lmcache.v1.compute.models.llama import LMCLlamaModel

        return LMCLlamaModel(vllm_model, blender, enable_sparse)
    elif model_name == "Qwen2ForCausalLM":
        # First Party
        from lmcache.v1.compute.models.llama import LMCLlamaModel

        return LMCLlamaModel(vllm_model, blender, enable_sparse)
    elif model_name == "Qwen3ForCausalLM":
        # First Party
        from lmcache.v1.compute.models.qwen3 import LMCQwen3Model

        return LMCQwen3Model(vllm_model, blender, enable_sparse)
    elif model_name == "Qwen3MoeForCausalLM":
        # Qwen3 MoE shares the same attention structure (q_norm/k_norm)
        from lmcache.v1.compute.models.qwen3 import LMCQwen3Model

        return LMCQwen3Model(vllm_model, blender, enable_sparse)
    elif model_name == "Qwen3LLMForCausalLM":
        # Qwen3-VL language backbone — same attention as Qwen3
        from lmcache.v1.compute.models.qwen3 import LMCQwen3Model

        return LMCQwen3Model(vllm_model, blender, enable_sparse)
    elif model_name == "Gemma3ForCausalLM":
        from lmcache.v1.compute.models.gemma3 import LMCGemma3Model

        return LMCGemma3Model(vllm_model, blender, enable_sparse)
    else:
        # TODO(Jiayi): Add support for more models
        raise NotImplementedError(
            f"Model type {model_name} is not supported in LMCache."
        )


class VLLMModelTracker:
    _vllm_models: Dict[str, nn.Module] = {}
    # SAGE multimodal: per-worker capture of chunks' inline encoder output.
    # Each call to `_process_video_input` during a chunk's prefill produces a
    # tuple of per-video embeddings; we append them here so the SAGE blender
    # can reconstruct the parent's full mm_embeds at blend time WITHOUT
    # paying a separate apply_model encoder round-trip from the driver. The
    # bench resets `_captured_mm_embeds` per parent via apply_model before
    # submitting that parent's chunks.
    _captured_mm_embeds: list = []

    @classmethod
    def register_model(
        cls,
        instance_id: str,
        vllm_model: nn.Module,
    ):
        """
        Register a vllm model by instance_id, and (for Qwen3-VL-style MM
        models) install an instrument on `_process_video_input` to capture
        each chunk's inline encoder output for the SAGE blender.
        """
        logger.info(f"Registering vllm model for {instance_id}")
        if instance_id not in cls._vllm_models:
            cls._vllm_models[instance_id] = vllm_model
            cls._maybe_install_video_capture(vllm_model)
        else:
            logger.warning(
                f"vllm model for {instance_id} already registered, doing nothing."
            )

    @classmethod
    def _maybe_install_video_capture(cls, vllm_model):
        """Wrap `_process_video_input` to also append outputs into the
        class-level `_captured_mm_embeds` list (used by the SAGE blender).

        Set LMC_DISABLE_VIDEO_CAPTURE=1 to skip — needed for the OLD
        sage path's `llm.encode_video()` apply_model call, where the
        wrapped method on the model interferes with cloudpickle of the
        closure shipped to workers (caused a hang at 250K context)."""
        import os as _os
        if _os.environ.get("LMC_DISABLE_VIDEO_CAPTURE", "0") == "1":
            logger.info(
                "[SAGE_CAPTURE] disabled via LMC_DISABLE_VIDEO_CAPTURE=1"
            )
            return
        original = getattr(vllm_model, "_process_video_input", None)
        if original is None or getattr(original, "_lmc_captured", False):
            return

        def wrapped(video_input, _orig=original, _cls=cls,
                    _model_ref=vllm_model):
            import torch as _t
            import os as _os_w
            _t0_alloc = _t.cuda.memory_allocated() / 1e9
            result = _orig(video_input)
            # SAGE_CAPTURE_PRETRIM (default ON when SKIP_DEEPSTACK=1):
            # Trim the deepstack channels of the captured copy on GPU
            # BEFORE the .cpu() transfer. The blender's TTFT mode only
            # consumes the first `visual_dim` channels of each encoder
            # output; storing the full (4× wider) tensor wastes CPU
            # memory (8 GB → 2 GB savings across 32 chunks at 250K
            # context) and forces the stash path to do a strided read
            # from a wide tensor (~1.1 s in profiling). Pre-trimming
            # makes the captures contiguous and small. The model's own
            # forward keeps the original untrimmed result.
            _skip_deep = (
                _os_w.environ.get("LMC_BLENDER_SKIP_DEEPSTACK", "0") == "1"
            )
            _pretrim_on = (
                _skip_deep
                and _os_w.environ.get("SAGE_CAPTURE_PRETRIM", "1") == "1"
            )
            _visual_dim = None
            if _pretrim_on:
                _outer = getattr(
                    _model_ref, "_lmcache_outer_mm_model", None,
                )
                if _outer is not None:
                    _visual_dim = getattr(_outer, "visual_dim", None)

            def _maybe_trim_capture(emb):
                if not _pretrim_on or not hasattr(emb, "shape"):
                    return emb
                if emb.ndim != 2:
                    return emb
                vd = (
                    _visual_dim
                    if _visual_dim is not None
                    else (emb.shape[-1] // 4)
                )
                if emb.shape[-1] > vd:
                    return emb[:, :vd].contiguous()
                return emb

            try:
                # Per-video encoder outputs at 250K total tokens are ~8 GB
                # of GPU memory per worker — move to CPU so the captured
                # list doesn't pin GPU memory across all 32 chunks. The
                # adapter calls `.cuda()` when blending.
                if isinstance(result, tuple):
                    for emb in result:
                        _captured = _maybe_trim_capture(emb)
                        _cls._captured_mm_embeds.append(
                            _captured.detach().cpu()
                            if hasattr(_captured, "detach") else _captured
                        )
                elif hasattr(result, "shape"):
                    _captured = _maybe_trim_capture(result)
                    _cls._captured_mm_embeds.append(_captured.detach().cpu())
            except Exception as e:
                logger.warning(
                    f"[SAGE_CAPTURE] failed to capture video embeds: {e}"
                )
            _t1_alloc = _t.cuda.memory_allocated() / 1e9
            _shape = (
                tuple(result.shape) if hasattr(result, "shape")
                else f"tuple_of_{len(result)}" if isinstance(result, tuple)
                else "?"
            )
            logger.info(
                f"[SAGE_CAPTURE_MEM] chunk encode: "
                f"alloc {_t0_alloc:.2f} -> {_t1_alloc:.2f} GiB "
                f"(captured {len(_cls._captured_mm_embeds)} so far, "
                f"result shape={_shape})"
            )
            return result

        wrapped._lmc_captured = True
        vllm_model._process_video_input = wrapped
        logger.info(
            "[SAGE_CAPTURE] installed _process_video_input wrapper for inline "
            "encoder capture"
        )

    @classmethod
    def reset_captured_mm_embeds(cls):
        """Bench helper called before a new parent's chunks fire so the
        captured list is empty."""
        cls._captured_mm_embeds = []

    @classmethod
    def get_captured_mm_embeds(cls) -> list:
        return list(cls._captured_mm_embeds)

    @classmethod
    def get_model(
        cls,
        instance_id: str,
    ) -> nn.Module:
        """
        Get the vllm model by instance_id.
        """
        if instance_id not in cls._vllm_models:
            raise ValueError(f"vllm model for {instance_id} not found.")
        return cls._vllm_models[instance_id]
