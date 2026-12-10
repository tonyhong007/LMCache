# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Magnet Stage-II preselected slicing in LMCBlender.process_qkv.

Drives process_qkv layer by layer exactly as models/base.py compute_layer
does (attn_output reset to None before every layer, then .view() on the
returned attn_output), with a tiny fake model and paged-KV connector.

Run: CUDA_VISIBLE_DEVICES= python -m pytest \
    third_party/LMCache/lmcache/v1/compute/blend/test_magnet_slice_first_layer.py
"""
# Standard
from types import SimpleNamespace as NS

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.compute.blend.blender import LMCBlender
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata

N, HEADS, KV_HEADS, HEAD = 12, 2, 1, 4
LAYERS = 4


class FakeAttnMetadata:
    def __init__(self):
        self.updates = []

    def update_from_top_indices(self, top_indices, skip_dense_mask=False):
        self.updates.append(top_indices.clone())


def make_blender(check_layers=(1,)):
    blender = object.__new__(LMCBlender)  # Skip the model-building __init__.
    kv = [(torch.zeros(N, KV_HEADS * HEAD), torch.zeros(N, KV_HEADS * HEAD))
          for _ in range(LAYERS)]
    blender.gpu_connector = NS(get_kv=lambda layer_id: kv[layer_id])
    rotary = NS(rotary_emb=lambda positions, q, k: (q, k))
    blender.layerwise_model = NS(vllm_model=NS(model=NS(
        layers=[NS(self_attn=rotary) for _ in range(LAYERS)])))
    blender.common_metadata = LMCBlendCommonMetadata(check_layers=list(check_layers))
    blender.metadata = LMCBlendMetadata()
    blender.enable_timing = False
    blender._last_imp_indices = None
    return blender, kv


def drive(blender, selected, first_layer):
    """Mirror compute_layer's per-layer process_qkv contract."""
    blender.metadata.magnet_preselected_indices = selected
    blender.metadata.magnet_slice_first_layer = first_layer
    attn_metadata = FakeAttnMetadata()
    rows = N
    shapes = []
    for layer_id in range(LAYERS):
        q = torch.randn(rows, HEADS * HEAD)
        k = torch.full((rows, KV_HEADS * HEAD), float(layer_id + 1))
        v = torch.full((rows, KV_HEADS * HEAD), -float(layer_id + 1))
        residual = torch.randn(rows, HEADS * HEAD)
        attn_output = None  # compute_layer resets this every layer.
        q, k, v, residual, attn_output, attn_metadata = blender.process_qkv(
            q, k, v, residual, layer_id, attn_output, attn_metadata)
        assert attn_output is not None, f'layer {layer_id} returned no attn_output'
        attn_output = attn_output.view(-1, HEADS, HEAD)  # base.py's crash site
        assert attn_output.shape[0] == q.shape[0]
        rows = q.shape[0]
        shapes.append(rows)
    return shapes, attn_metadata


@pytest.mark.parametrize('check_layers', [(1,), (0,), (1, 2)])
def test_slice_first_layer_returns_output_and_writes_back(check_layers):
    blender, kv = make_blender(check_layers)
    selected = torch.tensor([2, 5, 9, 11])
    shapes, attn_metadata = drive(blender, selected, first_layer=True)
    assert shapes == [4] * LAYERS  # Sliced at layer 0, before the check layer.
    assert len(attn_metadata.updates) == 1
    for layer_id, (old_k, old_v) in enumerate(kv):
        assert torch.all(old_k[selected] == layer_id + 1)
        assert torch.all(old_v[selected] == -(layer_id + 1))
        others = torch.ones(N, dtype=torch.bool)
        others[selected] = False
        assert torch.all(old_k[others] == 0)  # Unselected KV untouched.


def test_default_slice_at_check_layer_unchanged():
    blender, kv = make_blender((1,))
    selected = torch.tensor([1, 3, 10])
    shapes, attn_metadata = drive(blender, selected, first_layer=False)
    assert shapes == [N, 3, 3, 3]  # Layer 0 full context, sliced at layer 1.
    assert len(attn_metadata.updates) == 1
    assert torch.all(kv[0][0] == 0)  # Pre-check layer KV is not written back.
    assert torch.all(kv[1][0][selected] == 2)


def test_slice_at_check_disabled_by_env(monkeypatch):
    # Same latent path as before this fix: env-forced first-layer slicing.
    monkeypatch.setenv('SAGE_MAGNET_SLICE_AT_CHECK_LAYER', '0')
    blender, _ = make_blender((1,))
    shapes, _ = drive(blender, torch.tensor([0, 4]), first_layer=False)
    assert shapes == [2] * LAYERS
