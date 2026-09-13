# SPDX-License-Identifier: Apache-2.0
"""Engine-free unit tests for smart partitioning (partition.py).

Run:  python -m pytest third_party/LMCache/lmcache/v1/compute/blend/test_partition.py -v
(CPU-only, no model / vLLM / LMCache engine needed.)
"""
# Standard
import math

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.compute.blend.partition import (
    adaptive_cuts,
    banded_cut_cost,
    compute_partition,
    smart_cuts,
    uniform_cuts,
)


def test_uniform_cuts_even():
    assert uniform_cuts(1000, 4) == [250, 500, 750]
    # Non-divisible: still strictly increasing, in-range, K-1 of them.
    cuts = uniform_cuts(2050, 3)
    assert cuts == sorted(cuts)
    assert all(0 < c < 2050 for c in cuts)
    assert len(cuts) == 2
    # Degenerate.
    assert uniform_cuts(10, 1) == []


def test_smart_cuts_finds_valley():
    # Nb=12, K=2: one cut. Deep valley at block boundary 7, high elsewhere.
    cost = [1.0] * 13
    cost[7] = 0.0
    cuts = smart_cuts(cost, num_parts=2, min_size=2, max_size=10)
    assert cuts == [7]


def test_smart_cuts_offset_seams_vs_uniform():
    # Seams (low cost) at 3 and 9; uniform would cut at 4 and 8.
    cost = [1.0] * 13  # Nb=12
    cost[3] = 0.0
    cost[9] = 0.0
    smart = smart_cuts(cost, num_parts=3, min_size=2, max_size=6)
    assert smart == [3, 9]
    # Uniform control cuts through the dense blocks instead.
    uni = uniform_cuts(12, 3)
    assert uni == [4, 8]
    assert smart != uni


def test_smart_cuts_respects_size_bounds():
    # Cheapest boundaries are tiny (1,2) but min_size forbids them.
    cost = [5.0] * 21  # Nb=20
    cost[1] = 0.0
    cost[2] = 0.0
    cuts = smart_cuts(cost, num_parts=4, min_size=4, max_size=7)
    assert len(cuts) == 3
    bounds = [0] + cuts + [20]
    sizes = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    assert all(4 <= s <= 7 for s in sizes), sizes


def test_smart_cuts_count_and_monotonic():
    cost = [float(i % 5) for i in range(41)]  # Nb=40
    cuts = smart_cuts(cost, num_parts=8, min_size=3, max_size=8)
    assert len(cuts) == 7
    assert cuts == sorted(cuts)
    assert all(0 < c < 40 for c in cuts)


def test_adaptive_cuts_finds_valley():
    # Nb=12, one deep valley at boundary 6. Adaptive (no fixed K) places a cut
    # there; the chunk count emerges from the cost-benefit DP.
    cost = [1.0] * 13
    cost[6] = 0.0
    cuts = adaptive_cuts(cost, lam=2.0, avg_size=6, min_size=2, max_size=10)
    assert 6 in cuts


def test_adaptive_cuts_lambda_controls_count():
    # 4 valleys. lam is the speed<->fidelity knob: small lam -> many cuts
    # (speed), large lam -> few/none (fidelity). The COUNT moves with lam.
    cost = [1.0] * 21  # Nb=20
    for b in (4, 8, 12, 16):
        cost[b] = 0.05
    few = adaptive_cuts(cost, lam=100.0, avg_size=5, min_size=2, max_size=20)
    many = adaptive_cuts(cost, lam=0.01, avg_size=5, min_size=2, max_size=20)
    assert len(many) > len(few)


def test_adaptive_cuts_respects_size_bounds():
    # Cheapest boundaries (1,2) are too small; size bounds must still hold and
    # K is whatever fits, not a fixed value.
    cost = [5.0] * 21  # Nb=20
    cost[1] = 0.0
    cost[2] = 0.0
    cuts = adaptive_cuts(cost, lam=1.0, avg_size=5, min_size=4, max_size=7)
    bounds = [0] + cuts + [20]
    sizes = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    assert all(4 <= s <= 7 for s in sizes), sizes


def test_compute_partition_adaptive_variable_count():
    # End-to-end: a block-diagonal q/k with frame seams -> adaptive returns a
    # VALID variable-length boundary list (starts with 0, strictly increasing,
    # all within the context), without being forced to a fixed K.
    q, k, N = _frame_qk(n_frames=4, frame_len=64, seed=1)
    bounds = compute_partition(
        q, k, n_tokens=N, num_parts=4, strategy="adaptive",
        block=16, lam=1.0,
    )
    assert bounds[0] == 0
    assert bounds == sorted(set(bounds))
    assert all(0 <= b < N for b in bounds)


def _frame_qk(n_frames, frame_len, n_kv=2, g=2, d=8, seed=0):
    """Block-diagonal q/k: tokens in a frame share ONE direction for both q and
    k, so within-frame q.k is large (high intra-frame attention) and cross-frame
    q.k ~ 0. The cut cost then dips at frame boundaries."""
    torch.manual_seed(seed)
    N = n_frames * frame_len
    q = torch.zeros(N, n_kv, g, d)
    k = torch.zeros(N, n_kv, d)
    for f in range(n_frames):
        # Shared per-(frame, kv-head) direction; q broadcasts it across groups.
        d_k = torch.randn(n_kv, d)
        d_k = d_k / d_k.norm(dim=-1, keepdim=True)
        d_q = d_k.unsqueeze(1).expand(n_kv, g, d)        # align q with k
        s, e = f * frame_len, (f + 1) * frame_len
        q[s:e] = d_q.unsqueeze(0) * 4.0 + torch.randn(e - s, n_kv, g, d) * 0.1
        k[s:e] = d_k.unsqueeze(0) * 4.0 + torch.randn(e - s, n_kv, d) * 0.1
    return q, k, N


def test_banded_cost_dips_at_frame_boundaries():
    frame_len = 64
    q, k, N = _frame_qk(n_frames=4, frame_len=frame_len)
    block = 16
    cost = banded_cut_cost(
        q, k, block=block, w=2 * frame_len, sink_skip=4,
        scale=1.0 / math.sqrt(8),
    )
    # Cost at a real frame boundary should be below the within-frame mid cost.
    for fb_tok in (64, 128, 192):
        b = fb_tok // block
        mid = (fb_tok - frame_len // 2) // block
        assert cost[b] < cost[mid], (fb_tok, float(cost[b]), float(cost[mid]))


def test_compute_partition_smart_recovers_frames():
    frame_len = 64
    q, k, N = _frame_qk(n_frames=4, frame_len=frame_len, seed=1)
    bounds = compute_partition(
        q, k, n_tokens=N, num_parts=4, strategy="smart",
        block=16, delta=0.5, sink_skip=4,
    )
    assert bounds[0] == 0
    cuts = bounds[1:]
    assert len(cuts) == 3
    # Each true frame boundary has a cut within one block.
    for true_b in (64, 128, 192):
        assert any(abs(c - true_b) <= 16 for c in cuts), (true_b, cuts)


def test_compute_partition_uniform_no_model():
    bounds = compute_partition(
        None, None, n_tokens=1000, num_parts=4, strategy="uniform",
    )
    assert bounds == [0, 250, 500, 750]


def test_compute_partition_suffix_excluded():
    # Suffix of 100 tokens must be outside the cut region.
    q, k, N = _frame_qk(n_frames=4, frame_len=64, seed=2)
    bounds = compute_partition(
        q, k, n_tokens=N, num_parts=4, strategy="smart",
        block=16, suffix_len=100,
    )
    assert all(c < N - 100 for c in bounds[1:]), bounds


def test_single_partition_is_noop():
    assert compute_partition(None, None, 500, 1, "uniform") == [0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
