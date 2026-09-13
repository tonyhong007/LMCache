# SPDX-License-Identifier: Apache-2.0
"""Smart partitioning for concurrent (parallel) prefill.

Chooses chunk cut-points from a LAYER-0 attention signal so that
attention-dense regions (e.g. a video frame) stay inside one partition,
instead of the uniform even-split that slices straight through them.

Design (see the engine-integrated smart-partition plan):
  * The cut decision is a 1-D problem along the diagonal: a cut at token p
    only "costs" the attention that crosses it, and under locality + sink
    that mass is concentrated near p. So we compute only a near-diagonal
    BAND of Q0.K0^T (width w), reduce it to a per-boundary cut cost, and
    run a 1-D DP to place K-1 cuts at the attention valleys.
  * The attention SINK (first few key columns) pulls equally at every cut,
    so it is masked out of the cut cost — otherwise the DP collapses to one
    giant first partition.

This module is pure GPU/CPU tensor logic with NO model dependency, so it is
unit-testable without the engine. The einsum convention matches
`lmcache.v1.compute.models.base._magnet_alpha_block`.
"""
# Standard
from collections import deque
import math
import os

# Third Party
import torch


def uniform_cuts(n_tokens: int, num_parts: int) -> list[int]:
    """Even-split interior cut token positions (the A/B control).

    Returns the num_parts-1 interior cut positions; the partition ranges are
    [0, c1), [c1, c2), ..., [c_{K-1}, n_tokens). Strictly increasing, all in
    (0, n_tokens). Mirrors proto_partition.uniform_cuts_blocks but in tokens.
    """
    if num_parts <= 1 or n_tokens <= 1:
        return []
    cuts = sorted(
        {round(i * n_tokens / num_parts) for i in range(1, num_parts)}
        - {0, n_tokens}
    )
    return cuts


def _banded_cut_cost_fp32(
    q0: torch.Tensor,
    k0: torch.Tensor,
    block: int,
    w: int,
    sink_skip: int,
    scale: float,
    row_tile: int | None = None,
    normalize_by_count: bool = False,
) -> torch.Tensor:
    """Per-block-boundary cut cost from a banded layer-0 attention.

    fp32 reference / oracle implementation (materializes the [T,S] band tile
    and reduces it via a difference array). Correct but ~40x slower than the
    flash-V path; kept as the validation oracle and the long-context / no-flash
    fallback.

    normalize_by_count: if True, divide each boundary's crossing MASS by the
    NUMBER of (causal, in-band, non-sink) pairs straddling it -> "average
    crossing attention". This removes the geometric edge bias (edge boundaries
    have few straddling pairs, so total mass is artificially low there, which
    pushes the partitioner toward 1-slot edge chunks). The averaged cost is
    position-independent, so a boundary is cheap only if its crossing pairs are
    genuinely weak (a real valley).

    Args:
      q0: post-RoPE layer-0 queries, GQA-grouped, shape [N, n_kv, g, d].
      k0: post-RoPE layer-0 keys, shape [N, n_kv, d] (n_kv kv-heads, g groups).
      block: block-pool size B. Cut costs are returned per block boundary.
      w: band width in TOKENS. For query i only keys in the causal band
         [i-w, i] are scored. Off-band pairs are never multiplied (O(N*w)).
      sink_skip: number of leading key columns (the attention sink) to drop
         from the cost — they bias cuts toward the tail otherwise.
      scale: attention scale, 1/sqrt(d).
      row_tile: query-row tile size (memory knob). Default ~2048.

    Returns:
      cost: float32 tensor of length Nb+1 (Nb = ceil(N/block)). cost[b] = total
      banded attention mass that crosses the cut at token position b*block,
      i.e. the cross-partition damage of cutting at block boundary b. cost[0]
      and cost[Nb] are ~0 (no real cut) and unused by the DP.

    Method: for each query row i, softmax over its causal band gives the
    attention distribution P[i, .]. A pair (i, j) with j < i crosses every
    token boundary p in (j, i]; we accumulate that contribution with a
    difference array (diff[j+1]+=P, diff[i+1]-=P) whose prefix sum is the
    per-token crossing mass. Sampling that at block boundaries gives cost[b].
    """
    N = int(q0.shape[0])
    device = q0.device
    Nb = (N + block - 1) // block
    if row_tile is None:
        row_tile = max(block, min(N, 2048))

    # Difference array over token boundaries 0..N (index p = boundary before
    # token p). diff has length N+2 so index_add at i+1 (<=N) is in range.
    diff = torch.zeros(N + 2, dtype=torch.float32, device=device)
    # Parallel count diff-array (# straddling causal/in-band/non-sink pairs).
    cnt_diff = (torch.zeros(N + 2, dtype=torch.float32, device=device)
                if normalize_by_count else None)

    for r0 in range(0, N, row_tile):
        r1 = min(r0 + row_tile, N)
        k_lo = max(0, r0 - w)
        q_tile = q0[r0:r1].float()        # [T, n_kv, g, d]
        k_slab = k0[k_lo:r1].float()      # [S, n_kv, d]
        # logits[kv, g, q, n] = q_tile . k_slab  (matches _magnet_alpha_block)
        logits = torch.einsum("qkgd,nkd->kgqn", q_tile, k_slab) * scale
        T = r1 - r0
        S = r1 - k_lo
        ti = torch.arange(r0, r1, device=device).view(T, 1)       # global query
        sj = torch.arange(k_lo, r1, device=device).view(1, S)     # global key
        valid = (sj <= ti) & (sj >= ti - w)                       # causal band
        keep = valid & (sj >= sink_skip)                          # non-sink pairs
        logits = logits.masked_fill(~valid.view(1, 1, T, S), float("-inf"))
        prob = torch.softmax(logits, dim=-1)                       # over keys
        pbar = prob.mean(dim=(0, 1))                               # [T, S]
        # Drop sink columns from the cost (keep them in the softmax norm).
        pbar = pbar * (sj >= sink_skip).to(pbar.dtype)
        # Accumulate crossing mass: pair (i,j) -> +v at j+1, -v at i+1.
        iidx = ti.expand(T, S).reshape(-1)
        jidx = sj.expand(T, S).reshape(-1)
        v = pbar.reshape(-1)
        diff.index_add_(0, jidx + 1, v)
        diff.index_add_(0, iidx + 1, -v)
        if cnt_diff is not None:
            cv = keep.to(torch.float32).reshape(-1)
            cnt_diff.index_add_(0, jidx + 1, cv)
            cnt_diff.index_add_(0, iidx + 1, -cv)

    cost_tok = torch.cumsum(diff[: N + 1], dim=0)                  # [N+1]
    if cnt_diff is not None:
        count_tok = torch.cumsum(cnt_diff[: N + 1], dim=0)
        cost_tok = cost_tok / count_tok.clamp(min=1.0)            # avg crossing attn
    idx = torch.arange(Nb + 1, device=device) * block
    idx = idx.clamp(max=N)
    return cost_tok[idx].contiguous()                             # [Nb+1]


def _crossing_count(N, block, w, sink_skip, device):
    """Analytic # of (causal, in-band, non-sink) pairs straddling each block
    boundary -> [Nb+1]. Matches the fp32 oracle's cnt_diff/cumsum exactly:
    count(p) = sum_{i>=p} #{ j in [max(sink_skip, i-w), p) }, summed over the
    in-band queries i in [p, p+w). Closed form, no [T,S] materialization."""
    Nb = (N + block - 1) // block
    bpos = (torch.arange(Nb + 1, device=device) * block).clamp(max=N)  # [Nb+1]
    delta = torch.arange(int(w), device=device)                       # [w]
    p = bpos.view(-1, 1)                                              # [Nb+1,1]
    d = delta.view(1, -1)                                            # [1,w]
    i = p + d                                                         # query idx
    # per (boundary p, query offset d): max(0, min(p - sink_skip, w - d))
    term = torch.clamp(torch.minimum(p - int(sink_skip), int(w) - d), min=0)
    term = term * (i < N)                                            # query exists
    return term.sum(dim=1).float()                                   # [Nb+1]


def _banded_cut_cost_flash(
    q0, k0, block, w, sink_skip, scale, normalize_by_count=False,
):
    """flash-V crossing-mass cost (the flash-number path).

    Uses ``flash_attn_func`` with a ONE-HOT block-indicator V so the flash
    output is per-(query, key-block) attention mass (output is linear in V, so
    V=onehot(block(j)) reads off sum_{j in block} P[i,j] EXACTLY). Then two
    cheap reductions give the per-boundary crossing cost. Reproduces the fp32
    oracle's semantics (same band w, same sink masking, same head-mean, same
    block-boundary sampling); only difference is flash's bf16 softmax.

    Requires Nb <= head_dim (V is padded to head_dim). Raise ``block`` for very
    long contexts; the dispatcher falls back to fp32 if this is violated.
    """
    from flash_attn import flash_attn_func

    N = int(q0.shape[0])
    n_kv, g, d = int(q0.shape[1]), int(q0.shape[2]), int(q0.shape[3])
    nh = n_kv * g
    Nb = (N + block - 1) // block
    device = q0.device
    if Nb > d:
        raise ValueError(
            f"flash-V needs Nb({Nb}) <= head_dim({d}); raise `block`"
        )
    tok = torch.arange(N, device=device)
    blk = tok // block                                  # [N] block id per token
    # One-hot block V (padded to head_dim d). Sink keys -> zero row: they stay
    # in the softmax denominator but contribute 0 to the cost.
    V = torch.zeros(N, d, device=device, dtype=q0.dtype)
    nz = tok >= int(sink_skip)
    V[tok[nz], blk[nz]] = 1.0
    qf = q0.reshape(N, nh, d).unsqueeze(0).contiguous()              # [1,N,nh,d]
    kf = k0.reshape(N, n_kv, d).unsqueeze(0).contiguous()            # [1,N,nkv,d]
    vf = (V.unsqueeze(1).expand(N, n_kv, d)
          .unsqueeze(0).contiguous())                               # [1,N,nkv,d]
    out = flash_attn_func(
        qf, kf, vf, causal=True, window_size=(int(w), 0),
        softmax_scale=float(scale),
    )                                                               # [1,N,nh,d]
    Abar = out[0, :, :, :Nb].float().mean(dim=1)                    # [N, Nb]
    # M[qb,kb] = sum over queries in block qb of Abar[:,kb]
    M = torch.zeros(Nb, Nb, device=device, dtype=torch.float32)
    M.index_add_(0, blk, Abar)                                      # [Nb, Nb]
    # cost[b] = sum_{qb>=b, kb<b} M = P2[Nb,b] - P2[b,b]  (P2 = 2D cumsum of M)
    P2 = torch.zeros(Nb + 1, Nb + 1, device=device, dtype=torch.float32)
    P2[1:, 1:] = M.cumsum(0).cumsum(1)
    b = torch.arange(Nb + 1, device=device)
    cost = P2[Nb, b] - P2[b, b]                                     # [Nb+1]
    if normalize_by_count:
        cost = cost / _crossing_count(N, block, w, sink_skip, device).clamp(min=1.0)
    return cost.contiguous()


def banded_cut_cost(
    q0: torch.Tensor,
    k0: torch.Tensor,
    block: int,
    w: int,
    sink_skip: int,
    scale: float,
    row_tile: int | None = None,
    normalize_by_count: bool = False,
) -> torch.Tensor:
    """Per-block-boundary cut cost. Dispatches to the flash-V path (the
    flash-number implementation) by default; falls back to the fp32 oracle for
    non-CUDA / no-flash / Nb>head_dim, or when SAGE_BAND_BACKEND=fp32.

    SAGE_BAND_ORACLE=1 runs BOTH and prints the agreement (max rel err +
    DP-cut overlap) for validation."""
    backend = os.environ.get("SAGE_BAND_BACKEND", "flash")
    use_flash = (
        backend != "fp32" and q0.is_cuda
        and q0.dtype in (torch.float16, torch.bfloat16)
    )
    cost = None
    if use_flash:
        try:
            cost = _banded_cut_cost_flash(
                q0, k0, block, w, sink_skip, scale, normalize_by_count,
            )
        except Exception as e:
            if os.environ.get("SAGE_BAND_BACKEND_STRICT", "0") == "1":
                raise
            print(f"[banded_cut_cost] flash path failed ({type(e).__name__}: "
                  f"{e}); falling back to fp32", flush=True)
            cost = None
    if cost is None:
        return _banded_cut_cost_fp32(
            q0, k0, block, w, sink_skip, scale, row_tile, normalize_by_count,
        )
    if os.environ.get("SAGE_BAND_ORACLE", "0") == "1":
        ref = _banded_cut_cost_fp32(
            q0, k0, block, w, sink_skip, scale, row_tile, normalize_by_count,
        )
        n = min(cost.numel(), ref.numel())
        a, r = cost[:n].float(), ref[:n].float()
        denom = r.abs().max().clamp(min=1e-9)
        max_rel = (a - r).abs().max().item() / denom.item()
        # interior bottom-(n//2) boundary overlap (cheap cut-agreement proxy)
        kk = max(1, n // 2)
        sa = set(torch.topk(-a[1:-1], min(kk, n - 2)).indices.tolist())
        sr = set(torch.topk(-r[1:-1], min(kk, n - 2)).indices.tolist())
        ov = len(sa & sr) / max(1, len(sr))
        print(f"[BAND-ORACLE] max_rel_err={max_rel:.4f} "
              f"bottom-{kk} cut overlap={ov:.3f}", flush=True)
    return cost


def smart_cuts(
    cost,
    num_parts: int,
    min_size: int,
    max_size: int,
) -> list[int]:
    """Place num_parts-1 cuts MINIMIZING total cross-boundary cost.

    Args:
      cost: 1-D sequence/tensor of length Nb+1; cost[b] = mass crossing a cut
            at block boundary b (from `banded_cut_cost`).
      num_parts (K): number of partitions.
      min_size, max_size: partition size bounds in BLOCKS.

    Returns: sorted list of K-1 interior BLOCK cut indices (each in [1, Nb)).

    1-D DP (the band makes each cut's cost local, so unlike proto's 2-D
    find_cuts there is no intra-partition prefix-sum term):
      dp[k][b] = cost[b] + min_{b' in [b-max,b-min]} dp[k-1][b']
      dp[1][b] = cost[b]   for b in [min_size, max_size]
    Final segment [b, Nb] must also satisfy the size bound. Windowed min via a
    monotonic deque -> O(K*Nb). Backtrack to recover the cuts.
    """
    c = cost.tolist() if hasattr(cost, "tolist") else list(cost)
    Nb = len(c) - 1
    if num_parts <= 1 or Nb <= 1:
        return []
    if num_parts >= Nb:
        return list(range(1, Nb))

    # Feasibility clamps (mirror proto_partition.find_cuts).
    min_size = max(1, int(min_size))
    if num_parts * min_size > Nb:
        min_size = max(1, Nb // num_parts)
    max_size = int(max_size)
    if num_parts * max_size < Nb:
        max_size = -(-Nb // num_parts)        # ceil(Nb/num_parts)
    max_size = max(max_size, min_size)

    ncuts = num_parts - 1
    INF = float("inf")
    back = [[-1] * (Nb + 1) for _ in range(ncuts + 1)]

    # dp for k=1: first segment [0, b] has size b.
    dp_prev = [INF] * (Nb + 1)
    for b in range(min_size, min(max_size, Nb - 1) + 1):
        dp_prev[b] = c[b]

    for k in range(2, ncuts + 1):
        dp_cur = [INF] * (Nb + 1)
        dq: deque[int] = deque()              # increasing dp_prev; front = min
        add_ptr = 0
        lo_b = k * min_size
        hi_b = min(Nb - 1, k * max_size)
        for b in range(lo_b, hi_b + 1):
            right = b - min_size
            left = b - max_size
            while add_ptr <= right:
                if dp_prev[add_ptr] < INF:
                    while dq and dp_prev[dq[-1]] >= dp_prev[add_ptr]:
                        dq.pop()
                    dq.append(add_ptr)
                add_ptr += 1
            while dq and dq[0] < left:
                dq.popleft()
            if dq:
                bp = dq[0]
                dp_cur[b] = c[b] + dp_prev[bp]
                back[k][b] = bp
        dp_prev = dp_cur

    # Final cut b: last segment [b, Nb] size Nb-b in [min,max].
    best, best_b = INF, -1
    lo = max(ncuts * min_size, Nb - max_size)
    hi = min(Nb - min_size, Nb - 1)
    for b in range(lo, hi + 1):
        if dp_prev[b] < best:
            best, best_b = dp_prev[b], b
    if best_b < 0:
        # Infeasible — fall back to uniform block cuts.
        return sorted(
            {round(i * Nb / num_parts) for i in range(1, num_parts)}
            - {0, Nb}
        )

    cuts = [best_b]
    b = best_b
    for k in range(ncuts, 1, -1):
        b = back[k][b]
        cuts.append(b)
    return sorted(cuts)


def smart_cuts_normalized(cost, num_parts: int) -> list[int]:
    """Place num_parts-1 cuts via a NORMALIZED-CUT objective (graph-partition
    style): minimize Σ_chunks (cost[left]+cost[right]) / chunk_size.

    Unlike `smart_cuts` (minimizes TOTAL severed cost -> biased toward one giant
    chunk + isolated tiny edge chunks, e.g. [1,29,1,1]), dividing each chunk's
    border-cost by its SIZE makes isolating a tiny chunk expensive (small
    denominator -> huge cost). Balance EMERGES from the objective -- no min/max
    bounds -- while still cutting at genuine low-attention valleys (small
    numerators). 1-D contiguous analog of spectral/normalized-cut clustering.

    cost: length Nb+1; cost[0]=cost[Nb]=0; cost[b]=crossing mass at boundary b.
    Returns sorted K-1 interior cut indices. Interval DP, O(K*Nb^2).
    """
    c = cost.tolist() if hasattr(cost, "tolist") else list(cost)
    Nb = len(c) - 1
    if num_parts <= 1 or Nb <= 1:
        return []
    if num_parts >= Nb:
        return list(range(1, Nb))

    INF = float("inf")
    # dp[k][b] = min normalized-cut cost partitioning [0, b] into k chunks with
    # the k-th ending exactly at b. back[k][b] = chosen left bound of chunk k.
    dp = [[INF] * (Nb + 1) for _ in range(num_parts + 1)]
    back = [[-1] * (Nb + 1) for _ in range(num_parts + 1)]
    dp[0][0] = 0.0
    for k in range(1, num_parts + 1):
        b_hi = Nb - (num_parts - k)          # leave >=1 slot per later chunk
        for b in range(k, b_hi + 1):
            best, best_bp = INF, -1
            for bp in range(k - 1, b):       # chunk k = [bp, b), size b-bp
                if dp[k - 1][bp] == INF:
                    continue
                v = dp[k - 1][bp] + (c[bp] + c[b]) / (b - bp)
                if v < best:
                    best, best_bp = v, bp
            dp[k][b] = best
            back[k][b] = best_bp
    if dp[num_parts][Nb] == INF:
        return sorted(
            {round(i * Nb / num_parts) for i in range(1, num_parts)}
            - {0, Nb}
        )
    cuts = []
    b, k = Nb, num_parts
    while k > 0:
        bp = back[k][b]
        if 0 < bp < Nb:
            cuts.append(bp)
        b, k = bp, k - 1
    return sorted(cuts)


def adaptive_cuts(
    cost,
    lam: float,
    avg_size: float,
    min_size: int,
    max_size: int,
) -> list[int]:
    """Choose BOTH the number of partitions AND their placement -- K is NOT an
    input, it EMERGES from a cost-benefit objective:

        minimize  Σ_chunks (size_i / avg_size)²  +  lam · Σ_cuts cost_norm[b]
                  └ prefill compute (↓ as you split) ┘  └ severed attention (↑/cut) ┘

    where cost_norm[b] = cost[b] / mean(interior cost). A cut at b is taken only
    when the compute saving from splitting beats lam·cost_norm[b], so cuts land
    in attention valleys inside the chunks worth splitting. With equal chunks the
    optimum is K ≈ (Nb/avg_size)/sqrt(lam):
        lam = 1   -> K ≈ reference num_parts
        lam > 1   -> fewer, larger chunks   (fidelity-favoring)
        lam < 1   -> more, smaller chunks    (speed-favoring)
    Chunk sizes are clamped to [min_size, max_size] BLOCKS (so K ranges within
    [Nb/max_size, Nb/min_size]; widen the size bounds for a wider K range).

    cost: length Nb+1; cost[0]=cost[Nb]=0; cost[b]=crossing mass at boundary b.
    Returns a sorted list of interior BLOCK cut indices of VARIABLE length.
    1-D DP, O(Nb·(max_size-min_size)). (No fixed-K dimension -- cheaper than the
    O(K·Nb) smart_cuts DP.)
    """
    c = cost.tolist() if hasattr(cost, "tolist") else list(cost)
    Nb = len(c) - 1
    if Nb <= 1:
        return []
    min_size = max(1, int(min_size))
    max_size = max(min_size, int(max_size))
    avg = max(1.0, float(avg_size))

    # Normalize interior cost so `lam` is scale-free across inputs.
    interior = [c[b] for b in range(1, Nb)]
    mean_c = (sum(interior) / len(interior)) if interior else 1.0
    if mean_c <= 0:
        mean_c = 1.0
    cn = [c[b] / mean_c for b in range(Nb + 1)]

    INF = float("inf")
    # dp[b] = min objective to partition [0, b] with ANY number of cuts, the
    # last chunk ending at b. A cut is charged when it is a chunk's right end
    # (interior b); the sequence end (b == Nb) carries no cut penalty.
    dp = [INF] * (Nb + 1)
    back = [-1] * (Nb + 1)
    dp[0] = 0.0
    for b in range(min_size, Nb + 1):
        hi = b - min_size
        if hi < 0:
            continue
        lo = max(0, b - max_size)
        cut_pen = 0.0 if b == Nb else lam * cn[b]
        best, best_bp = INF, -1
        for bp in range(lo, hi + 1):
            if dp[bp] == INF:
                continue
            sz = (b - bp) / avg
            v = dp[bp] + sz * sz + cut_pen
            if v < best:
                best, best_bp = v, bp
        dp[b] = best
        back[b] = best_bp

    if dp[Nb] == INF:                       # infeasible (tiny ctx) -> no cuts
        return []
    cuts = []
    b = Nb
    while b > 0:
        bp = back[b]
        if bp < 0:
            break
        if 0 < bp < Nb:
            cuts.append(bp)
        b = bp
    return sorted(cuts)


def compute_partition(
    q0: torch.Tensor | None,
    k0: torch.Tensor | None,
    n_tokens: int,
    num_parts: int,
    strategy: str,
    *,
    block: int = 64,
    delta: float = 0.5,
    sink_skip: int = 4,
    min_frac: float = 0.5,
    max_frac: float = 1.5,
    scale: float | None = None,
    suffix_len: int = 0,
    lam: float = 1.0,
) -> list[int]:
    """Top-level: return partition boundary STARTS [0, c1, ..., c_{K-1}].

    strategy="uniform":  even-split (q0/k0 unused, may be None), exactly K parts.
    strategy="smart":    banded layer-0 cost + 1-D DP, exactly K parts.
    strategy="adaptive": banded layer-0 cost + cost-benefit DP that chooses BOTH
                         the count AND placement (K emerges; `lam` is the
                         speed<->fidelity knob; `num_parts` only sets the
                         reference chunk size and the [min,max] size bounds).

    The suffix (last `suffix_len` tokens, the query) is never a partition body
    and is always recomputed by the blend, so cuts are confined to the context
    region [0, n_tokens - suffix_len).
    """
    if num_parts <= 1:
        return [0]
    ctx_len = max(1, n_tokens - max(0, suffix_len))

    if strategy == "uniform":
        cuts = uniform_cuts(ctx_len, num_parts)
        return [0] + cuts

    if strategy not in ("smart", "smart_norm", "adaptive"):
        raise ValueError(f"unknown partition strategy {strategy!r}")
    if q0 is None or k0 is None:
        raise ValueError(f"{strategy} partitioning requires q0/k0")

    d = int(k0.shape[-1])
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    w = max(block, int(2 * delta * ctx_len / num_parts))
    Nb = (ctx_len + block - 1) // block
    min_size = max(1, int(min_frac * Nb / num_parts))
    max_size = max(min_size, math.ceil(max_frac * Nb / num_parts))

    cost = banded_cut_cost(
        q0[:ctx_len], k0[:ctx_len], block=block, w=w,
        sink_skip=sink_skip, scale=scale,
    )
    if strategy == "smart":
        block_cuts = smart_cuts(cost, num_parts, min_size, max_size)
    elif strategy == "smart_norm":   # normalized-cut: balance emerges, no bounds
        block_cuts = smart_cuts_normalized(cost, num_parts)
    else:  # adaptive: both count and placement emerge from the cost-benefit DP
        block_cuts = adaptive_cuts(cost, lam, Nb / num_parts, min_size, max_size)
    tok_cuts = sorted(
        {min(c * block, ctx_len) for c in block_cuts} - {0, ctx_len}
    )
    # smart/smart_norm keep EXACTLY K parts (pad if the DP degenerated on a tiny
    # ctx); adaptive's chunk count is intentionally variable, so it is never padded.
    if strategy in ("smart", "smart_norm") and len(tok_cuts) < num_parts - 1:
        tok_cuts = uniform_cuts(ctx_len, num_parts)
    return [0] + tok_cuts
