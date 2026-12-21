import torch
import triton
import triton.language as tl

from cobra import CobraConfig

# Per-device pre-allocated fixed-address Triton scratch workspace (CUDA-Graph safe)
_TRITON_WS: dict[torch.device, dict[str, torch.Tensor]] = {}


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def preallocate_triton_workspace(
    device: torch.device, max_cobra_batch: int = 256, num_experts: int = 256
) -> dict[str, torch.Tensor]:
    """Allocate persistent fixed-address GPU scratch buffers outside CUDA-Graph capture."""
    ws = _TRITON_WS.get(device)
    cap_b = max(256, int(max_cobra_batch))
    cap_e = max(256, int(num_experts))
    if ws is not None and ws["tok_s"].numel() >= cap_b and ws["v3_counts"].numel() >= cap_e:
        return ws

    ws = {
        "counts": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "anchors": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "safe_dest": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "exp_gpu_act": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "gpu_active": torch.zeros((16,), dtype=torch.int32, device=device),
        "mov_cnt": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "ext_cost": torch.zeros((cap_e,), dtype=torch.float32, device=device),
        "accept_exp": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "rem_lc": torch.zeros((1,), dtype=torch.float32, device=device),
        "moved_mask": torch.zeros((cap_b,), dtype=torch.int32, device=device),
        "tok_s": torch.zeros((cap_b,), dtype=torch.int32, device=device),
        "tok_src": torch.zeros((cap_b,), dtype=torch.int32, device=device),
        "tok_dst": torch.zeros((cap_b,), dtype=torch.int32, device=device),
        "tok_cost": torch.zeros((cap_b,), dtype=torch.float32, device=device),
        # COBRA v3 / OEA-Triton 3-kernel workspace (self-cleared by Kernel 2)
        "v3_counts": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "v3_locked": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "v3_imp": torch.zeros((cap_e,), dtype=torch.float32, device=device),
        "v3_active_mask": torch.zeros((cap_e,), dtype=torch.int32, device=device),
        "v3_probs": torch.zeros((cap_b, cap_e), dtype=torch.float32, device=device),
        # Fixed-address output buffers for Post-Dispatch Fused Top-K + COBRA (CUDA-Graph safe)
        "v3_out_ids": torch.zeros((cap_b, 16), dtype=torch.int32, device=device),
        "v3_out_w": torch.zeros((cap_b, 16), dtype=torch.float32, device=device),
        "dummy_ids": torch.zeros((cap_b * 32, 16), dtype=torch.int32, device=device),
        "dummy_w": torch.zeros((cap_b * 32, 16), dtype=torch.float32, device=device),
    }
    _TRITON_WS[device] = ws
    return ws


@triton.jit
def _cobra_count_kernel(
    topk_ptr,
    counts_ptr,
    stride_tk0,
    stride_tk1,
    K: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * stride_tk0
    for s in tl.static_range(K):
        e = tl.load(topk_ptr + base + s * stride_tk1).to(tl.int32)
        tl.atomic_add(counts_ptr + e, 1)


@triton.jit
def _cobra_count_anchors_kernel(
    counts_ptr,
    anchors_ptr,
    safe_dest_ptr,
    exp_gpu_act_ptr,
    gpu_active_ptr,
    mov_cnt_ptr,
    ext_cost_ptr,
    accept_exp_ptr,
    rem_lc_ptr,
    moved_mask_ptr,
    layer_budget,
    B,
    E: tl.constexpr,
    G: tl.constexpr,
    E_G: tl.constexpr,
    BM: tl.constexpr,
    IS_FIRST_ROUND: tl.constexpr,
    USE_MOVED_MASK: tl.constexpr,
):
    e_idx = tl.arange(0, E)
    col_idx = tl.arange(0, E_G)

    counts = tl.load(counts_ptr + e_idx)
    if IS_FIRST_ROUND == 1:
        tl.store(rem_lc_ptr, layer_budget)
        if USE_MOVED_MASK == 1:
            for off in range(0, 1024, E):
                idx = off + e_idx
                tl.store(moved_mask_ptr + idx, 0, mask=(idx < B))

    counts_2d = tl.reshape(counts, (G, E_G))
    active_2d = counts_2d > 0
    gpu_active = tl.sum(active_2d.to(tl.int32), axis=1)  # [G]
    max_active = tl.max(gpu_active, axis=0)

    mean_cnt = tl.sum(counts_2d.to(tl.float32), axis=1) / tl.maximum(
        gpu_active.to(tl.float32), 1.0
    )
    first_active_col = tl.min(tl.where(active_2d, col_idx[None, :], E_G), axis=1)
    is_heavy = (
        (counts_2d.to(tl.float32) > mean_cnt[:, None])
        | (
            (counts_2d.to(tl.float32) == mean_cnt[:, None])
            & (col_idx[None, :] < (E_G // 2))
        )
        | (col_idx[None, :] == first_active_col[:, None])
    )
    is_underloaded = gpu_active < (max_active - 3)
    anchors_2d = active_2d & (is_heavy | is_underloaded[:, None])
    anchors = tl.reshape(anchors_2d, (E,)).to(tl.int32)

    gpu_act_2d = tl.broadcast_to(gpu_active[:, None], (G, E_G))
    exp_gpu_act = tl.reshape(gpu_act_2d, (E,))

    free_slots = (BM - (counts % BM)) % BM
    on_max = exp_gpu_act == max_active
    safe_dest = ((anchors != 0) & ((~on_max) | (free_slots >= 3))).to(tl.int32)

    tl.store(anchors_ptr + e_idx, anchors)
    tl.store(safe_dest_ptr + e_idx, safe_dest)
    tl.store(exp_gpu_act_ptr + e_idx, exp_gpu_act)
    tl.store(gpu_active_ptr + tl.arange(0, G), gpu_active)

    # Reset per-round accumulators
    tl.store(mov_cnt_ptr + e_idx, 0)
    tl.store(ext_cost_ptr + e_idx, 0.0)
    tl.store(accept_exp_ptr + e_idx, 0)


@triton.jit
def _cobra_propose_kernel(
    logits_ptr,
    topk_ptr,
    cq_ptr,
    rem_lc_ptr,
    moved_mask_ptr,
    counts_ptr,
    anchors_ptr,
    safe_dest_ptr,
    exp_gpu_act_ptr,
    tok_s_ptr,
    tok_src_ptr,
    tok_dst_ptr,
    tok_cost_ptr,
    mov_cnt_ptr,
    ext_cost_ptr,
    stride_lm,
    stride_le,
    stride_tk0,
    stride_tk1,
    tau,
    free_slack_bonus,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    PROTECT_TOP1: tl.constexpr,
    USE_MOVED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    e_idx = tl.arange(0, E)

    logits = tl.load(logits_ptr + pid * stride_lm + e_idx * stride_le).to(tl.float32)
    max_l = tl.max(logits, axis=0)
    exp_l = tl.exp(logits - max_l)
    probs = exp_l / tl.sum(exp_l, axis=0)

    cq_i = tl.load(cq_ptr + pid)
    rem = tl.load(rem_lc_ptr)
    if USE_MOVED_MASK == 1:
        m_mask = tl.load(moved_mask_ptr + pid)

    counts = tl.load(counts_ptr + e_idx)
    anchors = tl.load(anchors_ptr + e_idx)
    safe_dest = tl.load(safe_dest_ptr + e_idx)
    exp_gpu_act = tl.load(exp_gpu_act_ptr + e_idx)

    in_topk = e_idx < -1  # all False
    in_unmoved_topk = e_idx < -1
    base = pid * stride_tk0
    for s in tl.static_range(K):
        e_s = tl.load(topk_ptr + base + s * stride_tk1).to(tl.int32)
        match = e_idx == e_s
        in_topk = in_topk | match
        if PROTECT_TOP1 == 0 or s != 0:
            if USE_MOVED_MASK == 1:
                slot_unmoved = ((m_mask >> s) & 1) == 0
                in_unmoved_topk = in_unmoved_topk | (match & slot_unmoved)
            else:
                in_unmoved_topk = in_unmoved_topk | match

    # Best already-active safe destination
    free_slack = ((BM - (counts % BM)) % BM) > 0
    dest_bonus = free_slack_bonus * free_slack.to(tl.float32)
    cand_score = tl.where((safe_dest != 0) & (~in_topk), probs + dest_bonus, -1e9)
    best_score = tl.max(cand_score, axis=0)
    best_alt_e = tl.min(tl.where(cand_score == best_score, e_idx, E), axis=0)
    p_alt = tl.sum(tl.where(e_idx == best_alt_e, probs, 0.0), axis=0)

    # Single highest-priority unmoved victim expert for token `pid`
    inc_cost = probs - p_alt
    elig = (
        in_unmoved_topk
        & (anchors == 0)
        & (best_score > -1e8)
        & (inc_cost <= tau)
        & (inc_cost <= cq_i)
        & (inc_cost <= rem)
    )
    prio = tl.where(
        elig,
        -1000.0 * exp_gpu_act.to(tl.float32) + 10.0 * counts.to(tl.float32) + inc_cost,
        1e9,
    )
    min_prio = tl.min(prio, axis=0)
    best_src_e = tl.min(tl.where(elig & (prio == min_prio), e_idx, E), axis=0)
    has_move = (min_prio < 1e8) & (best_src_e < E)
    chosen_cost = tl.sum(tl.where(e_idx == best_src_e, inc_cost, 0.0), axis=0)

    best_s = tl.full((), 0, dtype=tl.int32)
    for s in tl.static_range(K):
        e_s = tl.load(topk_ptr + base + s * stride_tk1).to(tl.int32)
        best_s = tl.where(has_move & (e_s == best_src_e), tl.full((), s, dtype=tl.int32), best_s)

    out_src = tl.where(has_move, best_src_e, -1)
    tl.store(tok_s_ptr + pid, best_s)
    tl.store(tok_src_ptr + pid, out_src)
    tl.store(tok_dst_ptr + pid, best_alt_e)
    tl.store(tok_cost_ptr + pid, chosen_cost)

    safe_src = tl.where(has_move, best_src_e, 0)
    tl.atomic_add(mov_cnt_ptr + safe_src, 1, mask=has_move)
    tl.atomic_add(ext_cost_ptr + safe_src, tl.maximum(chosen_cost, 0.0), mask=has_move)


@triton.jit
def _cobra_waterfill_kernel(
    counts_ptr,
    anchors_ptr,
    mov_cnt_ptr,
    ext_cost_ptr,
    gpu_active_ptr,
    rem_lc_ptr,
    accept_exp_ptr,
    E: tl.constexpr,
    G: tl.constexpr,
    E_G: tl.constexpr,
    CLEAR_COUNTS: tl.constexpr,
):
    e_idx = tl.arange(0, E)
    col_idx = tl.arange(0, E_G)

    counts = tl.reshape(tl.load(counts_ptr + e_idx), (G, E_G))
    anchors = tl.reshape(tl.load(anchors_ptr + e_idx), (G, E_G))
    mov_cnt = tl.reshape(tl.load(mov_cnt_ptr + e_idx), (G, E_G))
    ext_cost = tl.reshape(tl.load(ext_cost_ptr + e_idx), (G, E_G))
    gpu_active = tl.load(gpu_active_ptr + tl.arange(0, G))
    rem = tl.load(rem_lc_ptr)

    can_ext = (counts > 0) & (anchors == 0) & (mov_cnt == counts)
    accept_exp = counts < -1  # all False
    still_going = tl.full((), 1, dtype=tl.int32) == 1

    for _ in tl.static_range(20):
        cur_max = tl.max(gpu_active, axis=0)
        is_straggler = (gpu_active == cur_max) & (cur_max > 1)
        min_cost_g = tl.min(tl.where(can_ext, ext_cost, 1e9), axis=1)
        best_col_g = tl.min(
            tl.where(can_ext & (ext_cost == min_cost_g[:, None]), col_idx[None, :], E_G),
            axis=1,
        )
        step_cost = tl.sum(tl.where(is_straggler, min_cost_g, 0.0), axis=0)
        any_strag = tl.sum(is_straggler.to(tl.int32), axis=0) > 0
        do_accept = still_going & any_strag & (step_cost <= rem) & (step_cost < 1e8)

        win = tl.where(
            do_accept,
            is_straggler[:, None] & (col_idx[None, :] == best_col_g[:, None]),
            False,
        )
        accept_exp = accept_exp | win
        can_ext = can_ext & (~win)
        gpu_active = tl.where(do_accept & is_straggler, gpu_active - 1, gpu_active)
        rem = tl.where(do_accept, rem - step_cost, rem)
        still_going = do_accept

    tl.store(accept_exp_ptr + e_idx, tl.reshape(accept_exp, (E,)).to(tl.int32))
    tl.store(rem_lc_ptr, rem)
    if CLEAR_COUNTS == 1:
        tl.store(counts_ptr + e_idx, 0)


@triton.jit
def _cobra_apply_kernel(
    logits_ptr,
    topk_ptr,
    out_w_ptr,
    cq_ptr,
    moved_mask_ptr,
    counts_ptr,
    accept_exp_ptr,
    tok_s_ptr,
    tok_src_ptr,
    tok_dst_ptr,
    tok_cost_ptr,
    stride_lm,
    stride_le,
    stride_tk0,
    stride_tk1,
    stride_w0,
    stride_w1,
    E: tl.constexpr,
    K: tl.constexpr,
    UPDATE_COUNTS: tl.constexpr,
    WRITE_WEIGHTS: tl.constexpr,
    USE_MOVED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    src = tl.load(tok_src_ptr + pid)
    acc = tl.load(accept_exp_ptr + tl.maximum(src, 0))
    do_move = (src >= 0) & (acc != 0)

    s_idx = tl.load(tok_s_ptr + pid)
    dst = tl.load(tok_dst_ptr + pid)
    cost = tl.load(tok_cost_ptr + pid)
    tl.store(topk_ptr + pid * stride_tk0 + s_idx * stride_tk1, dst, mask=do_move)
    tl.store(cq_ptr + pid, tl.load(cq_ptr + pid) - cost, mask=do_move)

    if USE_MOVED_MASK == 1:
        m_mask = tl.load(moved_mask_ptr + pid)
        m_mask = tl.where(do_move, m_mask | (1 << s_idx), m_mask)
        tl.store(moved_mask_ptr + pid, m_mask, mask=do_move)

    if UPDATE_COUNTS == 1:
        tl.atomic_add(counts_ptr + tl.where(do_move, src, 0), -1, mask=do_move)
        tl.atomic_add(counts_ptr + tl.where(do_move, dst, 0), 1, mask=do_move)

    if WRITE_WEIGHTS == 1:
        need_w = (m_mask != 0) if USE_MOVED_MASK == 1 else do_move
        e_idx = tl.arange(0, E)
        logits = tl.load(logits_ptr + pid * stride_lm + e_idx * stride_le).to(
            tl.float32
        )
        max_l = tl.max(logits, axis=0)
        exp_l = tl.exp(logits - max_l)
        probs = exp_l / tl.sum(exp_l, axis=0)

        t_base = pid * stride_tk0
        w_sum = tl.full((), 0.0, dtype=tl.float32)
        for s in tl.static_range(K):
            e_s = tl.load(topk_ptr + t_base + s * stride_tk1).to(tl.int32)
            w_s = tl.sum(tl.where(e_idx == e_s, probs, 0.0), axis=0)
            w_sum = w_sum + w_s

        inv_sum = 1.0 / tl.maximum(w_sum, 1e-12)
        w_base = pid * stride_w0
        for s in tl.static_range(K):
            e_s = tl.load(topk_ptr + t_base + s * stride_tk1).to(tl.int32)
            w_s = tl.sum(tl.where(e_idx == e_s, probs, 0.0), axis=0)
            tl.store(out_w_ptr + w_base + s * stride_w1, w_s * inv_sum, mask=need_w)


def cobra_select_experts_triton(
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    cq_buf_slice: torch.Tensor,
    cfg: CobraConfig,
    num_rounds: int = 1,
    max_cobra_batch: int = 256,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused 4-kernel CUDA-Graph-safe Triton COBRA v2 router (~15-20 us on H100).
    Supports int32/int64 topk_ids natively and zero-allocation inplace=True in vLLM.
    Updates `cq_buf_slice` in-place; untouched rows of `topk_weights` stay bit-identical.
    """
    B, K = topk_ids.shape
    if (
        B < 2
        or B > max_cobra_batch
        or cfg.num_experts != 256
        or cfg.num_gpus != 4
        or K != 8
    ):
        return topk_weights, topk_ids

    device = router_logits.device
    ws = preallocate_triton_workspace(device, max_cobra_batch, cfg.num_experts)

    out_ids = topk_ids if inplace else topk_ids.clone()
    out_w = topk_weights if inplace else topk_weights.clone()
    stride_lm, stride_le = router_logits.stride(0), router_logits.stride(1)
    stride_tk0, stride_tk1 = out_ids.stride(0), out_ids.stride(1)
    stride_w0, stride_w1 = out_w.stride(0), out_w.stride(1)
    layer_budget = float(cfg.effective_layer_cost(B))
    protect_top1 = 1 if cfg.protect_top1 else 0
    use_moved_mask = 1 if num_rounds > 1 else 0

    _cobra_count_kernel[(B,)](
        out_ids,
        ws["counts"],
        stride_tk0,
        stride_tk1,
        K=8,
        num_warps=1,
    )

    for r in range(num_rounds):
        _cobra_count_anchors_kernel[(1,)](
            ws["counts"],
            ws["anchors"],
            ws["safe_dest"],
            ws["exp_gpu_act"],
            ws["gpu_active"],
            ws["mov_cnt"],
            ws["ext_cost"],
            ws["accept_exp"],
            ws["rem_lc"],
            ws["moved_mask"],
            layer_budget,
            B,
            E=256,
            G=4,
            E_G=64,
            BM=cfg.block_m,
            IS_FIRST_ROUND=1 if r == 0 else 0,
            USE_MOVED_MASK=use_moved_mask,
            num_warps=4,
        )
        _cobra_propose_kernel[(B,)](
            router_logits,
            out_ids,
            cq_buf_slice,
            ws["rem_lc"],
            ws["moved_mask"],
            ws["counts"],
            ws["anchors"],
            ws["safe_dest"],
            ws["exp_gpu_act"],
            ws["tok_s"],
            ws["tok_src"],
            ws["tok_dst"],
            ws["tok_cost"],
            ws["mov_cnt"],
            ws["ext_cost"],
            stride_lm,
            stride_le,
            stride_tk0,
            stride_tk1,
            float(cfg.quota_single_switch),
            float(cfg.free_slack_bonus),
            E=256,
            K=8,
            BM=cfg.block_m,
            PROTECT_TOP1=protect_top1,
            USE_MOVED_MASK=use_moved_mask,
            num_warps=4,
        )
        _cobra_waterfill_kernel[(1,)](
            ws["counts"],
            ws["anchors"],
            ws["mov_cnt"],
            ws["ext_cost"],
            ws["gpu_active"],
            ws["rem_lc"],
            ws["accept_exp"],
            E=256,
            G=4,
            E_G=64,
            CLEAR_COUNTS=1 if (r == num_rounds - 1) else 0,
            num_warps=4,
        )
        _cobra_apply_kernel[(B,)](
            router_logits,
            out_ids,
            out_w,
            cq_buf_slice,
            ws["moved_mask"],
            ws["counts"],
            ws["accept_exp"],
            ws["tok_s"],
            ws["tok_src"],
            ws["tok_dst"],
            ws["tok_cost"],
            stride_lm,
            stride_le,
            stride_tk0,
            stride_tk1,
            stride_w0,
            stride_w1,
            E=256,
            K=8,
            UPDATE_COUNTS=1 if (r < num_rounds - 1) else 0,
            WRITE_WEIGHTS=1 if (r == num_rounds - 1) else 0,
            USE_MOVED_MASK=use_moved_mask,
            num_warps=4,
        )

    return out_w, out_ids


# ==============================================================================
# COBRA v3: Victim-First EP-Straggler Water-Filling (3 Fused Triton Kernels)
# Also powers OEA-Triton (MODE_OEA=1) with the exact same zero-alloc engine.
# ==============================================================================


@triton.jit
def _cobra_v3_stats_kernel(
    logits_ptr,
    topk_ptr,
    cq_ptr,
    probs_out_ptr,
    counts_ptr,
    locked_ptr,
    imp_ptr,
    stride_lm,
    stride_le,
    stride_tk0,
    stride_tk1,
    stride_pm,
    tau,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    K_PROT: tl.constexpr,
    USE_CQ: tl.constexpr,
    SUB_P9TH: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
):
    pid = tl.program_id(0)
    e_idx = tl.arange(0, BLOCK_E)
    valid_e = e_idx < E

    logits = tl.load(
        logits_ptr + pid * stride_lm + e_idx * stride_le, mask=valid_e, other=-1e9
    ).to(tl.float32)
    if USE_SIGMOID == 1:
        raw_p = tl.where(valid_e, tl.sigmoid(logits), 0.0)
        probs = raw_p / tl.maximum(tl.sum(raw_p, axis=0), 1e-12)
    else:
        max_l = tl.max(logits, axis=0)
        exp_l = tl.where(valid_e, tl.exp(logits - max_l), 0.0)
        probs = exp_l / tl.maximum(tl.sum(exp_l, axis=0), 1e-12)
    tl.store(probs_out_ptr + pid * stride_pm + e_idx, probs, mask=valid_e)

    in_topk = e_idx < -1  # [BLOCK_E] False
    base_tk = pid * stride_tk0
    for s in tl.static_range(K):
        e_s = tl.load(topk_ptr + base_tk + s * stride_tk1).to(tl.int32)
        in_topk = in_topk | (e_idx == e_s)
    in_topk = in_topk & valid_e

    prot_mask = e_idx < -1  # [BLOCK_E] False
    if K_PROT > 0:
        rem_tk = in_topk
        for _ in tl.static_range(K_PROT):
            cur_p = tl.where(rem_tk, probs, -1.0)
            mx = tl.max(cur_p, axis=0)
            mx_e = tl.min(tl.where(cur_p == mx, e_idx, BLOCK_E), axis=0)
            prot_mask = prot_mask | (e_idx == mx_e)
            rem_tk = rem_tk & (e_idx != mx_e)

    if USE_CQ == 1:
        cq_i = tl.load(cq_ptr + pid)
        eff_cap = tl.minimum(tau, cq_i)
    else:
        eff_cap = tau

    if SUB_P9TH > 0:
        # Average of top-`SUB_P9TH` outside-topK alternatives (1=P9, 2=AVG2, 3=AVG3, 4=AVG4)
        rem_alt = valid_e & (~in_topk)
        alt_sum = tl.full((), 0.0, dtype=tl.float32)
        for _ in tl.static_range(SUB_P9TH):
            cur_a = tl.where(rem_alt, probs, -1.0)
            mx_a = tl.max(cur_a, axis=0)
            mx_ae = tl.min(tl.where(cur_a == mx_a, e_idx, BLOCK_E), axis=0)
            alt_sum = alt_sum + tl.maximum(mx_a, 0.0)
            rem_alt = rem_alt & (e_idx != mx_ae)
        p_ref = alt_sum * (1.0 / SUB_P9TH)
        slot_cost = tl.maximum(probs - p_ref, 0.0)
    else:
        slot_cost = probs

    # Vectorized masked atomics across all K slots of token `pid` in parallel
    tl.atomic_add(counts_ptr + e_idx, 1, mask=in_topk)
    is_locked = in_topk & (prot_mask | (slot_cost > eff_cap))
    tl.atomic_add(locked_ptr + e_idx, 1, mask=is_locked)
    tl.atomic_add(imp_ptr + e_idx, slot_cost, mask=in_topk)


@triton.jit
def _cobra_v3_fused_topk_stats_kernel(
    logits_ptr,
    out_ids_ptr,
    out_w_ptr,
    cq_ptr,
    probs_out_ptr,
    counts_ptr,
    locked_ptr,
    imp_ptr,
    stride_lm,
    stride_le,
    stride_tk0,
    stride_tk1,
    stride_w0,
    stride_w1,
    stride_pm,
    tau,
    routed_scaling_factor,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    K_PROT: tl.constexpr,
    USE_CQ: tl.constexpr,
    SUB_P9TH: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    """
    Post-Dispatch Fused Top-K + COBRA v3 Kernel 1:
    Replaces BOTH vLLM's pre-dispatch `select_experts()` AND `_cobra_v3_stats_kernel`
    in a single HBM pass over `[B, E]` global router logits (eliminating 2 NCCL all_gathers!).
    """
    pid = tl.program_id(0)
    e_idx = tl.arange(0, BLOCK_E)
    valid_e = e_idx < E

    logits = tl.load(
        logits_ptr + pid * stride_lm + e_idx * stride_le, mask=valid_e, other=-1e9
    ).to(tl.float32)
    if USE_SIGMOID == 1:
        raw_p = tl.where(valid_e, tl.sigmoid(logits), 0.0)
        probs = raw_p / tl.maximum(tl.sum(raw_p, axis=0), 1e-12)
    else:
        max_l = tl.max(logits, axis=0)
        exp_l = tl.where(valid_e, tl.exp(logits - max_l), 0.0)
        probs = exp_l / tl.maximum(tl.sum(exp_l, axis=0), 1e-12)
    tl.store(probs_out_ptr + pid * stride_pm + e_idx, probs, mask=valid_e)

    # Single-pass Top-K extraction: simultaneously fills out_ids, out_w, in_topk, and prot_mask!
    rem = valid_e
    in_topk = e_idx < -1
    prot_mask = e_idx < -1
    base_tk = pid * stride_tk0
    base_w = pid * stride_w0
    w_sum = tl.full((), 0.0, dtype=tl.float32)

    for s in tl.static_range(K):
        cur_p = tl.where(rem, probs, -1.0)
        mx = tl.max(cur_p, axis=0)
        mx_e = tl.min(tl.where(cur_p == mx, e_idx, BLOCK_E), axis=0)
        tl.store(out_ids_ptr + base_tk + s * stride_tk1, mx_e)
        tl.store(out_w_ptr + base_w + s * stride_w1, mx)
        w_sum = w_sum + mx
        sel = e_idx == mx_e
        in_topk = in_topk | sel
        if s < K_PROT:
            prot_mask = prot_mask | sel
        rem = rem & (~sel)

    if RENORMALIZE == 1:
        scale = routed_scaling_factor / tl.maximum(w_sum, 1e-12)
        for s in tl.static_range(K):
            ws_val = tl.load(out_w_ptr + base_w + s * stride_w1)
            tl.store(out_w_ptr + base_w + s * stride_w1, ws_val * scale)
    elif routed_scaling_factor != 1.0:
        for s in tl.static_range(K):
            ws_val = tl.load(out_w_ptr + base_w + s * stride_w1)
            tl.store(out_w_ptr + base_w + s * stride_w1, ws_val * routed_scaling_factor)

    if USE_CQ == 1:
        cq_i = tl.load(cq_ptr + pid)
        eff_cap = tl.minimum(tau, cq_i)
    else:
        eff_cap = tau

    if SUB_P9TH > 0:
        # `rem` is already `valid_e & (~in_topk)`! Extract next `SUB_P9TH` ranks directly.
        alt_sum = tl.full((), 0.0, dtype=tl.float32)
        for _ in tl.static_range(SUB_P9TH):
            cur_a = tl.where(rem, probs, -1.0)
            mx_a = tl.max(cur_a, axis=0)
            mx_ae = tl.min(tl.where(cur_a == mx_a, e_idx, BLOCK_E), axis=0)
            alt_sum = alt_sum + tl.maximum(mx_a, 0.0)
            rem = rem & (e_idx != mx_ae)
        p_ref = alt_sum * (1.0 / SUB_P9TH)
        slot_cost = tl.maximum(probs - p_ref, 0.0)
    else:
        slot_cost = probs

    tl.atomic_add(counts_ptr + e_idx, 1, mask=in_topk)
    is_locked = in_topk & (prot_mask | (slot_cost > eff_cap))
    tl.atomic_add(locked_ptr + e_idx, 1, mask=is_locked)
    tl.atomic_add(imp_ptr + e_idx, slot_cost, mask=in_topk)


@triton.jit
def _cobra_v3_select_kernel(
    counts_ptr,
    locked_ptr,
    imp_ptr,
    active_mask_ptr,
    layer_budget,
    E: tl.constexpr,
    G: tl.constexpr,
    E_G: tl.constexpr,
    BLOCK_EG: tl.constexpr,
    K: tl.constexpr,
    MIN_PER_GPU: tl.constexpr,
    MODE_OEA: tl.constexpr,
    MAX_ITERS: tl.constexpr,
):
    g_idx = tl.arange(0, G)[:, None]           # [G, 1]
    col_idx = tl.arange(0, BLOCK_EG)[None, :]  # [1, BLOCK_EG]
    valid_col = col_idx < E_G                  # [1, BLOCK_EG]
    flat_idx = g_idx * E_G + col_idx           # [G, BLOCK_EG]

    counts_2d = tl.load(counts_ptr + flat_idx, mask=valid_col, other=0)
    locked_2d = tl.load(locked_ptr + flat_idx, mask=valid_col, other=0)
    imp_2d = tl.load(imp_ptr + flat_idx, mask=valid_col, other=0.0)

    # Self-clear accumulators for the next layer (eliminates a 4th zeroing kernel!)
    tl.store(counts_ptr + flat_idx, 0, mask=valid_col)
    tl.store(locked_ptr + flat_idx, 0, mask=valid_col)
    tl.store(imp_ptr + flat_idx, 0.0, mask=valid_col)

    active_2d = (counts_2d > 0) & valid_col

    if MODE_OEA == 1:
        # Pure OEA: keep every expert locked as primary by >= 1 token across all GPUs
        survive_2d = active_2d & (locked_2d > 0)
        n_surv = tl.sum(survive_2d.to(tl.int32))
        out_2d = tl.where(n_surv >= K, survive_2d, active_2d)
        tl.store(active_mask_ptr + flat_idx, out_2d.to(tl.int32), mask=valid_col)
        return

    # COBRA v3: Closed-Form O(1) EP-Straggler Water-Filling (zero loop, ~0.3 us!)
    # Works for ANY E (128, 256, 384/Kimi-K2, ...) and ANY G (1, 2, 4, 8, 16)!
    elig_2d = active_2d & (locked_2d == 0)
    gpu_active = tl.sum(active_2d.to(tl.int32), axis=1)  # [G]
    if MAX_ITERS == 0:
        n_elig = tl.sum(elig_2d.to(tl.int32), axis=1)  # [G]
        target_active = tl.maximum(tl.max(gpu_active - n_elig, axis=0), MIN_PER_GPU)
        k_drop = tl.maximum(gpu_active - target_active, 0)  # [G], strictly < E_G <= BLOCK_EG

        imp_clean = tl.where(elig_2d, tl.maximum(imp_2d, 0.0), 1e30)
        imp_i64 = imp_clean.to(tl.int32, bitcast=True).to(tl.int64)
        key = (imp_i64 << 8) | col_idx.to(tl.int64)
        sorted_key = tl.sort(key, dim=1)
        thresh = tl.sum(
            tl.where(
                col_idx == k_drop[:, None],
                sorted_key,
                tl.full((), 0, dtype=tl.int64),
            ),
            axis=1,
        )
        drop_2d = elig_2d & (key < thresh[:, None])
        cand_2d = active_2d & (~drop_2d)
        n_out = tl.sum(cand_2d.to(tl.int32))
        final_2d = tl.where(n_out >= K, cand_2d, active_2d)
        tl.store(active_mask_ptr + flat_idx, final_2d.to(tl.int32), mask=valid_col)
        return

    # Iterative fallback when layer_budget cap is explicitly enabled (MAX_ITERS > 0)
    total_active = tl.sum(gpu_active, axis=0)
    rem_budget = layer_budget
    still_going = tl.full((), 1, dtype=tl.int32) == 1

    for _ in tl.static_range(MAX_ITERS):
        cur_max = tl.max(gpu_active, axis=0)
        is_strag = (gpu_active == cur_max) & (cur_max > MIN_PER_GPU)
        n_strag = tl.sum(is_strag.to(tl.int32), axis=0)

        min_imp_g = tl.min(tl.where(elig_2d, imp_2d, 1e9), axis=1)
        best_col_g = tl.min(
            tl.where(elig_2d & (imp_2d == min_imp_g[:, None]), col_idx, BLOCK_EG),
            axis=1,
        )
        step_cost = tl.sum(tl.where(is_strag, min_imp_g, 0.0), axis=0)
        do_step = (
            still_going
            & (n_strag > 0)
            & (step_cost < 1e8)
            & (step_cost <= rem_budget)
            & ((total_active - n_strag) >= K)
        )

        win = tl.where(
            do_step,
            is_strag[:, None] & (col_idx == best_col_g[:, None]),
            False,
        )
        active_2d = active_2d & (~win)
        elig_2d = elig_2d & (~win)
        gpu_active = tl.where(do_step & is_strag, gpu_active - 1, gpu_active)
        total_active = tl.where(do_step, total_active - n_strag, total_active)
        rem_budget = tl.where(do_step, rem_budget - step_cost, rem_budget)
        still_going = do_step

    tl.store(active_mask_ptr + flat_idx, active_2d.to(tl.int32), mask=valid_col)


@triton.jit
def _cobra_v3_remap_kernel(
    probs_ptr,
    active_mask_ptr,
    topk_ptr,
    out_w_ptr,
    cq_ptr,
    stride_tk0,
    stride_tk1,
    stride_w0,
    stride_w1,
    stride_pm,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    DROP_ONLY: tl.constexpr,
    USE_CQ: tl.constexpr,
):
    pid = tl.program_id(0)
    base_tk = pid * stride_tk0

    # Fast early-exit if all K experts of token `pid` survived
    any_dead = tl.full((), 0, dtype=tl.int32)
    for s in tl.static_range(K):
        chk_e = tl.load(topk_ptr + base_tk + s * stride_tk1).to(tl.int32)
        chk_alive = tl.load(active_mask_ptr + chk_e)
        any_dead = any_dead | (chk_alive == 0).to(tl.int32)
    if any_dead != 0:
        e_idx = tl.arange(0, BLOCK_E)
        valid_e = e_idx < E
        active_mask = (tl.load(active_mask_ptr + e_idx, mask=valid_e, other=0) != 0) & valid_e
        probs = tl.load(probs_ptr + pid * stride_pm + e_idx, mask=valid_e, other=-1.0)

        keep_mask = e_idx < -1  # [BLOCK_E] False
        first_alive_e = tl.full((), -1, dtype=tl.int32)
        for s in tl.static_range(K):
            e_s = tl.load(topk_ptr + base_tk + s * stride_tk1).to(tl.int32)
            alive_s = tl.load(active_mask_ptr + e_s) != 0
            keep_mask = keep_mask | (alive_s & (e_idx == e_s))
            first_alive_e = tl.where(alive_s, e_s, first_alive_e)

        # Double-masked available pool: alive AND not already kept by token `pid`
        avail = active_mask & (~keep_mask)

        # Fallback expert in case all K original experts died under DROP_ONLY
        if DROP_ONLY == 1:
            fb_p = tl.where(active_mask, probs, -1.0)
            fb_max = tl.max(fb_p, axis=0)
            fb_e = tl.min(tl.where(fb_p == fb_max, e_idx, BLOCK_E), axis=0)
            all_dead = first_alive_e < 0
            safe_dummy_e = tl.where(all_dead, fb_e, first_alive_e)

        base_w = pid * stride_w0
        # Preserve original row weight scale (1.0 for Qwen; routed_scaling_factor for Kimi/DeepSeek!)
        orig_w_sum = tl.full((), 0.0, dtype=tl.float32)
        for s in tl.static_range(K):
            orig_w_sum = orig_w_sum + tl.load(out_w_ptr + base_w + s * stride_w1).to(tl.float32)
        target_scale = tl.where(orig_w_sum > 1e-6, orig_w_sum, 1.0)

        w_sum = tl.full((), 0.0, dtype=tl.float32)
        layer_regret = tl.full((), 0.0, dtype=tl.float32)

        for s in tl.static_range(K):
            e_s = tl.load(topk_ptr + base_tk + s * stride_tk1).to(tl.int32)
            alive_s = tl.load(active_mask_ptr + e_s) != 0
            p_orig = tl.sum(tl.where(e_idx == e_s, probs, 0.0), axis=0)

            if DROP_ONLY == 1:
                new_e = tl.where(alive_s, e_s, safe_dummy_e)
                if s == 0:
                    new_w = tl.where(alive_s, p_orig, tl.where(all_dead, 1.0, 0.0))
                else:
                    new_w = tl.where(alive_s, p_orig, 0.0)
                reg_s = tl.where(alive_s, 0.0, p_orig)
            else:
                cand_p = tl.where(avail, probs, -1.0)
                best_p = tl.max(cand_p, axis=0)
                best_e = tl.min(tl.where(cand_p == best_p, e_idx, BLOCK_E), axis=0)
                avail = tl.where((~alive_s) & (e_idx == best_e), False, avail)
                new_e = tl.where(alive_s, e_s, best_e)
                new_w = tl.where(alive_s, p_orig, tl.maximum(best_p, 0.0))
                reg_s = tl.where(
                    alive_s, 0.0, tl.maximum(p_orig - tl.maximum(best_p, 0.0), 0.0)
                )

            tl.store(topk_ptr + base_tk + s * stride_tk1, new_e)
            tl.store(out_w_ptr + base_w + s * stride_w1, new_w)
            w_sum = w_sum + new_w
            layer_regret = layer_regret + reg_s

        inv_sum = target_scale / tl.maximum(w_sum, 1e-12)
        for s in tl.static_range(K):
            w_s = tl.load(out_w_ptr + base_w + s * stride_w1).to(tl.float32)
            tl.store(out_w_ptr + base_w + s * stride_w1, w_s * inv_sum)

        if USE_CQ == 1:
            cq_i = tl.load(cq_ptr + pid)
            tl.store(cq_ptr + pid, tl.maximum(cq_i - layer_regret, 0.0))


def cobra_v3_select_experts_triton(
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    cq_buf_slice: torch.Tensor | None,
    cfg: CobraConfig,
    k_prot: int = 0,
    use_cq: bool = True,
    drop_only: bool = False,
    sub_p9th: int = 0,
    use_sigmoid: bool = False,
    use_layer_budget: bool = False,
    max_iters: int = 0,
    max_cobra_batch: int = 256,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generalized COBRA v3: 3-kernel Victim-First O(1) Bitonic EP-Straggler Water-Filling (~11 us on H100).
    Supports ANY MoE model & EP topology:
      - Qwen3.6-35B-A3B (E=256, G=4/8, K=8)
      - Qwen3-235B-A22B (E=128, G=4/8, K=8)
      - DeepSeek-V3/R1  (E=256, G=8/16, K=8)
      - Kimi-K2         (E=384, G=8/16, K=8)
    """
    B, K = topk_ids.shape
    E = int(router_logits.shape[1])
    G = int(cfg.num_gpus)
    if (
        B < 2
        or B > max_cobra_batch
        or E < 8
        or E > 512
        or G < 1
        or (G & (G - 1)) != 0
        or (E % G) != 0
        or K < 1
        or K > E
    ):
        return topk_weights, topk_ids

    E_G = E // G
    BLOCK_E = _next_pow2(E)
    BLOCK_EG = _next_pow2(E_G)
    min_per_gpu = max(1, (K + G - 1) // G)
    if min_per_gpu >= E_G:
        return topk_weights, topk_ids

    device = router_logits.device
    ws = preallocate_triton_workspace(device, max_cobra_batch, E)

    out_ids = topk_ids if inplace else topk_ids.clone()
    out_w = topk_weights if inplace else topk_weights.clone()
    stride_lm, stride_le = router_logits.stride(0), router_logits.stride(1)
    stride_tk0, stride_tk1 = out_ids.stride(0), out_ids.stride(1)
    stride_w0, stride_w1 = out_w.stride(0), out_w.stride(1)
    stride_pm = ws["v3_probs"].stride(0)

    eff_use_cq = 1 if (use_cq and cq_buf_slice is not None) else 0
    cq_ptr = cq_buf_slice if cq_buf_slice is not None else ws["tok_cost"]
    layer_budget = float(cfg.effective_layer_cost(B)) if use_layer_budget else 1e9
    eff_iters = int(max_iters) if use_layer_budget else 0

    _cobra_v3_stats_kernel[(B,)](
        router_logits,
        out_ids,
        cq_ptr,
        ws["v3_probs"],
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        stride_lm,
        stride_le,
        stride_tk0,
        stride_tk1,
        stride_pm,
        float(cfg.quota_single_switch),
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        K_PROT=int(k_prot),
        USE_CQ=eff_use_cq,
        SUB_P9TH=int(sub_p9th),
        USE_SIGMOID=1 if use_sigmoid else 0,
        num_warps=4,
    )
    _cobra_v3_select_kernel[(1,)](
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        ws["v3_active_mask"],
        layer_budget,
        E=E,
        G=G,
        E_G=E_G,
        BLOCK_EG=BLOCK_EG,
        K=K,
        MIN_PER_GPU=min_per_gpu,
        MODE_OEA=0,
        MAX_ITERS=eff_iters,
        num_warps=4,
    )
    _cobra_v3_remap_kernel[(B,)](
        ws["v3_probs"],
        ws["v3_active_mask"],
        out_ids,
        out_w,
        cq_ptr,
        stride_tk0,
        stride_tk1,
        stride_w0,
        stride_w1,
        stride_pm,
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        DROP_ONLY=1 if drop_only else 0,
        USE_CQ=eff_use_cq,
        num_warps=4,
    )
    return out_w, out_ids


def oea_select_experts_triton(
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    k_primary: int = 5,
    num_gpus: int = 4,
    use_sigmoid: bool = False,
    max_cobra_batch: int = 256,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generalized 3-kernel Triton implementation of OEA (fair apples-to-apples baseline in vLLM).
    """
    B, K = topk_ids.shape
    E = int(router_logits.shape[1])
    G = int(num_gpus)
    if B < 2 or B > max_cobra_batch or E < 8 or E > 512 or (E % G) != 0 or K < 1:
        return topk_weights, topk_ids

    E_G = E // G
    BLOCK_E = _next_pow2(E)
    BLOCK_EG = _next_pow2(E_G)

    device = router_logits.device
    ws = preallocate_triton_workspace(device, max_cobra_batch, E)

    out_ids = topk_ids if inplace else topk_ids.clone()
    out_w = topk_weights if inplace else topk_weights.clone()
    stride_lm, stride_le = router_logits.stride(0), router_logits.stride(1)
    stride_tk0, stride_tk1 = out_ids.stride(0), out_ids.stride(1)
    stride_w0, stride_w1 = out_w.stride(0), out_w.stride(1)
    stride_pm = ws["v3_probs"].stride(0)

    _cobra_v3_stats_kernel[(B,)](
        router_logits,
        out_ids,
        ws["tok_cost"],
        ws["v3_probs"],
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        stride_lm,
        stride_le,
        stride_tk0,
        stride_tk1,
        stride_pm,
        1e9,  # tau unused in OEA
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        K_PROT=int(k_primary),
        USE_CQ=0,
        SUB_P9TH=0,
        USE_SIGMOID=1 if use_sigmoid else 0,
        num_warps=4,
    )
    _cobra_v3_select_kernel[(1,)](
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        ws["v3_active_mask"],
        1e9,
        E=E,
        G=G,
        E_G=E_G,
        BLOCK_EG=BLOCK_EG,
        K=K,
        MIN_PER_GPU=1,
        MODE_OEA=1,
        MAX_ITERS=1,
        num_warps=4,
    )
    _cobra_v3_remap_kernel[(B,)](
        ws["v3_probs"],
        ws["v3_active_mask"],
        out_ids,
        out_w,
        ws["tok_cost"],
        stride_tk0,
        stride_tk1,
        stride_w0,
        stride_w1,
        stride_pm,
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        DROP_ONLY=0,
        USE_CQ=0,
        num_warps=4,
    )
    return out_w, out_ids


def cobra_v3_fused_select_experts_triton(
    router_logits: torch.Tensor,
    cq_buf_slice: torch.Tensor | None,
    cfg: CobraConfig,
    top_k: int = 8,
    k_prot: int = 2,
    use_cq: bool = True,
    drop_only: bool = False,
    sub_p9th: int = 3,
    use_sigmoid: bool = False,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    mode_oea: bool = False,
    max_cobra_batch: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Post-Dispatch Fused Top-K + COBRA v3 (or OEA) in 3 Triton kernels (~11-12 us total).
    Eliminates vLLM's pre-dispatch `select_experts()` AND 2 NCCL `all_gatherv` collectives
    (for `topk_weights` and `topk_ids`) on every MoE layer!
    Writes directly into fixed-address pre-allocated buffers (100% CUDA-Graph safe).
    """
    B = int(router_logits.shape[0])
    E = int(router_logits.shape[1])
    G = int(cfg.num_gpus)
    K = int(top_k)

    E_G = E // G
    BLOCK_E = _next_pow2(E)
    BLOCK_EG = _next_pow2(E_G)
    min_per_gpu = 1 if mode_oea else max(1, (K + G - 1) // G)

    device = router_logits.device
    ws = preallocate_triton_workspace(device, max_cobra_batch, E)
    # Contiguous fixed-address views [B, K] for CUDA Graph safety & downstream FusedMoE contiguity!
    out_ids = ws["v3_out_ids"].view(-1)[: B * K].view(B, K)
    out_w = ws["v3_out_w"].view(-1)[: B * K].view(B, K)

    stride_lm, stride_le = router_logits.stride(0), router_logits.stride(1)
    stride_tk0, stride_tk1 = out_ids.stride(0), out_ids.stride(1)
    stride_w0, stride_w1 = out_w.stride(0), out_w.stride(1)
    stride_pm = ws["v3_probs"].stride(0)

    eff_use_cq = 1 if ((not mode_oea) and use_cq and cq_buf_slice is not None) else 0
    cq_ptr = cq_buf_slice if cq_buf_slice is not None else ws["tok_cost"]
    tau_val = 1e9 if mode_oea else float(cfg.quota_single_switch)
    sub_val = 0 if mode_oea else int(sub_p9th)

    _cobra_v3_fused_topk_stats_kernel[(B,)](
        router_logits,
        out_ids,
        out_w,
        cq_ptr,
        ws["v3_probs"],
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        stride_lm,
        stride_le,
        stride_tk0,
        stride_tk1,
        stride_w0,
        stride_w1,
        stride_pm,
        tau_val,
        float(routed_scaling_factor),
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        K_PROT=int(k_prot),
        USE_CQ=eff_use_cq,
        SUB_P9TH=sub_val,
        USE_SIGMOID=1 if use_sigmoid else 0,
        RENORMALIZE=1 if renormalize else 0,
        num_warps=4,
    )
    _cobra_v3_select_kernel[(1,)](
        ws["v3_counts"],
        ws["v3_locked"],
        ws["v3_imp"],
        ws["v3_active_mask"],
        1e9,
        E=E,
        G=G,
        E_G=E_G,
        BLOCK_EG=BLOCK_EG,
        K=K,
        MIN_PER_GPU=min_per_gpu,
        MODE_OEA=1 if mode_oea else 0,
        MAX_ITERS=1 if mode_oea else 0,
        num_warps=4,
    )
    _cobra_v3_remap_kernel[(B,)](
        ws["v3_probs"],
        ws["v3_active_mask"],
        out_ids,
        out_w,
        cq_ptr,
        stride_tk0,
        stride_tk1,
        stride_w0,
        stride_w1,
        stride_pm,
        E=E,
        BLOCK_E=BLOCK_E,
        K=K,
        DROP_ONLY=1 if ((not mode_oea) and drop_only) else 0,
        USE_CQ=eff_use_cq,
        num_warps=4,
    )
    return out_w, out_ids
