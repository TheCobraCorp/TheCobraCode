import os
import torch

from cobra import CobraConfig
from cobra_gpu import cobra_reroute_gpu, compute_layer_stats_gpu, oea_reroute_gpu
from cobra_triton import (
    cobra_select_experts_triton,
    cobra_v3_fused_select_experts_triton,
    cobra_v3_select_experts_triton,
    oea_select_experts_triton,
    preallocate_triton_workspace,
)

COBRA_MODE = os.environ.get("COBRA_MODE", "off").strip().lower()
if COBRA_MODE not in ("off", "v3", "cobra", "oea", "noop"):
    raise ValueError(
        f"Invalid COBRA_MODE={COBRA_MODE!r}; expected 'off', 'v3', 'cobra', 'oea', or 'noop'."
    )

COBRA_TAU = float(os.environ.get("COBRA_TAU", "1.0" if COBRA_MODE == "v3" else "0.01"))
COBRA_Q_CONV = float(os.environ.get("COBRA_Q_CONV", "0.30"))
COBRA_TRITON = os.environ.get("COBRA_TRITON", "1") == "1"
COBRA_ROUNDS = int(os.environ.get("COBRA_ROUNDS", "1" if COBRA_TRITON else "5"))
COBRA_K_PROT = int(os.environ.get("COBRA_K_PROT", "3"))
COBRA_USE_CQ = os.environ.get("COBRA_USE_CQ", "0") == "1"
COBRA_SUB_P9TH = int(os.environ.get("COBRA_SUB_P9TH", "0"))
COBRA_USE_SIGMOID = os.environ.get("COBRA_USE_SIGMOID", "0") == "1"
COBRA_LOCAL_GATE = os.environ.get("COBRA_LOCAL_GATE", "1") == "1"
COBRA_POST_DISPATCH = os.environ.get("COBRA_POST_DISPATCH", "0") == "1"
COBRA_MAX_BATCH = int(os.environ.get("COBRA_MAX_BATCH", "256"))
COBRA_NUM_LAYERS = int(os.environ.get("COBRA_NUM_LAYERS", "40"))
COBRA_NUM_GPUS = int(os.environ.get("COBRA_NUM_GPUS", "4"))
COBRA_NUM_EXPERTS = int(os.environ.get("COBRA_NUM_EXPERTS", "256"))
COBRA_TOP_K = int(os.environ.get("COBRA_TOP_K", "8"))
COBRA_BLOCK_M = int(os.environ.get("COBRA_BLOCK_M", "32"))
COBRA_SLACK = float(os.environ.get("COBRA_SLACK", "1.5"))
COBRA_OEA_K = int(os.environ.get("COBRA_OEA_K", "3"))
COBRA_LOG_STATS = os.environ.get("COBRA_LOG_STATS", "0") == "1"
COBRA_TRACE_PATH = os.environ.get("COBRA_TRACE_PATH", "").strip()
COBRA_TRACE_MIN_B = int(os.environ.get("COBRA_TRACE_MIN_B", "2"))
COBRA_TRACE_MAX_STEPS = int(os.environ.get("COBRA_TRACE_MAX_STEPS", "400"))
_TRACE_BUFFER: list[dict] = []
_TRACE_SAVED: bool = False

CFG = CobraConfig(
    num_gpus=COBRA_NUM_GPUS,
    num_experts=COBRA_NUM_EXPERTS,
    top_k=COBRA_TOP_K,
    block_m=COBRA_BLOCK_M,
    us_per_active_expert=3.0,
    us_per_extra_bucket=0.0,
    quota_single_switch=COBRA_TAU,
    init_conv_cost_quota=COBRA_Q_CONV,
    num_layers=COBRA_NUM_LAYERS,
    conv_slack_factor=COBRA_SLACK,
)

# Per-process worker state (1 process per DP/EP rank in vLLM `mp` backend)
_REGISTERED_LAYER_IDS: list[int] = []
_BANNER_PRINTED: bool = False
_PATH_LOGGED: bool = False
_POST_DISP_LOGGED: bool = False
_STASHED_LOGITS: torch.Tensor | None = None
_STASHED_GATE_W: torch.Tensor | None = None
_STASHED_ROUTER: object = None
_STASHED_IS_L0: bool = False
_CQ_BUFFERS: dict[torch.device, torch.Tensor] = {}
_STEP_COUNTER: int = 0


def is_layer0(layer: object) -> bool:
    """Detect Layer 0 cleanly (used to reset per-token cumulative conv_cost_quota)."""
    global _BANNER_PRINTED
    cached = getattr(layer, "_cobra_is_layer0", None)
    if cached is not None:
        return bool(cached)

    layer_tag = f"{getattr(layer, 'prefix', '')}.{getattr(layer, 'layer_name', '')}"
    if ".layers.0." in layer_tag:
        flag = True
    elif ".layers." in layer_tag:
        flag = False
    else:
        lid = id(layer)
        if lid not in _REGISTERED_LAYER_IDS:
            _REGISTERED_LAYER_IDS.append(lid)
        flag = _REGISTERED_LAYER_IDS.index(lid) == 0

    try:
        setattr(layer, "_cobra_is_layer0", flag)
    except Exception:
        pass

    if flag and not _BANNER_PRINTED and COBRA_MODE != "off":
        _BANNER_PRINTED = True
        print(
            f"[COBRA-vLLM pid={os.getpid()}] Enabled mode={COBRA_MODE} | "
            f"k_prot={COBRA_K_PROT} | tau={COBRA_TAU} | use_cq={int(COBRA_USE_CQ)} | "
            f"q_conv={COBRA_Q_CONV} | local_gate={int(COBRA_LOCAL_GATE)} | "
            f"post_dispatch={int(COBRA_POST_DISPATCH)} | max_batch={COBRA_MAX_BATCH} | "
            f"gpus={COBRA_NUM_GPUS} | experts={COBRA_NUM_EXPERTS} | oea_k={COBRA_OEA_K}",
            flush=True,
        )
    return flag


def _extract_gate_weight(gate: object) -> torch.Tensor | None:
    if gate is None:
        return None
    w = getattr(gate, "weight", None)
    b = getattr(gate, "bias", None)
    if isinstance(w, torch.Tensor) and b is None:
        return w
    return None


def stash_local_router_logits(
    layer: object,
    router_logits: torch.Tensor,
    gate: object = None,
    router: object = None,
) -> None:
    """Stash local router_logits, replicated gate.weight, and router before `prepare`."""
    global _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_ROUTER, _STASHED_IS_L0
    if COBRA_MODE == "off":
        return
    if router_logits.is_cuda and not torch.cuda.is_current_stream_capturing():
        if router_logits.device not in _CQ_BUFFERS:
            _get_cq_buffer(router_logits.device, COBRA_MAX_BATCH)
            if COBRA_TRITON:
                preallocate_triton_workspace(
                    router_logits.device,
                    COBRA_MAX_BATCH,
                    max(COBRA_NUM_EXPERTS, int(router_logits.shape[1])),
                )
    _STASHED_LOGITS = router_logits
    _STASHED_GATE_W = (
        _extract_gate_weight(gate)
        if COBRA_LOCAL_GATE
        else None
    )
    _STASHED_ROUTER = router
    _STASHED_IS_L0 = is_layer0(layer)


def pop_local_router_logits() -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Pop stashed (router_logits, gate_weight, is_layer0) inside `prepare`."""
    global _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_ROUTER, _STASHED_IS_L0
    rl, gw, l0 = _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_IS_L0
    _STASHED_LOGITS = None
    _STASHED_GATE_W = None
    _STASHED_ROUTER = None
    _STASHED_IS_L0 = False
    return rl, gw, l0


def pop_post_dispatch_state() -> tuple[torch.Tensor | None, torch.Tensor | None, object, bool]:
    """Pop stashed (router_logits, gate_weight, router, is_layer0) inside `prepare`."""
    global _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_ROUTER, _STASHED_IS_L0
    rl, gw, rt, l0 = _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_ROUTER, _STASHED_IS_L0
    _STASHED_LOGITS = None
    _STASHED_GATE_W = None
    _STASHED_ROUTER = None
    _STASHED_IS_L0 = False
    return rl, gw, rt, l0


def can_post_dispatch_skip(hidden_states: torch.Tensor, gate: object, router: object) -> bool:
    """True iff Post-Dispatch Fused Routing can safely skip pre-dispatch select_experts + 2x NCCL all_gather."""
    if not COBRA_POST_DISPATCH or COBRA_MODE == "off":
        return False
    gw = _extract_gate_weight(gate)
    if gw is None or router is None:
        return False
    return (
        hidden_states.is_cuda
        and hidden_states.dtype == gw.dtype
        and hidden_states.shape[-1] == gw.shape[-1]
    )


def get_dummy_topk(device: torch.device, num_tokens: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-compute contiguous views passed past pre-dispatch so quant_method.apply sees valid shapes."""
    ws = preallocate_triton_workspace(device, COBRA_MAX_BATCH, COBRA_NUM_EXPERTS)
    needed = num_tokens * top_k
    if needed <= ws["dummy_ids"].numel():
        return (
            ws["dummy_w"].view(-1)[:needed].view(num_tokens, top_k),
            ws["dummy_ids"].view(-1)[:needed].view(num_tokens, top_k),
        )
    return (
        torch.empty((num_tokens, top_k), dtype=torch.float32, device=device),
        torch.empty((num_tokens, top_k), dtype=torch.int32, device=device),
    )


def log_dispatch_path(used_local_gate: bool, post_dispatch: bool = False) -> None:
    global _PATH_LOGGED, _POST_DISP_LOGGED
    if COBRA_MODE == "off":
        return
    if post_dispatch:
        if not _POST_DISP_LOGGED:
            _POST_DISP_LOGGED = True
            print(
                f"[COBRA-vLLM pid={os.getpid()}] Logits dispatch path: "
                "POST-DISPATCH FUSED (1x all_gatherv(a1q) ONLY + local gate + Fused Top-K & COBRA!)",
                flush=True,
            )
        return
    if not _PATH_LOGGED:
        _PATH_LOGGED = True
        path = "ZERO-NCCL local F.linear(a1q, gate.weight)" if used_local_gate else "all_gatherv extra_tensors"
        print(f"[COBRA-vLLM pid={os.getpid()}] Logits dispatch path: {path}", flush=True)


def clear_stash() -> None:
    """Safety cleanup after `quant_method.apply` in case `prepare` was skipped."""
    global _STASHED_LOGITS, _STASHED_GATE_W, _STASHED_ROUTER, _STASHED_IS_L0
    _STASHED_LOGITS = None
    _STASHED_GATE_W = None
    _STASHED_ROUTER = None
    _STASHED_IS_L0 = False


def _get_cq_buffer(device: torch.device, min_size: int) -> torch.Tensor:
    """Fixed-address GPU buffer so CUDA Graph capture/replay sees a constant pointer."""
    buf = _CQ_BUFFERS.get(device)
    cap = max(1024, COBRA_MAX_BATCH * 4, min_size)
    if buf is None or buf.numel() < cap:
        buf = torch.full(
            (cap,), CFG.init_conv_cost_quota, dtype=torch.float32, device=device
        )
        _CQ_BUFFERS[device] = buf
    return buf


def reroute_global(
    global_router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply deterministic COBRA-GPU or OEA on globally gathered [B, E] router_logits.
    Every EP rank receives the same global logits via `all_gatherv` and executes
    the exact same deterministic GPU kernels, producing bit-identical `topk_ids`.
    100% CUDA-Graph safe (zero host sync on hot path).
    """
    global _STEP_COUNTER, _TRACE_SAVED
    B = topk_ids.shape[0]
    if COBRA_TRACE_PATH and not _TRACE_SAVED and COBRA_TRACE_MIN_B <= B <= COBRA_MAX_BATCH:
        is_capturing = (
            torch.cuda.is_current_stream_capturing()
            if global_router_logits.is_cuda
            else False
        )
        dev_idx = getattr(global_router_logits.device, "index", 0)
        if not is_capturing and (dev_idx is None or dev_idx == 0):
            if len(_TRACE_BUFFER) < COBRA_TRACE_MAX_STEPS:
                _TRACE_BUFFER.append({
                    "B": int(B),
                    "layer0": bool(layer0),
                    "logits": global_router_logits.detach().to(torch.float16).cpu(),
                    "topk_ids": topk_ids.detach().to(torch.int16).cpu(),
                })
            if len(_TRACE_BUFFER) >= COBRA_TRACE_MAX_STEPS:
                _TRACE_SAVED = True
                try:
                    torch.save(_TRACE_BUFFER, COBRA_TRACE_PATH)
                    print(
                        f"[COBRA-TRACE] Saved {len(_TRACE_BUFFER)} real decode layer-steps to {COBRA_TRACE_PATH}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[COBRA-TRACE] Save failed: {exc}", flush=True)

    if COBRA_MODE in ("off", "noop") or B < 2 or B > COBRA_MAX_BATCH:
        return topk_weights, topk_ids

    orig_topk = topk_ids.to(torch.int64) if COBRA_LOG_STATS else None

    E = int(global_router_logits.shape[1])
    K = int(topk_ids.shape[1])
    if COBRA_MODE == "v3" and global_router_logits.is_cuda and E <= 512 and (E % CFG.num_gpus) == 0:
        cq_slice = None
        if COBRA_USE_CQ:
            cq_buf = _get_cq_buffer(global_router_logits.device, B)
            if layer0:
                cq_buf[:B].fill_(CFG.init_conv_cost_quota)
            cq_slice = cq_buf[:B]
        out_weights, out_ids = cobra_v3_select_experts_triton(
            global_router_logits,
            topk_weights,
            topk_ids,
            cq_slice,
            CFG,
            k_prot=COBRA_K_PROT,
            use_cq=COBRA_USE_CQ,
            sub_p9th=COBRA_SUB_P9TH,
            use_sigmoid=COBRA_USE_SIGMOID,
            max_cobra_batch=COBRA_MAX_BATCH,
            inplace=True,
        )
    elif COBRA_MODE == "oea":
        if COBRA_TRITON and global_router_logits.is_cuda and E <= 512 and (E % CFG.num_gpus) == 0:
            out_weights, out_ids = oea_select_experts_triton(
                global_router_logits,
                topk_weights,
                topk_ids,
                k_primary=COBRA_OEA_K,
                num_gpus=CFG.num_gpus,
                use_sigmoid=COBRA_USE_SIGMOID,
                max_cobra_batch=COBRA_MAX_BATCH,
                inplace=True,
            )
        else:
            probs = torch.softmax(global_router_logits.float(), dim=-1)
            orig_i64 = topk_ids.to(torch.int64)
            new_topk = oea_reroute_gpu(probs, orig_i64, k_primary=COBRA_OEA_K)
            w_new = probs.gather(1, new_topk.to(torch.int64))
            w_new = (w_new / w_new.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(
                topk_weights.dtype
            )
            row_changed = (new_topk != orig_i64).any(dim=1, keepdim=True)
            out_weights = torch.where(row_changed, w_new, topk_weights)
            out_ids = new_topk.to(topk_ids.dtype)
    elif (
        COBRA_TRITON
        and global_router_logits.is_cuda
        and CFG.num_experts == 256
        and CFG.num_gpus == 4
        and topk_ids.shape[1] == 8
    ):
        cq_buf = _get_cq_buffer(global_router_logits.device, B)
        if layer0:
            cq_buf[:B].fill_(CFG.init_conv_cost_quota)
        out_weights, out_ids = cobra_select_experts_triton(
            global_router_logits,
            topk_weights,
            topk_ids,
            cq_buf[:B],
            CFG,
            num_rounds=COBRA_ROUNDS,
            max_cobra_batch=COBRA_MAX_BATCH,
            inplace=True,
        )
    else:
        probs = torch.softmax(global_router_logits.float(), dim=-1)
        orig_i64 = topk_ids.to(torch.int64)
        cq_buf = _get_cq_buffer(probs.device, B)
        if layer0:
            cq_buf[:B].fill_(CFG.init_conv_cost_quota)
        new_topk, new_cq = cobra_reroute_gpu(
            probs,
            orig_i64,
            cq_buf[:B],
            CFG,
            num_rounds=COBRA_ROUNDS,
            max_cobra_batch=COBRA_MAX_BATCH,
        )
        cq_buf[:B].copy_(new_cq)
        w_new = probs.gather(1, new_topk.to(torch.int64))
        w_new = (w_new / w_new.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(
            topk_weights.dtype
        )
        row_changed = (new_topk != orig_i64).any(dim=1, keepdim=True)
        out_weights = torch.where(row_changed, w_new, topk_weights)
        out_ids = new_topk.to(topk_ids.dtype)

    if COBRA_LOG_STATS:
        is_capturing = (
            torch.cuda.is_current_stream_capturing()
            if global_router_logits.is_cuda
            else False
        )
        if not is_capturing and layer0 and orig_topk is not None:
            _STEP_COUNTER += 1
            if _STEP_COUNTER % 50 == 1:
                dummy_cq = torch.empty(
                    (B,), dtype=torch.float32, device=global_router_logits.device
                )
                st = compute_layer_stats_gpu(
                    orig_topk, out_ids.to(torch.int64), dummy_cq, dummy_cq, CFG
                )
                print(
                    f"[COBRA-vLLM stats pid={os.getpid()}] step={_STEP_COUNTER} B={B} | "
                    f"max_active: {st['init_max_active']}->{st['final_max_active']} | "
                    f"slots={st['slots_modified_in_layer']}",
                    flush=True,
                )

    return out_weights, out_ids


def reroute_post_dispatch(
    a1q: torch.Tensor,
    global_router_logits: torch.Tensor,
    router: object,
    layer0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Post-Dispatch Fused Top-K + COBRA/OEA directly on globally gathered `[B, E]` logits.
    - For decode (`2 <= B <= COBRA_MAX_BATCH`) in `v3`/`oea` mode: runs 3 fused Triton
      kernels (Top-K + Stats + Water-Filling + Remap) with ZERO separate `select_experts`!
    - For `B == 1`, prefill (`B > COBRA_MAX_BATCH`), or `noop` mode: delegates to
      `router.select_experts(hidden_states=a1q, router_logits=global_router_logits)`
      so prefill & `noop` stay 100% bit-identical to baseline while still skipping 2 NCCL all_gathers!
    """
    B = int(global_router_logits.shape[0])
    E = int(global_router_logits.shape[1])
    K = int(getattr(router, "top_k", COBRA_TOP_K))
    has_bias = getattr(router, "e_score_correction_bias", None) is not None

    if (
        COBRA_MODE in ("v3", "oea")
        and COBRA_TRITON
        and global_router_logits.is_cuda
        and 2 <= B <= COBRA_MAX_BATCH
        and E <= 512
        and (E % CFG.num_gpus) == 0
        and not has_bias
    ):
        renorm = bool(getattr(router, "renormalize", True))
        rsf = float(getattr(router, "routed_scaling_factor", 1.0) or 1.0)
        cq_slice = None
        if COBRA_MODE == "v3" and COBRA_USE_CQ:
            cq_buf = _get_cq_buffer(global_router_logits.device, B)
            if layer0:
                cq_buf[:B].fill_(CFG.init_conv_cost_quota)
            cq_slice = cq_buf[:B]
        return cobra_v3_fused_select_experts_triton(
            global_router_logits,
            cq_slice,
            CFG,
            top_k=K,
            k_prot=COBRA_OEA_K if COBRA_MODE == "oea" else COBRA_K_PROT,
            use_cq=COBRA_USE_CQ,
            sub_p9th=COBRA_SUB_P9TH,
            use_sigmoid=COBRA_USE_SIGMOID,
            renormalize=renorm,
            routed_scaling_factor=rsf,
            mode_oea=(COBRA_MODE == "oea"),
            max_cobra_batch=COBRA_MAX_BATCH,
        )

    # Exact fallback for prefill (B > COBRA_MAX_BATCH), B == 1, custom biased routers, or `noop`
    topk_weights, topk_ids = router.select_experts(
        hidden_states=a1q,
        router_logits=global_router_logits,
    )
    if COBRA_MODE in ("v3", "oea") and 2 <= B <= COBRA_MAX_BATCH:
        return reroute_global(global_router_logits, topk_weights, topk_ids, layer0)
    return topk_weights, topk_ids
