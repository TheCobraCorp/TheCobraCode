"""
Version-agnostic COBRA v3 runtime auto-patcher for vLLM (supports both vLLM 0.17.x and vLLM 0.35.x!).
Activated ONLY when `COBRA_AUTOPATCH=1` and `COBRA_MODE != off`.
Zero source-file text edits required — dynamically hooks:
  - Runner: `MoERunner.forward` (vLLM 0.35+) / `DefaultMoERunner.forward_impl` (vLLM 0.17) / `FusedMoE.forward_impl`
  - Modular DP/EP prepare: `MoEPrepareAndFinalizeNaiveDPEPModular.prepare`
  - Monolithic DP/EP prepare: `MoEPrepareAndFinalizeNaiveDPEPMonolithic.prepare_routed` and `.prepare` + `BaseRouter.select_experts`
"""

import os
import sys

# Avoid OSError from optional `torchcodec` (libnvcuvid/NVDEC absent on H100 compute nodes)
# when running text-only (`--language-model-only`) inference in vLLM nightly containers.
if os.environ.get("COBRA_DISABLE_TORCHCODEC", "0") == "1":
    sys.modules["torchcodec"] = None
    sys.modules["torchcodec.decoders"] = None


def _install_cobra_hooks() -> None:
    if os.environ.get("COBRA_AUTOPATCH", "0") != "1":
        return
    if os.environ.get("COBRA_MODE", "off").strip().lower() == "off":
        return

    import torch
    import torch.nn.functional as F
    import cobra_vllm_runtime as _cobra_rt

    # Track global router_logits stashed by Monolithic.prepare OR AgRs.dispatch_router_logits
    # so BaseRouter.select_experts can run COBRA (or Fused Top-K + COBRA!) directly post-dispatch.
    _mono_state: dict[str, object] = {"global_rl": None, "is_l0": False, "fused_ready": False}

    def _gather_global_rl(a1q, rl, gw, a1_rows: int, B_global: int):
        if (
            gw is not None
            and a1q is not None
            and a1q.dtype == gw.dtype
            and a1q.shape[-1] == gw.shape[-1]
        ):
            _cobra_rt.log_dispatch_path(True)
            return F.linear(a1q, gw)
        if rl is not None and rl.shape[0] == a1_rows:
            _cobra_rt.log_dispatch_path(False)
            from vllm.distributed import get_ep_group

            ep = get_ep_group()
            rl_bf16 = rl.to(torch.bfloat16).contiguous()
            if a1_rows * ep.world_size == B_global:
                out = ep.all_gather(rl_bf16, dim=0)
            else:
                sizes = None
                try:
                    from vllm.forward_context import get_forward_context

                    dp_meta = get_forward_context().dp_metadata
                    if dp_meta is not None:
                        sizes = dp_meta.num_tokens_across_dp_cpu.tolist()
                except Exception:
                    sizes = None
                out = ep.all_gatherv(rl_bf16, dim=0, sizes=sizes)
            if out.shape[0] == B_global:
                return out
        return None

    def _extract_gate(obj, layer=None):
        for target in (obj, layer):
            if target is None:
                continue
            for attr in ("gate", "router", "_cobra_parent_gate"):
                cand = getattr(target, attr, None)
                if cand is not None:
                    if getattr(cand, "weight", None) is not None:
                        return cand
                    inner = getattr(cand, "gate", None)
                    if inner is not None and getattr(inner, "weight", None) is not None:
                        return inner
        return None

    # 0. Attach parent `.gate` onto `self.experts` for MoE blocks where gate lives outside FusedMoE
    for _mod_path, _cls_name in [
        ("vllm.model_executor.models.qwen3_next", "Qwen3NextSparseMoeBlock"),
        ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeSparseMoeBlock"),
        ("vllm.model_executor.models.deepseek_v2", "DeepseekV2MoE"),
        ("vllm.model_executor.models.mixtral", "MixtralSparseMoeBlock"),
    ]:
        try:
            import importlib
            _m = importlib.import_module(_mod_path)
            _c = getattr(_m, _cls_name, None)
            if _c is not None and not getattr(_c, "_cobra_gate_linked", False):
                _orig_init = _c.__init__

                def _make_init(orig_i):
                    def _wrapped_init(self, *args, **kwargs):
                        orig_i(self, *args, **kwargs)
                        _g = getattr(self, "gate", None)
                        _ex = getattr(self, "experts", None)
                        if _g is not None and _ex is not None:
                            try:
                                _ex._cobra_parent_gate = _g
                            except Exception:
                                pass
                    return _wrapped_init

                _c.__init__ = _make_init(_orig_init)
                _c._cobra_gate_linked = True
        except Exception:
            pass

    # 1. Hook MoE runner to stash (layer, router_logits, gate, router) before `prepare`
    runner_patched = []

    # 1a. vLLM 0.17.x: DefaultMoERunner.forward_impl (receives `layer` explicitly!)
    try:
        from vllm.model_executor.layers.fused_moe.runner.default_moe_runner import (
            DefaultMoERunner,
        )

        if not getattr(DefaultMoERunner, "_cobra_patched", False):
            _orig_fwd = DefaultMoERunner.forward_impl

            def _cobra_fwd(self, layer, hidden_states, router_logits, *args, **kwargs):
                gate = _extract_gate(self, layer)
                router = getattr(self, "router", None) or getattr(layer, "router", None)
                _cobra_rt.stash_local_router_logits(layer, router_logits, gate, router)
                try:
                    return _orig_fwd(self, layer, hidden_states, router_logits, *args, **kwargs)
                finally:
                    _cobra_rt.clear_stash()
                    _mono_state["global_rl"] = None
                    _mono_state["fused_ready"] = False

            DefaultMoERunner.forward_impl = _cobra_fwd
            if hasattr(DefaultMoERunner, "forward_impl_chunked"):
                _orig_fwd_c = DefaultMoERunner.forward_impl_chunked

                def _cobra_fwd_c(self, layer, hidden_states, router_logits, *args, **kwargs):
                    gate = _extract_gate(self, layer)
                    router = getattr(self, "router", None) or getattr(layer, "router", None)
                    _cobra_rt.stash_local_router_logits(layer, router_logits, gate, router)
                    try:
                        return _orig_fwd_c(self, layer, hidden_states, router_logits, *args, **kwargs)
                    finally:
                        _cobra_rt.clear_stash()

                DefaultMoERunner.forward_impl_chunked = _cobra_fwd_c
            DefaultMoERunner._cobra_patched = True
            runner_patched.append("DefaultMoERunner.forward_impl")
    except Exception:
        pass

    # 1b. vLLM 0.32/0.35+: MoERunner.forward (only if DefaultMoERunner wasn't present)
    if not runner_patched:
        try:
            from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

            if not getattr(MoERunner, "_cobra_patched", False):
                _orig_mrf = MoERunner.forward

                def _cobra_mrf(self, *args, **kwargs):
                    rl = kwargs.get("router_logits", None)
                    if rl is None:
                        tensors = [a for a in args if isinstance(a, torch.Tensor) and a.ndim == 2]
                        if len(tensors) >= 2:
                            rl = tensors[1]
                    layer = kwargs.get("layer", None)
                    if layer is None and args and not isinstance(args[0], torch.Tensor):
                        layer = args[0]
                    if layer is None:
                        layer = getattr(self, "layer", self)
                    gate = _extract_gate(self, layer)
                    router = getattr(self, "router", None) or getattr(layer, "router", None)
                    if rl is not None:
                        _cobra_rt.stash_local_router_logits(layer, rl, gate, router)
                    try:
                        return _orig_mrf(self, *args, **kwargs)
                    finally:
                        _cobra_rt.clear_stash()
                        _mono_state["global_rl"] = None

                MoERunner.forward = _cobra_mrf
                MoERunner._cobra_patched = True
                runner_patched.append("MoERunner.forward")
        except Exception:
            pass

    # 1c. Fallback: FusedMoE.forward_impl
    try:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE

        if not getattr(FusedMoE, "_cobra_patched", False):
            _orig_fm = FusedMoE.forward_impl

            def _cobra_fm(self, hidden_states, router_logits, *args, **kwargs):
                gate = _extract_gate(self)
                router = getattr(self, "router", None)
                if isinstance(router_logits, torch.Tensor):
                    _cobra_rt.stash_local_router_logits(self, router_logits, gate, router)
                try:
                    return _orig_fm(self, hidden_states, router_logits, *args, **kwargs)
                finally:
                    _cobra_rt.clear_stash()
                    _mono_state["global_rl"] = None

            FusedMoE.forward_impl = _cobra_fm
            FusedMoE._cobra_patched = True
            runner_patched.append("FusedMoE.forward_impl")
    except Exception:
        pass

    # 2. Hook NaiveDPEP Modular & Monolithic prepare()
    prep_patched = []
    try:
        from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep

        # 2a. Modular.prepare -> (a1q, a1q_scale, meta, g_topk_ids, g_topk_weights)
        mod_cls = getattr(naive_dp_ep, "MoEPrepareAndFinalizeNaiveDPEPModular", None)
        if mod_cls is not None and not getattr(mod_cls, "_cobra_patched", False):
            _orig_prep = mod_cls.prepare
            from vllm.distributed import get_dp_group as _get_dp_group, get_ep_group as _get_ep_group
            from vllm.forward_context import get_forward_context as _get_fwd_ctx
            _quant_setup = getattr(naive_dp_ep, "_quantize_and_setup_dispatch", None)
            _unwrap_scale = getattr(naive_dp_ep, "_unwrap_scale_and_prepare_for_moe", None)

            def _cobra_prep(
                self,
                a1,
                topk_weights,
                topk_ids,
                num_experts,
                expert_map,
                apply_router_weight_on_input,
                quant_config,
                defer_input_quant=False,
            ):
                rl, gw, router, l0 = _cobra_rt.pop_post_dispatch_state()
                # Fast Post-Dispatch Fused path: gated on GLOBAL `sum(sizes)` (identical on all DP ranks!)
                # so all GPUs always enter the exact same NCCL collective path (never triggers on 8192-tok
                # profile pass or mixed prefill chunks!).
                dp_meta = _get_fwd_ctx().dp_metadata
                sizes = dp_meta.get_chunk_sizes_across_dp_rank() if dp_meta is not None else None
                if (
                    _cobra_rt.COBRA_POST_DISPATCH
                    and sizes is not None
                    and 2 <= sum(sizes) <= _cobra_rt.COBRA_MAX_BATCH
                    and not apply_router_weight_on_input
                    and gw is not None
                    and router is not None
                    and _quant_setup is not None
                    and a1.dtype == gw.dtype
                    and a1.shape[-1] == gw.shape[-1]
                ):
                    a1q, scales = _quant_setup(a1, quant_config, defer_input_quant)
                    if a1q.dtype == gw.dtype and a1q.shape[-1] == gw.shape[-1]:
                        _cobra_rt.log_dispatch_path(True, post_dispatch=True)
                        dist_grp = _get_ep_group() if getattr(self, "is_sequence_parallel", False) else _get_dp_group()
                        a1q_c = a1q.contiguous()
                        if scales is None:
                            a1q = dist_grp.all_gatherv(a1q_c, dim=0, sizes=sizes)
                            a1q_scale = None
                        else:
                            gathered = dist_grp.all_gatherv([a1q_c] + list(scales), dim=0, sizes=sizes)
                            a1q = gathered[0]
                            a1q_scale = _unwrap_scale(gathered[1:], quant_config)
                        global_rl = F.linear(a1q, gw)
                        new_w, new_ids = _cobra_rt.reroute_post_dispatch(a1q, global_rl, router, l0)
                        return a1q, a1q_scale, None, new_ids, new_w

                res = _orig_prep(
                    self,
                    a1,
                    topk_weights,
                    topk_ids,
                    num_experts,
                    expert_map,
                    apply_router_weight_on_input,
                    quant_config,
                    defer_input_quant,
                )
                if not isinstance(res, tuple) or len(res) < 5:
                    return res
                res_list = list(res)
                a1q = res_list[0]
                t3, t4 = res_list[3], res_list[4]
                if not (isinstance(t3, torch.Tensor) and isinstance(t4, torch.Tensor)):
                    return res
                # Order-safe detection of (ids, weights) vs (weights, ids)
                if t3.is_floating_point() and not t4.is_floating_point():
                    w_idx, id_idx = 3, 4
                else:
                    id_idx, w_idx = 3, 4
                g_ids, g_w = res_list[id_idx], res_list[w_idx]
                B = int(g_ids.shape[0])
                if 2 <= B <= _cobra_rt.COBRA_MAX_BATCH:
                    global_rl = _gather_global_rl(a1q, rl, gw, int(a1.shape[0]), B)
                    if global_rl is not None and int(global_rl.shape[0]) == B:
                        new_w, new_ids = _cobra_rt.reroute_global(global_rl, g_w, g_ids, l0)
                        res_list[w_idx] = new_w
                        res_list[id_idx] = new_ids
                return tuple(res_list)

            mod_cls.prepare = _cobra_prep
            mod_cls._cobra_patched = True
            prep_patched.append("Modular.prepare")

        # 2b. Monolithic.prepare_routed -> (a1q, a1q_scale, g_topk_weights, g_topk_ids)
        mono_cls = getattr(naive_dp_ep, "MoEPrepareAndFinalizeNaiveDPEPMonolithic", None)
        if mono_cls is not None and not getattr(mono_cls, "_cobra_patched", False):
            if hasattr(mono_cls, "prepare_routed"):
                _orig_pr = mono_cls.prepare_routed

                def _cobra_pr(self, a1, topk_weights, topk_ids, *args, **kwargs):
                    rl, gw, l0 = _cobra_rt.pop_local_router_logits()
                    res = _orig_pr(self, a1, topk_weights, topk_ids, *args, **kwargs)
                    if not isinstance(res, tuple) or len(res) < 4:
                        return res
                    res_list = list(res)
                    a1q, t2, t3 = res_list[0], res_list[2], res_list[3]
                    if t2.is_floating_point() and not t3.is_floating_point():
                        w_idx, id_idx = 2, 3
                    else:
                        id_idx, w_idx = 2, 3
                    g_ids, g_w = res_list[id_idx], res_list[w_idx]
                    B = int(g_ids.shape[0])
                    if 2 <= B <= _cobra_rt.COBRA_MAX_BATCH:
                        global_rl = _gather_global_rl(a1q, rl, gw, int(a1.shape[0]), B)
                        if global_rl is not None and int(global_rl.shape[0]) == B:
                            new_w, new_ids = _cobra_rt.reroute_global(global_rl, g_w, g_ids, l0)
                            res_list[w_idx] = new_w
                            res_list[id_idx] = new_ids
                    return tuple(res_list)

                mono_cls.prepare_routed = _cobra_pr
                prep_patched.append("Monolithic.prepare_routed")

            # 2c. Monolithic.prepare -> (a1q, a1q_scale, global_router_logits)
            # Stashes already-gathered global_router_logits so BaseRouter.select_experts runs COBRA!
            if hasattr(mono_cls, "prepare"):
                _orig_mp = mono_cls.prepare

                def _cobra_mp(self, a1, router_logits, *args, **kwargs):
                    _, _, l0 = _cobra_rt.pop_local_router_logits()
                    res = _orig_mp(self, a1, router_logits, *args, **kwargs)
                    if isinstance(res, tuple) and len(res) >= 3 and isinstance(res[2], torch.Tensor):
                        _mono_state["global_rl"] = res[2]
                        _mono_state["is_l0"] = l0
                    return res

                mono_cls.prepare = _cobra_mp
                prep_patched.append("Monolithic.prepare")

            mono_cls._cobra_patched = True
    except Exception as e:
        print(f"[COBRA-AUTOPATCH] naive_dp_ep hook failed: {e}", flush=True)

    # 2d. Hook AgRsAll2AllManager.dispatch_router_logits (used by A100 `do_naive_dispatch_combine=True`):
    #     - Old path (`post_dispatch=0`): gathers `[hidden_states, router_logits]` normally and marks
    #       `_mono_state["global_rl"]` so `BaseRouter.select_experts` applies COBRA afterwards.
    #     - Chantier 1 (`post_dispatch=1`): gathers ONLY `hidden_states` (eliminates the 2nd NCCL
    #       all_gatherv for `router_logits`!), computes `F.linear(hidden_states, gate.weight)` locally,
    #       and marks `_mono_state["fused_ready"] = True` so `BaseRouter.select_experts` runs our
    #       3-kernel Fused Top-K + COBRA directly (skipping vLLM's `select_experts`!).
    try:
        from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
        from vllm.distributed import get_dp_group as _agrs_dp, get_ep_group as _agrs_ep
        from vllm.forward_context import get_forward_context as _agrs_gfc

        if not getattr(AgRsAll2AllManager, "_cobra_patched", False) and hasattr(
            AgRsAll2AllManager, "dispatch_router_logits"
        ):
            _orig_drl = AgRsAll2AllManager.dispatch_router_logits

            def _cobra_drl(
                self,
                hidden_states,
                router_logits,
                is_sequence_parallel=False,
                extra_tensors=None,
            ):
                _, gw, _, l0 = _cobra_rt.pop_post_dispatch_state()
                dp_meta = _agrs_gfc().dp_metadata
                sizes = dp_meta.get_chunk_sizes_across_dp_rank() if dp_meta is not None else None
                if (
                    _cobra_rt.COBRA_POST_DISPATCH
                    and extra_tensors is None
                    and sizes is not None
                    and 2 <= sum(sizes) <= _cobra_rt.COBRA_MAX_BATCH
                    and gw is not None
                    and hidden_states.dtype == gw.dtype
                    and hidden_states.shape[-1] == gw.shape[-1]
                ):
                    _cobra_rt.log_dispatch_path(True, post_dispatch=True)
                    dist_grp = _agrs_ep() if is_sequence_parallel else _agrs_dp()
                    g_hs = dist_grp.all_gatherv(hidden_states.contiguous(), dim=0, sizes=sizes)
                    g_rl = F.linear(g_hs, gw)
                    _mono_state["global_rl"] = g_rl
                    _mono_state["is_l0"] = l0
                    _mono_state["fused_ready"] = True
                    return g_hs, g_rl

                out = _orig_drl(
                    self, hidden_states, router_logits, is_sequence_parallel, extra_tensors
                )
                g_rl = out[1] if isinstance(out, tuple) and len(out) >= 2 else None
                if isinstance(g_rl, torch.Tensor):
                    _cobra_rt.log_dispatch_path(False, post_dispatch=False)
                    _mono_state["global_rl"] = g_rl
                    _mono_state["is_l0"] = l0
                    _mono_state["fused_ready"] = False
                return out

            AgRsAll2AllManager.dispatch_router_logits = _cobra_drl
            AgRsAll2AllManager._cobra_patched = True
            prep_patched.append("AgRs.dispatch_router_logits")
    except Exception as e:
        print(f"[COBRA-AUTOPATCH] AgRs hook failed: {e}", flush=True)

    # 3. Hook BaseRouter._select_experts (vLLM 0.32+) and BaseRouter.select_experts:
    #    - In Modular DP/EP (e.g. MiMo-V2.6 MXFP4), `_select_experts` runs right BEFORE
    #      `Modular.prepare()`, so we stash `(self, router_logits, gate)` here!
    #    - In Monolithic DP/EP, `Monolithic.prepare()` already gathered `global_rl`, so we
    #      run COBRA directly on the returned `(w, ids)` with zero extra NCCL!
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

        if not getattr(BaseRouter, "_cobra_patched", False):
            for _mname in ("_select_experts", "select_experts"):
                if not hasattr(BaseRouter, _mname):
                    continue
                _orig_fn = getattr(BaseRouter, _mname)

                def _make_router_hook(orig_fn):
                    def _cobra_se(self, hidden_states, router_logits, *args, **kwargs):
                        # Post-Dispatch Fused fast skip: gated on GLOBAL `sum(sizes)` (identical across all
                        # DP ranks!) so never fires on 8192-tok profile pass or mixed prefill steps!
                        if (
                            _cobra_rt.COBRA_POST_DISPATCH
                            and _cobra_rt._STASHED_GATE_W is not None
                            and isinstance(hidden_states, torch.Tensor)
                            and hidden_states.is_cuda
                            and hidden_states.dtype == _cobra_rt._STASHED_GATE_W.dtype
                            and hidden_states.shape[-1] == _cobra_rt._STASHED_GATE_W.shape[-1]
                        ):
                            from vllm.forward_context import get_forward_context as _gfc
                            _dpm = _gfc().dp_metadata
                            _sz = _dpm.get_chunk_sizes_across_dp_rank() if _dpm is not None else None
                            if _sz is not None and 2 <= sum(_sz) <= _cobra_rt.COBRA_MAX_BATCH:
                                _cobra_rt._STASHED_ROUTER = self
                                return _cobra_rt.get_dummy_topk(
                                    hidden_states.device,
                                    int(hidden_states.shape[0]),
                                    int(getattr(self, "top_k", _cobra_rt.COBRA_TOP_K)),
                                )

                        g_rl = _mono_state["global_rl"]
                        is_mono_global = (
                            g_rl is not None
                            and isinstance(router_logits, torch.Tensor)
                            and router_logits.data_ptr() == g_rl.data_ptr()
                        )
                        if is_mono_global and _mono_state.get("fused_ready", False):
                            l0 = bool(_mono_state["is_l0"])
                            _mono_state["global_rl"] = None
                            _mono_state["fused_ready"] = False
                            B = int(router_logits.shape[0])
                            if _cobra_rt.COBRA_MODE in ("v3", "oea") and 2 <= B <= _cobra_rt.COBRA_MAX_BATCH:
                                return _cobra_rt.reroute_post_dispatch(hidden_states, router_logits, self, l0)
                            # `noop` post-dispatch mode: run standard select_experts on the locally computed logits!
                            return orig_fn(self, hidden_states, router_logits, *args, **kwargs)

                        if not is_mono_global and isinstance(router_logits, torch.Tensor):
                            gate = _extract_gate(self)
                            _cobra_rt.stash_local_router_logits(self, router_logits, gate, self)

                        out = orig_fn(self, hidden_states, router_logits, *args, **kwargs)

                        if is_mono_global and isinstance(out, tuple) and len(out) >= 2:
                            l0 = bool(_mono_state["is_l0"])
                            _mono_state["global_rl"] = None
                            w, ids = out[0], out[1]
                            if w.is_floating_point() and not ids.is_floating_point():
                                B = int(ids.shape[0])
                                if 2 <= B <= _cobra_rt.COBRA_MAX_BATCH:
                                    new_w, new_ids = _cobra_rt.reroute_global(router_logits, w, ids, l0)
                                    return (new_w, new_ids, *out[2:])
                        return out

                    return _cobra_se

                setattr(BaseRouter, _mname, _make_router_hook(_orig_fn))
                prep_patched.append(f"BaseRouter.{_mname}")

            BaseRouter._cobra_patched = True
    except Exception as e:
        print(f"[COBRA-AUTOPATCH] BaseRouter hook failed: {e}", flush=True)

    print(
        f"[COBRA-AUTOPATCH pid={os.getpid()}] Installed hooks: runner={runner_patched} prep={prep_patched}",
        flush=True,
    )


try:
    _install_cobra_hooks()
except Exception as _exc:
    print(f"[COBRA-AUTOPATCH] Init warning: {_exc}", flush=True)
