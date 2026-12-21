from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch


_EPS = 1e-6


@dataclass
class CobraConfig:
    # Architecture Modèle & Hardware (Qwen3.6-35B-A3B sur 4x H100)
    num_gpus: int = 4
    num_experts: int = 256          # 64 experts routés par GPU
    top_k: int = 8
    block_m: int = 32               # Taille de tuile M du kernel fused_moe H100 (BM=32)

    # Modèle de latence H100 calibré sur mesures réelles fused_moe (scrub_before_each, ep_global_grid) :
    #   T_hat(g) = alpha * active_experts(g) + beta * extra_buckets(g)
    #   - alpha ≈ 3.0 µs par expert actif (chargement poids BF16 6.29 MB depuis HBM)
    #   - beta  = 0.0 par défaut (simplifié : 100% élimination d'experts actifs HBM)
    us_per_active_expert: float = 3.0
    us_per_extra_bucket: float = 0.0

    # Tie-breaker négligeable devant ΔP : favorise un bucket M non plein (consolidation gratuite)
    free_slack_bonus: float = 1e-6

    # Hyperparamètres COBRA (2 réglages principaux + garde-fou layer auto-calculé)
    quota_single_switch: float = 0.02    # (1) Coût max par switch : P[orig] - P[new] <= tau
    init_conv_cost_quota: float = 0.15   # (2) Coût cumulé max par conversation sur tout le modèle
    num_layers: int = 40                 # Nombre de layers MoE du modèle (pour répartir le budget)
    conv_slack_factor: float = 1.5       # Slack individuel : q_conv ≈ s * (L * Q_layer / B)
    quota_layer_cost: Optional[float] = None  # Si None, calculé automatiquement : (B * q_conv) / (s * L)

    protect_top1: bool = False           # Optionnel : protéger le choix #1 (pour ablation)

    @property
    def experts_per_gpu(self) -> int:
        return self.num_experts // self.num_gpus

    def effective_layer_cost(self, batch_size: int) -> float:
        """Retourne Q_layer explicite ou dérivé automatiquement de (B, q_conv, L, slack)."""
        if self.quota_layer_cost is not None:
            return float(self.quota_layer_cost)
        return (batch_size * float(self.init_conv_cost_quota)) / (
            float(self.conv_slack_factor) * max(1, int(self.num_layers))
        )


def _compute_gpu_metrics(expert_counts: np.ndarray, cfg: CobraConfig):
    """
    Calcule par GPU :
      - gpu_active : nombre d'experts actifs (n_e > 0) -> poids HBM à charger
      - gpu_extra  : nombre de buckets M supplémentaires au-delà du 1er ((n_e - 1) // block_m)
      - gpu_us     : latence H100 estimée en µs : alpha * gpu_active + beta * gpu_extra
    """
    counts_2d = expert_counts.reshape(cfg.num_gpus, cfg.experts_per_gpu)
    active_mask = counts_2d > 0
    gpu_active = active_mask.sum(axis=1, dtype=np.int32)
    extra_per_exp = np.where(active_mask, (counts_2d - 1) // cfg.block_m, 0)
    gpu_extra = extra_per_exp.sum(axis=1, dtype=np.int32)
    gpu_us = (
        cfg.us_per_active_expert * gpu_active.astype(np.float64)
        + cfg.us_per_extra_bucket * gpu_extra.astype(np.float64)
    )
    return gpu_active, gpu_extra, gpu_us


def _build_hbm_dest_mask(
    sim_counts: np.ndarray,
    sim_gpu_us: np.ndarray,
    m_star: int,
    e_src: int,
    cur_max_us: float,
    m_star_added_us: float,
    expected_m_star_savings: float,
    cfg: CobraConfig,
):
    """
    Règle d'or HBM :
      - On ne route JAMAIS vers un expert inactif (n_e == 0), pour ne jamais déclencher
        un nouveau chargement de poids (+alpha µs) depuis la HBM.
      - On ne route que vers un expert déjà actif (n_e > 0, e_dst != e_src) tel que :
          * si g_dst != m_star : gpu_us[g_dst] + delta_dst < cur_max_us (pas de cascade)
          * si g_dst == m_star : consolidation sur un autre expert déjà actif de m_star
            autorisée tant que le gain net sur m_star reste strictement positif
            (permet d'éteindre un expert même quand tous les GPUs sont à égalité).
      - Tie-breaker : favorise un bucket M non plein (`has_free_slack`, coût 0 µs).
    """
    is_active = sim_counts > 0
    is_active[e_src] = False

    has_free_slack = is_active & ((sim_counts % cfg.block_m) != 0)
    delta_if_added = np.where(has_free_slack, 0.0, cfg.us_per_extra_bucket)

    gpu_us_per_exp = np.repeat(sim_gpu_us, cfg.experts_per_gpu)
    dest_allowed = is_active & ((gpu_us_per_exp + delta_if_added) < (cur_max_us - _EPS))

    # Autorise la consolidation vers un autre expert déjà actif de m_star si le bilan net est gagnant
    e_start = m_star * cfg.experts_per_gpu
    e_end = e_start + cfg.experts_per_gpu
    dest_allowed[e_start:e_end] = is_active[e_start:e_end] & (
        (m_star_added_us + delta_if_added[e_start:e_end]) < (expected_m_star_savings - _EPS)
    )

    dest_bonus = np.where(has_free_slack, cfg.free_slack_bonus, 0.0)
    return dest_allowed, dest_bonus


def _simulate_evacuation(
    e_src: int,
    k_evac: int,
    expected_m_star_savings: float,
    m_star: int,
    cur_max_us: float,
    best_score: float,
    best_savings: float,
    probs: np.ndarray,
    orig_topk: np.ndarray,
    curr_topk: np.ndarray,
    expert_counts: np.ndarray,
    expert_members: list,
    gpu_us: np.ndarray,
    conv_cost_quota: np.ndarray,
    rem_layer_cost: float,
    cfg: CobraConfig,
):
    """
    Simule l'évacuation de `k_evac` tokens hors de `e_src` (soit extinction totale k_evac=n_e,
    soit libération d'un bucket supplémentaire k_evac=((n_e-1) % block_m)+1).
    Utilise une recherche vectorisée sur tous les tokens de `e_src` + élagage branch-and-bound.
    Retourne (score, net_savings, plan) ou None si impossible / dominé.
    """
    members = expert_members[e_src]
    if cfg.protect_top1:
        movable = [(t, s) for (t, s) in members if s != 0]
        if len(movable) < k_evac:
            return None
    else:
        movable = list(members)

    if len(movable) < k_evac:
        return None

    # Pré-filtrage rapide vectorisé (borne inférieure exacte sur le coût de l'action)
    dest_allowed0, dest_bonus0 = _build_hbm_dest_mask(
        expert_counts, gpu_us, m_star, e_src, cur_max_us, 0.0, expected_m_star_savings, cfg
    )
    if not np.any(dest_allowed0):
        return None

    toks0 = np.fromiter((t for t, _ in movable), dtype=np.int64, count=len(movable))
    slots0 = np.fromiter((s for _, s in movable), dtype=np.int64, count=len(movable))
    p_mat0 = probs[toks0]  # [M, E]
    p_orig0 = probs[toks0, orig_topk[toks0, slots0]][:, None]
    p_curr0 = p_mat0[:, e_src : e_src + 1]
    inc_cost0 = p_curr0 - p_mat0
    max_inc0 = np.minimum(conv_cost_quota[toks0], rem_layer_cost)[:, None]

    valid0 = dest_allowed0[None, :] & ((p_orig0 - p_mat0) <= cfg.quota_single_switch) & (inc_cost0 <= max_inc0)
    valid0[np.arange(len(movable))[:, None], curr_topk[toks0]] = False

    min_per_tok = np.where(valid0, inc_cost0, np.inf).min(axis=1)
    if np.all(min_per_tok >= 0.0):
        if k_evac == len(movable):
            lb_cost = float(min_per_tok.sum())
        else:
            lb_cost = float(np.partition(min_per_tok, k_evac - 1)[:k_evac].sum())
        if not np.isfinite(lb_cost) or lb_cost > rem_layer_cost:
            return None
        if best_score >= 0.0 and lb_cost > best_score * expected_m_star_savings + 1e-12:
            return None

    # Simulation exacte pas-à-pas avec copy-on-write sur expert_members
    sim_topk = curr_topk.copy()
    sim_counts = expert_counts.copy()
    sim_gpu_us = gpu_us.copy()
    sim_cq = conv_cost_quota.copy()
    sim_rem_lc = rem_layer_cost
    cow_members = {}

    def get_mut_members(idx):
        if idx not in cow_members:
            cow_members[idx] = expert_members[idx].copy()
        return cow_members[idx]

    remaining = movable  # Liste locale des (tok_i, slot_s) encore éligibles dans e_src
    m_star_added_us = 0.0
    total_e_cost = 0.0

    for step in range(k_evac):
        if step == 0:
            dest_allowed, dest_bonus = dest_allowed0, dest_bonus0
        else:
            dest_allowed, dest_bonus = _build_hbm_dest_mask(
                sim_counts, sim_gpu_us, m_star, e_src, cur_max_us,
                m_star_added_us, expected_m_star_savings, cfg,
            )
            if not np.any(dest_allowed):
                return None

        m_len = len(remaining)
        toks = np.fromiter((t for t, _ in remaining), dtype=np.int64, count=m_len)
        slots = np.fromiter((s for _, s in remaining), dtype=np.int64, count=m_len)

        p_mat = probs[toks]  # [m_len, E]
        p_orig = probs[toks, orig_topk[toks, slots]][:, None]
        p_curr = p_mat[:, e_src : e_src + 1]
        inc_cost = p_curr - p_mat
        max_inc = np.minimum(sim_cq[toks], sim_rem_lc)[:, None]

        valid = dest_allowed[None, :] & ((p_orig - p_mat) <= cfg.quota_single_switch) & (inc_cost <= max_inc)
        valid[np.arange(m_len)[:, None], sim_topk[toks]] = False

        scores = np.where(valid, inc_cost - dest_bonus[None, :], np.inf)
        flat_best = int(np.argmin(scores))
        best_r, e_dst = divmod(flat_best, cfg.num_experts)
        if not np.isfinite(scores[best_r, e_dst]):
            return None

        cost_i = float(inc_cost[best_r, e_dst])
        if cost_i > sim_rem_lc:
            return None

        new_total_cost = total_e_cost + cost_i
        if cost_i >= 0.0 and best_score >= 0.0:
            if new_total_cost > best_score * expected_m_star_savings + 1e-12:
                return None

        tok_i, slot_s = remaining.pop(best_r)
        opened_extra = (sim_counts[e_dst] % cfg.block_m) == 0

        get_mut_members(e_src).remove((tok_i, slot_s))
        get_mut_members(e_dst).append((tok_i, slot_s))
        sim_counts[e_src] -= 1
        sim_counts[e_dst] += 1
        sim_topk[tok_i, slot_s] = e_dst
        sim_cq[tok_i] -= cost_i
        sim_rem_lc -= cost_i
        total_e_cost = new_total_cost

        if opened_extra and cfg.us_per_extra_bucket > 0.0:
            g_dst = e_dst // cfg.experts_per_gpu
            if g_dst == m_star:
                m_star_added_us += cfg.us_per_extra_bucket
                if m_star_added_us >= expected_m_star_savings - _EPS:
                    return None
            else:
                sim_gpu_us[g_dst] += cfg.us_per_extra_bucket

    net_savings = expected_m_star_savings - m_star_added_us
    if net_savings <= _EPS:
        return None

    score = total_e_cost / net_savings
    # Strictement meilleur ratio coût/µs (ou plus gros gain µs en cas d'égalité de score)
    if score > best_score + 1e-12:
        return None
    if abs(score - best_score) <= 1e-12 and net_savings <= best_savings:
        return None

    return score, net_savings, (sim_topk, sim_counts, cow_members, sim_cq, sim_rem_lc)


def cobra_reroute_layer(
    probs_tensor: torch.Tensor,
    topk_ids_tensor: torch.Tensor,
    conv_cost_quota_tensor: torch.Tensor,
    cfg: CobraConfig,
):
    """
    COBRA v2 (HBM-Aware Active-Expert Elimination) sur un layer MoE :
      - Minimise le makespan H100 estimé : max_g [ alpha * active_experts(g) + beta * extra_buckets(g) ]
      - Éteint prioritairement les petits experts (n_e -> 0) du GPU goulot m_star
      - Règle d'or HBM : ne route JAMAIS vers un expert inactif (n_e == 0)
      - Rollback automatique si une égalité multi-GPU au goulot ne peut être cassée dans le budget
    Retourne : (new_topk_ids, updated_conv_cost_quota, stats)
    """
    device = topk_ids_tensor.device
    probs = probs_tensor.detach().cpu().numpy().astype(np.float32)
    orig_topk = topk_ids_tensor.detach().cpu().numpy().astype(np.int64)
    curr_topk = orig_topk.copy()

    conv_cost_quota = conv_cost_quota_tensor.detach().cpu().numpy().astype(np.float32).copy()
    B, K = curr_topk.shape
    layer_cost_budget = cfg.effective_layer_cost(B)
    rem_layer_cost = layer_cost_budget

    expert_members = [[] for _ in range(cfg.num_experts)]
    expert_counts = np.zeros(cfg.num_experts, dtype=np.int32)
    for i in range(B):
        for s in range(K):
            e = int(curr_topk[i, s])
            expert_members[e].append((i, s))
            expert_counts[e] += 1

    init_gpu_active, init_gpu_extra, init_gpu_us = _compute_gpu_metrics(expert_counts, cfg)
    init_max_active = int(init_gpu_active.max())
    init_total_active = int(init_gpu_active.sum())
    init_max_us = float(init_gpu_us.max())

    # Boucle principale : réduit strictement le makespan max_g T_hat(g) étape par étape
    while rem_layer_cost > 0.0:
        _, _, gpu_us = _compute_gpu_metrics(expert_counts, cfg)
        cur_max_us = float(gpu_us.max())
        if cur_max_us <= _EPS:
            break

        # Checkpoint avant d'abaisser tous les GPUs actuellement au goulot (cur_max_us)
        ckpt_topk = curr_topk.copy()
        ckpt_counts = expert_counts.copy()
        ckpt_members = [lst.copy() for lst in expert_members]
        ckpt_cost_q = conv_cost_quota.copy()
        ckpt_layer_c = rem_layer_cost
        bottleneck_reduced = True

        while True:
            _, _, gpu_us = _compute_gpu_metrics(expert_counts, cfg)
            straggler_gpus = np.flatnonzero(gpu_us >= (cur_max_us - _EPS))
            if len(straggler_gpus) == 0:
                break  # Tous les GPUs sont désormais strictement sous cur_max_us

            m_star = int(straggler_gpus[0])
            e_start = m_star * cfg.experts_per_gpu
            e_end = e_start + cfg.experts_per_gpu

            # Trier les experts actifs de m_star par n_e croissant :
            # les experts à 1-2 tokens serrent immédiatement best_score pour le branch-and-bound
            local_counts = expert_counts[e_start:e_end]
            active_local = np.flatnonzero(local_counts > 0)
            sorted_experts = e_start + active_local[np.argsort(local_counts[active_local])]

            best_score = np.inf
            best_savings = -1.0
            best_plan = None

            for e_src in sorted_experts:
                e_src = int(e_src)
                n_e = int(expert_counts[e_src])
                extra_e = (n_e - 1) // cfg.block_m

                # Action A (Principale) : Éteindre complètement l'expert (n_e -> 0)
                exp_savings_ext = cfg.us_per_active_expert + cfg.us_per_extra_bucket * extra_e
                res = _simulate_evacuation(
                    e_src, n_e, exp_savings_ext, m_star, cur_max_us,
                    best_score, best_savings, probs, orig_topk, curr_topk,
                    expert_counts, expert_members, gpu_us, conv_cost_quota, rem_layer_cost, cfg,
                )
                if res is not None:
                    best_score, best_savings, best_plan = res

                # Action B (Secondaire) : Si n_e > block_m et beta > 0, libérer 1 bucket supplémentaire
                if extra_e > 0 and cfg.us_per_extra_bucket > 0.0:
                    k_shed = ((n_e - 1) % cfg.block_m) + 1
                    res_b = _simulate_evacuation(
                        e_src, k_shed, cfg.us_per_extra_bucket, m_star, cur_max_us,
                        best_score, best_savings, probs, orig_topk, curr_topk,
                        expert_counts, expert_members, gpu_us, conv_cost_quota, rem_layer_cost, cfg,
                    )
                    if res_b is not None:
                        best_score, best_savings, best_plan = res_b

            if best_plan is None:
                bottleneck_reduced = False
                break

            curr_topk, expert_counts, cow_winner, conv_cost_quota, rem_layer_cost = best_plan
            for idx, lst in cow_winner.items():
                expert_members[idx] = lst

        if not bottleneck_reduced:
            # Rollback : impossible de faire baisser tous les GPUs au goulot -> zéro PPL gaspillée
            curr_topk = ckpt_topk
            expert_counts = ckpt_counts
            expert_members = ckpt_members
            conv_cost_quota = ckpt_cost_q
            rem_layer_cost = ckpt_layer_c
            break

    final_gpu_active, final_gpu_extra, final_gpu_us = _compute_gpu_metrics(expert_counts, cfg)
    slots_changed = int((curr_topk != orig_topk).sum())

    stats = {
        "init_gpu_active": init_gpu_active.tolist(),
        "final_gpu_active": final_gpu_active.tolist(),
        "init_max_active": init_max_active,
        "final_max_active": int(final_gpu_active.max()),
        "init_total_active": init_total_active,
        "final_total_active": int(final_gpu_active.sum()),
        "experts_extinguished": int(init_total_active - int(final_gpu_active.sum())),
        "init_gpu_extra_buckets": init_gpu_extra.tolist(),
        "final_gpu_extra_buckets": final_gpu_extra.tolist(),
        "init_gpu_us": [round(float(x), 2) for x in init_gpu_us],
        "final_gpu_us": [round(float(x), 2) for x in final_gpu_us],
        "init_max_us": init_max_us,
        "final_max_us": float(final_gpu_us.max()),
        "slots_modified_in_layer": slots_changed,
        "layer_cost_spent": float(layer_cost_budget - rem_layer_cost),
        "layer_cost_budget": float(layer_cost_budget),
    }

    return (
        torch.as_tensor(curr_topk, dtype=topk_ids_tensor.dtype, device=device),
        torch.as_tensor(conv_cost_quota, dtype=conv_cost_quota_tensor.dtype, device=device),
        stats,
    )


# =====================================================================
# Test Rapide COBRA v2 (HBM-Aware Active-Expert Elimination / Batch 128)
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = CobraConfig(
        block_m=32,
        us_per_active_expert=3.0,
        us_per_extra_bucket=0.0,
        quota_single_switch=0.02,    # Coût max par switch
        init_conv_cost_quota=0.15,   # Coût cumulé max par conversation (sur 40 layers)
        num_layers=40,
        conv_slack_factor=1.5,       # Q_layer auto = (128 * 0.15) / (1.5 * 40) = 0.3200
    )

    logits = torch.randn(128, 256) * 0.8
    logits[:, :40] += 1.15
    probs = torch.softmax(logits, dim=-1)
    _, topk_ids = torch.topk(probs, k=cfg.top_k, dim=-1)

    conv_cost_quota = torch.full((128,), cfg.init_conv_cost_quota, dtype=torch.float32)

    new_topk, conv_cost_quota, stats = cobra_reroute_layer(probs, topk_ids, conv_cost_quota, cfg)

    gain_us_pct = 100.0 * (stats["init_max_us"] - stats["final_max_us"]) / stats["init_max_us"]
    print("=== Test COBRA v2 (HBM-Aware Active-Expert Elimination) ===")
    print(f"Budget layer auto : {stats['layer_cost_budget']:.4f} | Dépensé : {stats['layer_cost_spent']:.5f}")
    print(f"Experts actifs / GPU (Avant) : {stats['init_gpu_active']} (Max = {stats['init_max_active']}, Total = {stats['init_total_active']})")
    print(f"Experts actifs / GPU (Après) : {stats['final_gpu_active']} (Max = {stats['final_max_active']}, Total = {stats['final_total_active']})")
    print(f"Latence H100 estimée (Avant) : {stats['init_gpu_us']} µs (Max = {stats['init_max_us']:.1f} µs)")
    print(f"Latence H100 estimée (Après) : {stats['final_gpu_us']} µs (Max = {stats['final_max_us']:.1f} µs, -{gain_us_pct:.1f}%)")
    print(f"Slots modifiés : {stats['slots_modified_in_layer']}")
