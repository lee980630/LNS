# Copyright 2026

"""Headroom/Drift replay helpers for opt-in GRPO/GSPO replay."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import torch

from verl import DataProto


# [추가 의도] replay buffer에 저장할 full group 상태와 Headroom cache를 한 객체에 묶는다.
@dataclass
class QueryGroup:
    query_id: str
    data: DataProto
    success_prob: float
    insertion_step: int
    success_count: int = -1
    group_size: int = -1
    insertion_order: int = -1
    zvp_score: float = 0.0
    zvp_mean_surprisal: float = 0.0
    zvp_neg_frac: float = 0.0
    zvp_pos_frac: float = 0.0
    zvp_last_update_step: int = -1
    zvp_update_count: int = 0


# [추가 의도] replay selection 결과와 진단 metric을 trainer에서 한 번에 기록한다.
@dataclass
class ReplaySelectionResult:
    selected_groups: list[QueryGroup]
    scanned_groups: int
    target_groups: int
    rejected_missing_fields: int
    rejected_by_tau: int
    rejected_eval_error: int
    accepted_m2: list[float] = field(default_factory=list)
    selected_priority_debug: list[dict[str, object]] = field(default_factory=list)
    rejected_by_tau_zvp_updates: list[tuple[QueryGroup, tuple[float, float, float, float]]] = field(
        default_factory=list
    )

    def to_metrics(self, prefix: str) -> dict[str, float]:
        accepted = len(self.selected_groups)
        accepted_m2_mean = float(sum(self.accepted_m2) / len(self.accepted_m2)) if self.accepted_m2 else 0.0
        return {
            f"{prefix}/pass1/scanned_groups": float(self.scanned_groups),
            f"{prefix}/pass1/accepted_groups": float(accepted),
            f"{prefix}/pass1/rejected_missing_fields": float(self.rejected_missing_fields),
            f"{prefix}/pass1/rejected_by_tau": float(self.rejected_by_tau),
            f"{prefix}/pass1/rejected_eval_error": float(self.rejected_eval_error),
            f"{prefix}/pass1/acceptance_rate": float(accepted / max(self.scanned_groups, 1)),
            f"{prefix}/pass1/accepted_m2_mean": accepted_m2_mean,
        }


# [추가 의도] replay group을 fixed-capacity FIFO로 보관해 논문의 buffer 수명 규칙을 구현한다.
class QueryGroupReplayBuffer:
    def __init__(self, max_query_groups: int, seed: int = 0):
        if int(max_query_groups) <= 0:
            raise ValueError(f"max_query_groups must be > 0, got {max_query_groups}")
        self.max_query_groups = int(max_query_groups)
        self.seed = int(seed)
        self._groups: deque[QueryGroup] = deque()
        self._insertion_counter = 0

    def __len__(self) -> int:
        return len(self._groups)

    def items(self) -> list[QueryGroup]:
        return list(self._groups)

    def append_group(self, group: QueryGroup) -> None:
        if group.insertion_order < 0:
            group.insertion_order = self._insertion_counter
            self._insertion_counter += 1
        if len(self._groups) >= self.max_query_groups:
            self._groups.popleft()
        self._groups.append(group)

    def append_groups(self, groups: Iterable[QueryGroup]) -> None:
        for group in groups:
            self.append_group(group)


# [추가 의도] Headroom/ZVP를 advantage 부호와 generation-time log-prob 기준으로 계산한다.
def compute_group_zvp_stats_batched(
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    adv_pos_eps: float = 1e-8,
    lambda_neg: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if log_probs.shape != advantages.shape or log_probs.shape != response_mask.shape:
        raise ValueError(
            f"Shape mismatch in ZVP stats: {log_probs.shape=}, {advantages.shape=}, {response_mask.shape=}"
        )
    if log_probs.ndim < 2:
        raise ValueError(f"Batched ZVP expects ndim >= 2, got {log_probs.ndim}")

    num_groups = int(log_probs.shape[0])
    flat_log_probs = log_probs.float().reshape(num_groups, -1)
    flat_adv = advantages.float().reshape(num_groups, -1)
    flat_mask = response_mask.bool().reshape(num_groups, -1)
    mask_f = flat_mask.float()

    token_count = mask_f.sum(dim=1)
    surprisal = (-flat_log_probs).clamp_min(0.0)
    probs = torch.exp(-surprisal).clamp(0.0, 1.0)

    pos_mask = flat_mask & (flat_adv > float(adv_pos_eps))
    neg_mask = flat_mask & (flat_adv < -float(adv_pos_eps))
    pos_term = torch.where(pos_mask, 1.0 - probs, torch.zeros_like(probs))
    neg_term = torch.where(neg_mask, probs, torch.zeros_like(probs))
    token_score = pos_term + float(lambda_neg) * neg_term

    score_num = (token_score * mask_f).sum(dim=1)
    score = torch.where(token_count > 0, score_num / token_count.clamp_min(1.0), torch.zeros_like(score_num))
    mean_surprisal_num = (surprisal * mask_f).sum(dim=1)
    mean_surprisal = torch.where(
        token_count > 0,
        mean_surprisal_num / token_count.clamp_min(1.0),
        torch.zeros_like(mean_surprisal_num),
    )
    neg_frac = torch.where(token_count > 0, neg_mask.sum(dim=1).float() / token_count.clamp_min(1.0), score * 0.0)
    pos_frac = torch.where(token_count > 0, pos_mask.sum(dim=1).float() / token_count.clamp_min(1.0), score * 0.0)
    return score, mean_surprisal, neg_frac, pos_frac


# [추가 의도] buffer backfill 또는 fresh ingress 직후 group별 ZVP cache를 갱신한다.
def update_query_groups_zvp_stats(
    groups: Iterable[QueryGroup],
    *,
    adv_pos_eps: float = 1e-8,
    lambda_neg: float = 1.0,
    update_step: Optional[int] = None,
    only_missing: bool = False,
) -> int:
    required = {"old_log_probs", "advantages", "response_mask"}
    processed = 0
    for group in groups:
        if only_missing and int(group.zvp_update_count) > 0:
            continue
        if group.data.batch is None or not required.issubset(set(group.data.batch.keys())):
            continue
        score, mean_surprisal, neg_frac, pos_frac = compute_group_zvp_stats_batched(
            log_probs=group.data.batch["old_log_probs"].unsqueeze(0),
            advantages=group.data.batch["advantages"].unsqueeze(0),
            response_mask=group.data.batch["response_mask"].unsqueeze(0),
            adv_pos_eps=adv_pos_eps,
            lambda_neg=lambda_neg,
        )
        group.zvp_score = float(score[0].detach().cpu().item())
        group.zvp_mean_surprisal = float(mean_surprisal[0].detach().cpu().item())
        group.zvp_neg_frac = float(neg_frac[0].detach().cpu().item())
        group.zvp_pos_frac = float(pos_frac[0].detach().cpu().item())
        group.zvp_last_update_step = int(update_step if update_step is not None else group.insertion_step)
        group.zvp_update_count += 1
        processed += 1
    return processed


# [추가 의도] fixed group size의 ingress batch는 한 번에 reshape해 ZVP 계산 비용을 줄인다.
def compute_zvp_stats_from_full_batch(
    groups: list[QueryGroup],
    batch: DataProto,
    group_size: int,
    lambda_neg: float,
    adv_pos_eps: float = 1e-8,
    update_step: Optional[int] = None,
) -> None:
    if not groups or group_size <= 0 or batch.batch is None:
        return
    required = {"old_log_probs", "advantages", "response_mask"}
    if not required.issubset(set(batch.batch.keys())):
        update_query_groups_zvp_stats(groups, lambda_neg=lambda_neg, adv_pos_eps=adv_pos_eps, update_step=update_step)
        return

    n_groups = len(groups)
    expected_rows = n_groups * int(group_size)
    old_log_probs = batch.batch["old_log_probs"][:expected_rows].reshape(n_groups, group_size, -1)
    advantages = batch.batch["advantages"][:expected_rows].reshape(n_groups, group_size, -1)
    response_mask = batch.batch["response_mask"][:expected_rows].reshape(n_groups, group_size, -1)
    score, mean_surprisal, neg_frac, pos_frac = compute_group_zvp_stats_batched(
        log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        adv_pos_eps=adv_pos_eps,
        lambda_neg=lambda_neg,
    )
    summary = torch.stack([score, mean_surprisal, neg_frac, pos_frac], dim=1).detach().cpu().tolist()
    for group, row in zip(groups, summary, strict=True):
        group.zvp_score = float(row[0])
        group.zvp_mean_surprisal = float(row[1])
        group.zvp_neg_frac = float(row[2])
        group.zvp_pos_frac = float(row[3])
        group.zvp_last_update_step = int(update_step if update_step is not None else group.insertion_step)
        group.zvp_update_count += 1


# [추가 의도] replay 후보가 현재 policy에서 너무 멀어졌는지 token 평균 drift로 판정한다.
def compute_group_m2_batched(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gate_mode: str = "l2",
) -> torch.Tensor:
    if old_log_probs.shape != new_log_probs.shape or response_mask.shape != old_log_probs.shape:
        raise ValueError(
            f"Shape mismatch in M2: {old_log_probs.shape=}, {new_log_probs.shape=}, {response_mask.shape=}"
        )
    num_groups = int(old_log_probs.shape[0])
    old_flat = old_log_probs.float().reshape(num_groups, -1)
    new_flat = new_log_probs.float().reshape(num_groups, -1)
    mask_f = response_mask.float().reshape(num_groups, -1)
    denom = mask_f.sum(dim=1)
    ell = new_flat - old_flat
    if gate_mode == "l1":
        num = (ell.abs() * mask_f).sum(dim=1)
    else:
        num = (ell.square() * mask_f).sum(dim=1)
    return torch.where(denom > 0, num / denom.clamp_min(1.0), torch.full_like(num, float("inf")))


# [추가 의도] 단일 group 선택 루프에서 쓰기 쉽게 M2 scalar를 반환한다.
def compute_group_m2(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gate_mode: str = "l2",
) -> float:
    m2 = compute_group_m2_batched(
        old_log_probs=old_log_probs.unsqueeze(0),
        new_log_probs=new_log_probs.unsqueeze(0),
        response_mask=response_mask.unsqueeze(0),
        gate_mode=gate_mode,
    )
    return float(m2[0].detach().cpu().item())


# [추가 의도] candidate tie-break를 seed와 query id로 안정화해 replay 선택 재현성을 확보한다.
def _stable_seed_rank(query_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{query_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


# [추가 의도] ZVP가 큰 group을 먼저 스캔하기 위해 오름차순 sort key를 음수 점수로 만든다.
def _candidate_sort_key(group: QueryGroup, seed: int, selection_mode: str, zvp_weight: float) -> tuple[float, int, int]:
    if selection_mode == "m2_only":
        return (0.0, int(group.insertion_order), _stable_seed_rank(group.query_id, seed))
    return (-float(zvp_weight) * max(float(group.zvp_score), 0.0), _stable_seed_rank(group.query_id, seed), int(group.insertion_order))


# [추가 의도] current log-prob로 runtime ZVP를 계산해 다음 step의 cache priority를 최신화한다.
def _runtime_zvp_stats(
    group: QueryGroup,
    new_log_probs: torch.Tensor,
    adv_pos_eps: float,
    lambda_neg: float,
) -> tuple[float, float, float, float]:
    score, mean_surprisal, neg_frac, pos_frac = compute_group_zvp_stats_batched(
        log_probs=new_log_probs.unsqueeze(0),
        advantages=group.data.batch["advantages"].unsqueeze(0),
        response_mask=group.data.batch["response_mask"].unsqueeze(0),
        adv_pos_eps=adv_pos_eps,
        lambda_neg=lambda_neg,
    )
    return (
        float(score[0].detach().cpu().item()),
        float(mean_surprisal[0].detach().cpu().item()),
        float(neg_frac[0].detach().cpu().item()),
        float(pos_frac[0].detach().cpu().item()),
    )


# [추가 의도] Headroom priority 순서로 후보를 보고 M2 tau gate를 통과한 group만 replay로 선택한다.
def select_replay_groups(
    buffer: QueryGroupReplayBuffer,
    target_groups: int,
    tau: float,
    compute_new_log_probs_fn: Callable[[DataProto], torch.Tensor],
    max_scan: Optional[int] = None,
    current_step: int = 0,
    selection_mode: str = "zvp",
    zvp_weight: float = 1.0,
    adv_pos_eps: float = 1e-8,
    zvp_lambda_neg: float = 1.0,
    compute_runtime_zvp: bool = True,
    update_zvp_after_scan: bool = True,
    timing_raw: Optional[dict[str, float]] = None,
    gate_mode: str = "l2",
    **_: object,
) -> ReplaySelectionResult:
    if target_groups <= 0 or len(buffer) == 0:
        return ReplaySelectionResult([], 0, max(int(target_groups), 0), 0, 0, 0)

    normalized_mode = str(selection_mode).strip().lower()
    if normalized_mode not in {"zvp", "m2_only"}:
        normalized_mode = "zvp"
    candidates = sorted(
        buffer.items(),
        key=lambda group: _candidate_sort_key(group, buffer.seed, normalized_mode, zvp_weight),
    )
    scan_limit = len(candidates) if max_scan is None else min(len(candidates), int(max_scan))
    required = {"old_log_probs", "response_mask"}
    runtime_zvp_enabled = bool(compute_runtime_zvp and update_zvp_after_scan)

    selected: list[QueryGroup] = []
    accepted_m2: list[float] = []
    selected_debug: list[dict[str, object]] = []
    rejected_zvp_updates: list[tuple[QueryGroup, tuple[float, float, float, float]]] = []
    scanned_groups = 0
    rejected_missing_fields = 0
    rejected_by_tau = 0
    rejected_eval_error = 0

    loop_start = time.perf_counter()
    for group in candidates[:scan_limit]:
        if len(selected) >= int(target_groups):
            break
        scanned_groups += 1
        if group.data.batch is None or not required.issubset(set(group.data.batch.keys())):
            rejected_missing_fields += 1
            continue

        try:
            t0 = time.perf_counter()
            new_log_probs = compute_new_log_probs_fn(group.data)
            if timing_raw is not None:
                timing_raw["m2_select_logprob_eval"] = timing_raw.get("m2_select_logprob_eval", 0.0) + (
                    time.perf_counter() - t0
                )
            m2 = compute_group_m2(
                old_log_probs=group.data.batch["old_log_probs"],
                new_log_probs=new_log_probs,
                response_mask=group.data.batch["response_mask"],
                gate_mode=gate_mode,
            )
        except Exception:
            rejected_eval_error += 1
            continue

        runtime_stats = None
        if runtime_zvp_enabled and "advantages" in group.data.batch.keys():
            runtime_stats = _runtime_zvp_stats(group, new_log_probs, adv_pos_eps, zvp_lambda_neg)

        if m2 <= float(tau):
            selected.append(group)
            accepted_m2.append(float(m2))
            debug_entry = {
                "query_id": group.query_id,
                "m2": float(m2),
                "zvp_score": float(group.zvp_score),
                "success_prob": float(group.success_prob),
                "success_count": int(group.success_count),
                "group_size": int(group.group_size),
                "insertion_step": int(group.insertion_step),
            }
            if runtime_stats is not None:
                debug_entry["zvp_runtime_score"] = float(runtime_stats[0])
            selected_debug.append(debug_entry)
        else:
            rejected_by_tau += 1
            if runtime_stats is not None:
                rejected_zvp_updates.append((group, runtime_stats))

        if runtime_stats is not None:
            group.zvp_score = float(runtime_stats[0])
            group.zvp_mean_surprisal = float(runtime_stats[1])
            group.zvp_neg_frac = float(runtime_stats[2])
            group.zvp_pos_frac = float(runtime_stats[3])
            group.zvp_last_update_step = int(current_step)
            group.zvp_update_count += 1

    if timing_raw is not None:
        timing_raw["m2_select_scan_loop"] = timing_raw.get("m2_select_scan_loop", 0.0) + (
            time.perf_counter() - loop_start
        )

    return ReplaySelectionResult(
        selected_groups=selected,
        scanned_groups=scanned_groups,
        target_groups=int(target_groups),
        rejected_missing_fields=rejected_missing_fields,
        rejected_by_tau=rejected_by_tau,
        rejected_eval_error=rejected_eval_error,
        accepted_m2=accepted_m2,
        selected_priority_debug=selected_debug,
        rejected_by_tau_zvp_updates=rejected_zvp_updates,
    )
