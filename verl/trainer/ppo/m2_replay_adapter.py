# Copyright 2026

"""Adapter helpers for opt-in Headroom/Drift replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.m2_replay import QueryGroup, compute_zvp_stats_from_full_batch, update_query_groups_zvp_stats
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance


M2_REPLAY_SOURCE_KEY = "m2_replay_source"

# [추가 의도] replay buffer와 actor update에 필요한 tensor만 저장해 기본 batch 구조 변경을 피한다.
ACTOR_BATCH_KEYS = [
    "responses",
    "response_mask",
    "input_ids",
    "attention_mask",
    "position_ids",
    "old_log_probs",
    "advantages",
]
OPTIONAL_ACTOR_BATCH_KEYS = ["ref_log_prob", "rollout_is_weights", "rollout_log_probs"]
_SCORE_CANDIDATE_KEYS = ["token_level_scores", "token_level_rewards"]


# [추가 의도] ingress group 생성 결과와 skip 원인을 trainer metric으로 넘긴다.
@dataclass
class GroupBuildResult:
    groups: list[QueryGroup]
    skipped_incomplete: int
    skipped_missing_train_keys: int
    skipped_by_success_band: int


# [추가 의도] uid가 같은 rollout 응답을 full group으로 묶는다.
def _group_indices_by_uid(uid_array: np.ndarray) -> list[tuple[str, list[int]]]:
    order: list[str] = []
    indices: dict[str, list[int]] = {}
    for idx, uid in enumerate(uid_array.tolist()):
        uid_str = str(uid)
        if uid_str not in indices:
            indices[uid_str] = []
            order.append(uid_str)
        indices[uid_str].append(idx)
    return [(uid, indices[uid]) for uid in order]


# [수정 의도] multi-turn reward 위치가 response_mask 밖일 수 있어 replay 성공 판정은 token score 전체 합으로 복원한다.
def _compute_group_success_stats_from_batch(
    batch: DataProto,
    idxs: list[int],
    success_score_threshold: Optional[float] = None,
) -> tuple[float, int, int]:
    if batch.batch is None:
        return 0.5, 0, 0

    score_key = next((key for key in _SCORE_CANDIDATE_KEYS if key in batch.batch.keys()), None)
    if score_key is None:
        return 0.5, 0, 0

    score = batch.batch[score_key][idxs]
    # [수정 의도] raw rollout/critic score와 같은 기준으로 replay ingress success를 계산한다.
    if score.dim() == 1:
        sample_score = score.float()
    else:
        sample_score = score.float().sum(dim=-1)
    if sample_score.numel() == 0:
        return 0.5, 0, 0

    if success_score_threshold is None:
        success = (sample_score > 0).float()
    else:
        success = (sample_score >= float(success_score_threshold)).float()
    success_count = int(success.sum().item())
    group_size = int(success.numel())
    success_prob = float(success.mean().item())
    return success_prob, success_count, group_size


# [추가 의도] trainer 설정 문자열을 안전한 ingress mode로 정규화한다.
def normalize_ingress_filter_mode(ingress_filter_mode: str) -> str:
    mode = str(ingress_filter_mode).strip().lower()
    if mode not in {"none", "rlvr_halfband", "rlvr_non_degenerate"}:
        return "none"
    return mode


# [추가 의도] 최종 score success_count를 기준으로 buffer ingress 가능한 성공 band를 계산한다.
def derive_ingress_success_band(rollout_n: int, ingress_filter_mode: str) -> tuple[Optional[int], Optional[int]]:
    mode = normalize_ingress_filter_mode(ingress_filter_mode)
    if mode == "none":
        return None, None
    if mode == "rlvr_halfband":
        max_success_count = int(rollout_n) // 2
    else:
        max_success_count = int(rollout_n) - 1
    if max_success_count < 1:
        return 1, 0
    return 1, max_success_count


# [추가 의도] replay ingress 직전 batch가 어떤 success-count 분포를 보는지 metric으로 남겨 원인 추적을 가능하게 한다.
def compute_ingress_debug_metrics(
    batch: DataProto,
    *,
    expected_group_size: Optional[int],
    success_count_min: Optional[int],
    success_count_max: Optional[int],
    prefix: str,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if batch.batch is None:
        metrics[f"{prefix}/has_batch"] = 0.0
        return metrics

    metrics[f"{prefix}/has_batch"] = 1.0
    metrics[f"{prefix}/has_uid"] = float("uid" in batch.non_tensor_batch)
    metrics[f"{prefix}/has_response_mask"] = float("response_mask" in batch.batch.keys())

    score_key = next((key for key in _SCORE_CANDIDATE_KEYS if key in batch.batch.keys()), None)
    metrics[f"{prefix}/has_token_level_scores"] = float("token_level_scores" in batch.batch.keys())
    metrics[f"{prefix}/has_token_level_rewards"] = float("token_level_rewards" in batch.batch.keys())
    metrics[f"{prefix}/score_key_found"] = float(score_key is not None)

    if score_key is not None:
        score = batch.batch[score_key]
        metrics[f"{prefix}/score_tensor_ndim"] = float(score.dim())
        # [수정 의도] debug metric도 replay ingress와 동일한 unmasked score 기준으로 남긴다.
        if score.dim() == 1:
            sample_scores = score.float()
        else:
            sample_scores = score.float().reshape(score.shape[0], -1).sum(dim=-1)

        metrics[f"{prefix}/sample_score_mean"] = float(sample_scores.mean().item()) if sample_scores.numel() > 0 else 0.0
        metrics[f"{prefix}/sample_score_positive_rows"] = float((sample_scores > 0).sum().item())
        metrics[f"{prefix}/sample_score_zero_rows"] = float((sample_scores == 0).sum().item())
        metrics[f"{prefix}/sample_score_negative_rows"] = float((sample_scores < 0).sum().item())
    else:
        metrics[f"{prefix}/score_tensor_ndim"] = 0.0
        metrics[f"{prefix}/sample_score_mean"] = 0.0
        metrics[f"{prefix}/sample_score_positive_rows"] = 0.0
        metrics[f"{prefix}/sample_score_zero_rows"] = 0.0
        metrics[f"{prefix}/sample_score_negative_rows"] = 0.0

    if "uid" not in batch.non_tensor_batch:
        return metrics

    uid_groups = _group_indices_by_uid(batch.non_tensor_batch["uid"])
    group_sizes = [len(idxs) for _, idxs in uid_groups]
    metrics[f"{prefix}/uid_group_count"] = float(len(uid_groups))
    metrics[f"{prefix}/uid_group_size_min"] = float(min(group_sizes)) if group_sizes else 0.0
    metrics[f"{prefix}/uid_group_size_max"] = float(max(group_sizes)) if group_sizes else 0.0

    hist_max = int(expected_group_size) if expected_group_size is not None and expected_group_size > 0 else 0
    success_hist = {count: 0 for count in range(hist_max + 1)}
    eligible_groups = 0
    incomplete_groups = 0
    zero_sized_groups = 0

    for _, idxs in uid_groups:
        if expected_group_size is not None and expected_group_size > 0 and len(idxs) != expected_group_size:
            incomplete_groups += 1
            continue

        _, success_count, group_size = _compute_group_success_stats_from_batch(
            batch=batch,
            idxs=idxs,
            success_score_threshold=None,
        )
        if group_size == 0:
            zero_sized_groups += 1
        if success_count_min is not None and success_count < int(success_count_min):
            pass
        elif success_count_max is not None and success_count > int(success_count_max):
            pass
        else:
            eligible_groups += 1

        if hist_max >= 0:
            bucket = min(max(int(success_count), 0), hist_max)
            success_hist[bucket] = success_hist.get(bucket, 0) + 1

    metrics[f"{prefix}/eligible_groups"] = float(eligible_groups)
    metrics[f"{prefix}/incomplete_groups"] = float(incomplete_groups)
    metrics[f"{prefix}/zero_sized_groups"] = float(zero_sized_groups)
    for success_count, group_count in success_hist.items():
        metrics[f"{prefix}/success_count_{success_count}_groups"] = float(group_count)
    return metrics


# [추가 의도] replay 저장 시 actor loss와 drift gate에 필요한 field만 남긴다.
def select_actor_training_view(data: DataProto) -> DataProto:
    if data.batch is None:
        raise ValueError("data.batch is None")

    batch_keys = [key for key in ACTOR_BATCH_KEYS if key in data.batch.keys()]
    batch_keys.extend([key for key in OPTIONAL_ACTOR_BATCH_KEYS if key in data.batch.keys()])
    # [수정 의도] concat 안정성을 위해 actor update에 필요한 non-tensor key만 replay view에 유지한다.
    non_tensor_keys = [key for key in ["uid", "multi_modal_inputs"] if key in data.non_tensor_batch.keys()]
    view = data.select(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_keys)
    # [수정 의도] replay drift 평가에 필요한 temperature 등 meta_info를 group 저장 시 유지한다.
    view.meta_info = dict(data.meta_info)
    return view


# [추가 의도] DataProto concat 시 각 chunk의 meta_info 충돌을 피한다.
def _concat_dataprotos(chunks: list[DataProto]) -> Optional[DataProto]:
    if not chunks:
        return None

    prepared = []
    for chunk in chunks:
        if chunk.meta_info:
            prepared.append(type(chunk)(batch=chunk.batch, non_tensor_batch=chunk.non_tensor_batch, meta_info={}))
        else:
            prepared.append(chunk)
    return DataProto.concat(prepared)


# [추가 의도] fresh rollout batch에서 replay buffer에 들어갈 full QueryGroup을 만든다.
def build_query_groups_from_onpolicy_batch(
    batch: DataProto,
    expected_group_size: Optional[int],
    insertion_step: int,
    success_count_min: Optional[int] = None,
    success_count_max: Optional[int] = None,
    success_score_threshold: Optional[float] = None,
    zvp_lambda_neg: float = 1.0,
    compute_zvp_stats: bool = True,
) -> GroupBuildResult:
    if "uid" not in batch.non_tensor_batch:
        return GroupBuildResult([], 0, 0, 0)

    uid_groups = _group_indices_by_uid(batch.non_tensor_batch["uid"])
    accepted: list[tuple[str, list[int], float, int, int]] = []
    skipped_incomplete = 0
    skipped_by_success_band = 0

    for uid, idxs in uid_groups:
        if expected_group_size is not None and expected_group_size > 0 and len(idxs) != expected_group_size:
            skipped_incomplete += 1
            continue
        success_prob, success_count, group_size = _compute_group_success_stats_from_batch(
            batch=batch,
            idxs=idxs,
            success_score_threshold=success_score_threshold,
        )
        if success_count_min is not None and success_count < int(success_count_min):
            skipped_by_success_band += 1
            continue
        if success_count_max is not None and success_count > int(success_count_max):
            skipped_by_success_band += 1
            continue
        accepted.append((str(uid), idxs, success_prob, success_count, group_size))

    required = {"old_log_probs", "advantages", "response_mask"}
    skipped_missing_train_keys = 0
    groups: list[QueryGroup] = []
    if accepted:
        actor_view_batch = select_actor_training_view(batch)
        if actor_view_batch.batch is None or not required.issubset(set(actor_view_batch.batch.keys())):
            skipped_missing_train_keys = len(accepted)
        else:
            for uid, idxs, success_prob, success_count, group_size in accepted:
                groups.append(
                    QueryGroup(
                        query_id=uid,
                        data=actor_view_batch[idxs],
                        success_prob=success_prob,
                        insertion_step=int(insertion_step),
                        success_count=int(success_count),
                        group_size=int(group_size),
                    )
                )

    if compute_zvp_stats and groups:
        if expected_group_size is not None and expected_group_size > 0:
            ordered_batch = _concat_dataprotos([group.data for group in groups])
            if ordered_batch is not None:
                compute_zvp_stats_from_full_batch(
                    groups=groups,
                    batch=ordered_batch,
                    group_size=int(expected_group_size),
                    lambda_neg=float(zvp_lambda_neg),
                    update_step=int(insertion_step),
                )
        else:
            update_query_groups_zvp_stats(groups, lambda_neg=float(zvp_lambda_neg), update_step=int(insertion_step))

    return GroupBuildResult(
        groups=groups,
        skipped_incomplete=skipped_incomplete,
        skipped_missing_train_keys=skipped_missing_train_keys,
        skipped_by_success_band=skipped_by_success_band,
    )


# [추가 의도] replay row prefix를 표시해 GSPO fast path 보호와 metric 분리를 가능하게 한다.
def _attach_replay_source_flag_once(data: DataProto, replay_prefix_size: int) -> DataProto:
    if data.batch is None:
        return data
    replay_prefix_size = max(0, min(int(replay_prefix_size), len(data)))
    source_flag = torch.zeros((len(data),), dtype=torch.bool, device=data.batch.device)
    if replay_prefix_size > 0:
        source_flag[:replay_prefix_size] = True
    data.batch[M2_REPLAY_SOURCE_KEY] = source_flag
    return data


# [추가 의도] selected replay rows를 fresh actor batch 앞에 붙여 기존 actor update 경로를 재사용한다.
def build_actor_batch_with_replay(onpolicy_batch: DataProto, replay_groups: list[QueryGroup]) -> DataProto:
    onpolicy_actor_batch = select_actor_training_view(onpolicy_batch)
    if not replay_groups:
        return _attach_replay_source_flag_once(onpolicy_actor_batch, replay_prefix_size=0)

    replay_chunks = [group.data for group in replay_groups]
    merged = _concat_dataprotos(replay_chunks + [onpolicy_actor_batch])
    if merged is None:
        return _attach_replay_source_flag_once(onpolicy_actor_batch, replay_prefix_size=0)
    replay_prefix_size = sum(len(group.data) for group in replay_groups)
    return _attach_replay_source_flag_once(merged, replay_prefix_size=replay_prefix_size)


# [추가 의도] replay concat 이후 actor DP partition 간 sequence length 편차를 줄인다.
def rebalance_batch_by_attention(batch: DataProto, *, k_partitions: int, logging_prefix: str) -> dict[str, float]:
    if batch.batch is None or "attention_mask" not in batch.batch.keys():
        return {f"{logging_prefix}/applied": 0.0}

    batch_size = int(batch.batch["attention_mask"].shape[0])
    k_partitions = int(k_partitions)
    if k_partitions <= 1 or batch_size < k_partitions or batch_size % k_partitions != 0:
        return {
            f"{logging_prefix}/applied": 0.0,
            f"{logging_prefix}/batch_size": float(batch_size),
            f"{logging_prefix}/k_partitions": float(k_partitions),
        }

    seqlens = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)
    workloads = calculate_workload(seqlens).tolist()
    partitions = get_seqlen_balanced_partitions(workloads, k_partitions=k_partitions, equal_size=True)
    global_idx = torch.tensor([sample_idx for partition in partitions for sample_idx in partition])
    batch.reorder(global_idx)
    metrics = log_seqlen_unbalance(seqlen_list=seqlens.tolist(), partitions=partitions, prefix=logging_prefix)
    metrics[f"{logging_prefix}/applied"] = 1.0
    return metrics


# [추가 의도] replay가 실제 actor batch에 얼마나 섞였는지 smoke run에서 바로 확인한다.
def compute_actor_batch_metrics(batch: DataProto, prefix: str = "actor_batch") -> dict[str, float]:
    if batch.batch is None or "attention_mask" not in batch.batch.keys():
        return {}
    metrics = {
        f"{prefix}/rows": float(len(batch)),
        f"{prefix}/token_count": float(batch.batch["attention_mask"].sum().item()),
    }
    if M2_REPLAY_SOURCE_KEY not in batch.batch.keys():
        return metrics
    replay_mask = batch.batch[M2_REPLAY_SOURCE_KEY].bool()
    token_lengths = batch.batch["attention_mask"].reshape(len(batch), -1).sum(dim=-1).float()
    replay_tokens = float(token_lengths[replay_mask].sum().item()) if torch.any(replay_mask) else 0.0
    total_tokens = float(token_lengths.sum().item())
    metrics[f"{prefix}/replay_rows"] = float(replay_mask.sum().item())
    metrics[f"{prefix}/onpolicy_rows"] = float((~replay_mask).sum().item())
    metrics[f"{prefix}/replay_seq_frac"] = float(replay_mask.float().mean().item()) if len(batch) > 0 else 0.0
    metrics[f"{prefix}/replay_token_frac"] = replay_tokens / total_tokens if total_tokens > 0 else 0.0
    return metrics
