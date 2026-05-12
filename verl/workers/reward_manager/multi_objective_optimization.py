from __future__ import annotations

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


DEFAULT_REWARD_NAMES = [
    "format_score",
    "judge_score",
    "ndcg",
    "memory_reward",
]


def _coerce_reward_names(value: Any) -> list[str]:
    if value is None:
        return list(DEFAULT_REWARD_NAMES)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return list(DEFAULT_REWARD_NAMES)
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            parsed = [stripped]
        value = parsed
    if not isinstance(value, (list, tuple)):
        value = [value]
    reward_names = [str(item) for item in value]
    if not reward_names:
        raise ValueError("reward_names must contain at least one reward name.")
    return reward_names


@register("multi_objective_optimization")
class MultiObjectiveOptimizationRewardManager(AbstractRewardManager):
    """Reward manager that keeps per-objective reward tensors for optimization.

    Compatibility contract:
    - `reward_tensor`: scalar aggregate reward tensor, same shape/style as the
      existing managers, so validation and legacy helpers can keep working.
    - `reward_tensor_dict`: objective-specific reward tensors keyed by
      `reward_tensor_<reward_name>` for the optimization trainer.
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        reward_names: list[str] | tuple[str, ...] | str | None = None,
        **kwargs,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.reward_names = _coerce_reward_names(reward_names)
        self.reward_kwargs = kwargs

    def _decode_items(self, data: DataProto) -> list[tuple[int, str, str, Any, Any, dict[str, Any], int]]:
        items = []
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}) or {})
            tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
            if isinstance(tool_extra_fields, dict):
                extra_info.update(tool_extra_fields)
            for key in (
                "retrievaled_images",
                "retrieved_images",
                "retrievaled_image_paths",
                "retrieved_image_paths",
                "image_paths",
                "retrieved_documents",
                "reference_documents",
                "reference_page",
                "reference_pages",
                "pages",
                "file_name",
                "file",
                "pdf_name",
                "axis1",
                "axis2",
                "axis_text",
                "memory_state",
            ):
                if key in data_item.non_tensor_batch and key not in extra_info:
                    extra_info[key] = data_item.non_tensor_batch[key]
            extra_info["num_turns"] = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["rollout_reward_scores"] = data_item.non_tensor_batch.get("reward_scores", {})
            items.append((i, prompt_str, response_str, ground_truth, data_source, extra_info, int(valid_response_length)))
        return items

    def _compute_score_items(
        self,
        items: list[tuple[int, str, str, Any, Any, dict[str, Any], int]],
    ) -> list[tuple[int, str, str, Any, Any, int, Any]]:
        if not items:
            return []

        def _compute(item):
            idx, prompt_str, response_str, ground_truth, data_source, extra_info, valid_response_length = item
            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
                **self.reward_kwargs,
            )
            return idx, prompt_str, response_str, ground_truth, data_source, valid_response_length, score

        max_workers = min(len(items), 32)
        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_compute, item): item[0] for item in items}
            for future in as_completed(futures):
                result = future.result()
                results[result[0]] = result

        return results

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_tensor_dict = {
            f"reward_tensor_{reward_name}": torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            for reward_name in self.reward_names
        }
        reward_extra_info = defaultdict(list)
        already_print_data_sources: dict[Any, int] = {}

        items = self._decode_items(data)
        results = self._compute_score_items(items)

        for idx, prompt_str, response_str, ground_truth, data_source, valid_response_length, score in results:
            if not isinstance(score, dict):
                raise ValueError(
                    "multi_objective_optimization reward manager requires compute_score to return a dict."
                )
            if "score" not in score:
                raise ValueError("compute_score result must contain an aggregate `score` field.")

            reward = float(score["score"])
            reward_tensor[idx, valid_response_length - 1] = reward

            for key, value in score.items():
                reward_extra_info[key].append(value)

            for reward_name in self.reward_names:
                if reward_name not in score:
                    raise ValueError(
                        f"Requested reward '{reward_name}' is missing from compute_score output keys {list(score.keys())}."
                    )
                reward_value = float(score[reward_name])
                reward_tensor_dict[f"reward_tensor_{reward_name}"][idx, valid_response_length - 1] = reward_value

            already_print_data_sources.setdefault(data_source, 0)
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                for key, value in score.items():
                    print(f"[{key}]", value)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_tensor_dict": reward_tensor_dict,
                "reward_extra_info": reward_extra_info,
            }
        return reward_tensor
