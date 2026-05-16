from __future__ import annotations

import ast
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from omegaconf import ListConfig, OmegaConf

from verl import DataProto
from verl.trainer.ppo import ray_trainer as ray_trainer_lib
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


RewardDict = dict[str, torch.Tensor]


@dataclass
class DynamicWeightOutput:
    reward_dict: RewardDict
    flat_grads: dict[str, torch.Tensor]
    alignment_matrix: torch.Tensor
    raw_scores: torch.Tensor
    averaged_scores: torch.Tensor | None
    updated_weights: torch.Tensor
    final_reward: torch.Tensor
    weight_updated: bool


class OptimalRayPPOTrainer(RayPPOTrainer):
    """Optimization trainer skeleton for dynamic reward weighting.

    This class mirrors the responsibility split described under
    `immigration/verl/...`: keep the existing GRPO/PPO training mechanism, but
    add trainer-local state and math helpers for dynamic reward weighting.

    Step 1 intentionally stops short of wiring the new reward manager,
    per-reward gradient extraction, and training loop integration. Those pieces
    are added in later steps.
    """

    _reward_state_filename = "dynamic_reward_state.pt"
    _weight_history_filename = "dynamic_weight_history.jsonl"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.reward_names = self._load_reward_names()
        self.alignment_reward_names = self._load_alignment_reward_names(self.reward_names)
        self.alignment_indices = self._resolve_alignment_indices(
            self.reward_names,
            self.alignment_reward_names,
        )
        self.regularization_factor = self._load_regularization_factor()
        self.weight_accumulation_steps = self._load_weight_accumulation_steps()
        self.alignment_compute_steps = self._load_alignment_compute_steps()
        self.use_cosine_alignment = self._load_use_cosine_alignment()
        self.use_format_hard_gating = self._load_use_format_hard_gating()
        self.min_valid_ratio = self._load_min_valid_ratio()
        self.reward_weights = self._init_reward_weights(
            len(self.reward_names),
            self._load_initial_weights(),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        self.scores_buffer = torch.zeros_like(self.reward_weights)
        self.accumulation_steps = 0
        self.alignment_step_counter = 0
        self._weight_history_path: str | None = None
        self._plot_path = self._init_plot_path()

    @staticmethod
    def _init_plot_path() -> str | None:
        try:
            import matplotlib  # noqa: F401 – availability check only
        except ImportError:
            return None
        plot_dir = os.path.join(os.getcwd(), "dynamic_weight")
        os.makedirs(plot_dir, exist_ok=True)
        i = 0
        while True:
            candidate = os.path.join(plot_dir, f"dynamic_weight_{i}.png")
            if not os.path.exists(candidate):
                return candidate
            i += 1

    def _update_weight_plot(self, history_path: str) -> None:
        if self._plot_path is None:
            return
        try:
            import matplotlib.pyplot as plt
            import matplotlib.ticker as ticker

            records: list[dict] = []
            with open(history_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

            if not records:
                return

            reward_names = records[0]["reward_names"]
            steps = [r["global_step"] for r in records]
            weight_series: dict[str, list[float]] = {name: [] for name in reward_names}
            for r in records:
                for name, w in zip(reward_names, r["weights"]):
                    weight_series[name].append(w)

            fig, ax = plt.subplots(figsize=(10, 5))
            for name, weights in weight_series.items():
                ax.plot(steps, weights, label=name, linewidth=1.8, marker=".", markersize=3)
            ax.set_xlabel("Global Step", fontsize=12)
            ax.set_ylabel("Weight", fontsize=12)
            ax.set_title("Dynamic Reward Weights over Training", fontsize=13)
            ax.legend(fontsize=10)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
            fig.tight_layout()
            fig.savefig(self._plot_path, dpi=150)
            plt.close(fig)
        except Exception:
            pass  # plotting must never interrupt training

    @staticmethod
    def _coerce_bool(value: Any, *, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "y", "on"}:
                return True
            if normalized in {"0", "false", "no", "n", "off"}:
                return False
        return bool(value)

    @staticmethod
    def _coerce_sequence(value: Any, *, field_name: str, cast_fn: Callable[[Any], Any]) -> list[Any]:
        if value is None:
            return []

        if isinstance(value, ListConfig):
            value = OmegaConf.to_container(value, resolve=True)

        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = [stripped]
            value = parsed

        if not isinstance(value, (list, tuple)):
            value = [value]

        try:
            return [cast_fn(item) for item in value]
        except Exception as exc:  # pragma: no cover - defensive config parsing
            raise ValueError(f"Failed to parse '{field_name}' from value {value!r}.") from exc

    def _load_reward_names(self) -> list[str]:
        reward_cfg = self.config.get("custom_reward_function", {})
        reward_names = self._coerce_sequence(
            reward_cfg.get("reward_names", None),
            field_name="custom_reward_function.reward_names",
            cast_fn=str,
        )
        if not reward_names:
            raise ValueError(
                "Optimization trainer requires `custom_reward_function.reward_names` to be configured."
            )
        return reward_names

    def _load_alignment_reward_names(self, reward_names: Sequence[str]) -> list[str]:
        reward_cfg = self.config.get("custom_reward_function", {})
        alignment_reward_names = self._coerce_sequence(
            reward_cfg.get("alignment_reward_names", None),
            field_name="custom_reward_function.alignment_reward_names",
            cast_fn=str,
        )
        return alignment_reward_names or list(reward_names)

    def _load_initial_weights(self) -> list[float] | None:
        reward_cfg = self.config.get("custom_reward_function", {})
        initial_weights = self._coerce_sequence(
            reward_cfg.get("weights", None),
            field_name="custom_reward_function.weights",
            cast_fn=float,
        )
        return initial_weights or None

    def _load_regularization_factor(self) -> float:
        actor_cfg = self.config.actor_rollout_ref.actor
        regularization_factor = float(actor_cfg.get("regularization_factor", 1.0))
        if regularization_factor <= 0:
            raise ValueError("actor_rollout_ref.actor.regularization_factor must be positive.")
        return regularization_factor

    def _load_weight_accumulation_steps(self) -> int:
        actor_cfg = self.config.actor_rollout_ref.actor
        weight_accumulation_steps = int(actor_cfg.get("weight_accumulation_steps", 1))
        if weight_accumulation_steps <= 0:
            raise ValueError("actor_rollout_ref.actor.weight_accumulation_steps must be positive.")
        return weight_accumulation_steps

    def _load_alignment_compute_steps(self) -> int:
        actor_cfg = self.config.actor_rollout_ref.actor
        alignment_compute_steps = int(actor_cfg.get("alignment_compute_steps", 1))
        if alignment_compute_steps <= 0:
            raise ValueError("actor_rollout_ref.actor.alignment_compute_steps must be positive.")
        return alignment_compute_steps

    def _load_use_format_hard_gating(self) -> bool:
        reward_cfg = self.config.get("custom_reward_function", {})
        return self._coerce_bool(reward_cfg.get("use_format_hard_gating", False))

    def _load_min_valid_ratio(self) -> float:
        reward_cfg = self.config.get("custom_reward_function", {})
        val = float(reward_cfg.get("min_valid_ratio", 0.3))
        if not 0.0 <= val <= 1.0:
            raise ValueError("custom_reward_function.min_valid_ratio must be in [0.0, 1.0].")
        return val

    def _load_use_cosine_alignment(self) -> bool:
        actor_cfg = self.config.actor_rollout_ref.actor
        reward_cfg = self.config.get("custom_reward_function", {})
        actor_value = actor_cfg.get("use_cosine_alignment", None)
        reward_value = reward_cfg.get("use_cosine_alignment", None)
        return self._coerce_bool(reward_value if reward_value is not None else actor_value, default=False)

    @staticmethod
    def _init_reward_weights(
        num_rewards: int,
        initial_weights: Sequence[float] | None,
        *,
        dtype: torch.dtype,
        device: torch.device | None,
    ) -> torch.Tensor:
        if num_rewards <= 0:
            raise ValueError("num_rewards must be positive.")

        if initial_weights is None:
            weights = torch.ones(num_rewards, dtype=dtype, device=device)
        else:
            if len(initial_weights) != num_rewards:
                raise ValueError(f"Expected {num_rewards} initial weights, got {len(initial_weights)}.")
            weights = torch.tensor(list(initial_weights), dtype=dtype, device=device)

        weights = weights.clamp_min(0.0)
        weight_sum = weights.sum()
        if weight_sum <= 0:
            raise ValueError("Initial reward weights must contain positive mass.")
        return weights / weight_sum

    @staticmethod
    def _resolve_alignment_indices(
        reward_names: Sequence[str],
        alignment_reward_names: Sequence[str],
    ) -> list[int]:
        if not alignment_reward_names:
            raise ValueError("alignment_reward_names must contain at least one reward name.")

        reward_name_to_index = {name: idx for idx, name in enumerate(reward_names)}
        alignment_indices: list[int] = []
        for reward_name in alignment_reward_names:
            if reward_name not in reward_name_to_index:
                raise ValueError(
                    f"Unknown alignment reward name '{reward_name}'. Available rewards: {list(reward_names)}."
                )
            reward_idx = reward_name_to_index[reward_name]
            if reward_idx in alignment_indices:
                raise ValueError(f"Duplicate alignment reward name '{reward_name}'.")
            alignment_indices.append(reward_idx)
        return alignment_indices

    @staticmethod
    def _validate_reward_dict(reward_dict: RewardDict, reward_names: Sequence[str]) -> None:
        expected_keys = {f"reward_tensor_{reward_name}" for reward_name in reward_names}
        actual_keys = set(reward_dict.keys())
        if actual_keys != expected_keys:
            raise ValueError(f"Expected reward keys {sorted(expected_keys)}, got {sorted(actual_keys)}.")

        shapes = {tuple(reward.shape) for reward in reward_dict.values()}
        if len(shapes) != 1:
            raise ValueError(f"Reward tensors must share the same shape, got {sorted(shapes)}.")

    @staticmethod
    def _build_alignment_matrix(
        flat_grads: list[torch.Tensor],
        *,
        use_cosine_alignment: bool,
    ) -> torch.Tensor:
        if not flat_grads:
            raise ValueError("flat_grads must contain at least one gradient vector.")

        train_mat = torch.stack([flat_grad.float().reshape(-1) for flat_grad in flat_grads], dim=0)
        if use_cosine_alignment:
            grad_norms = train_mat.norm(dim=1, keepdim=True).clamp_min(1e-8)
            train_mat = train_mat / grad_norms
        return train_mat @ train_mat.T

    @staticmethod
    def _compute_alignment_scores(
        alignment_matrix: torch.Tensor,
        alignment_indices: Sequence[int],
    ) -> torch.Tensor:
        if alignment_matrix.ndim != 2 or alignment_matrix.shape[0] != alignment_matrix.shape[1]:
            raise ValueError("alignment_matrix must be a square matrix.")
        scores = alignment_matrix.diag().clone()
        scores += alignment_matrix[:, list(alignment_indices)].sum(dim=-1)
        return scores

    @staticmethod
    def _update_reward_weights(
        reward_weights: torch.Tensor,
        scores: torch.Tensor,
        *,
        lr_t: float,
        regularization_factor: float,
    ) -> torch.Tensor:
        if regularization_factor <= 0:
            raise ValueError("regularization_factor must be positive.")
        update_signal = float(lr_t) * scores.float() / float(regularization_factor)
        safe_weights = reward_weights.float().clamp_min(1e-12).to(update_signal.device)
        return F.softmax(torch.log(safe_weights) + update_signal, dim=-1)

    @staticmethod
    def _aggregate_rewards(
        reward_dict: RewardDict,
        reward_names: Sequence[str],
        reward_weights: torch.Tensor,
    ) -> torch.Tensor:
        stacked_reward_tensor = torch.stack(
            [reward_dict[f"reward_tensor_{reward_name}"] for reward_name in reward_names],
            dim=1,
        )
        reward_weights = reward_weights.float().to(stacked_reward_tensor.device)
        return torch.einsum("bse,s->be", stacked_reward_tensor, reward_weights)

    def _get_current_actor_lr(self) -> float:
        return float(self.config.actor_rollout_ref.actor.optim.lr)

    def _compute_reward_output(self, batch: DataProto) -> dict[str, Any]:
        if self.reward_fn is None:
            raise ValueError(
                "Optimization trainer requires a reward manager that returns "
                "`reward_tensor_dict` via `return_dict=True`."
            )

        reward_result = self.reward_fn(batch, return_dict=True)
        if not isinstance(reward_result, dict):
            raise ValueError(
                "Optimization trainer requires reward_fn(..., return_dict=True) to return a dict, "
                f"got {type(reward_result)}."
            )
        if "reward_tensor" not in reward_result:
            raise ValueError("Reward result is missing `reward_tensor`.")
        if "reward_tensor_dict" not in reward_result:
            raise ValueError(
                "Reward result is missing `reward_tensor_dict`. "
                "Use the `multi_objective_optimization` reward manager for optimization mode."
            )
        return reward_result

    def _compute_reward_dict(self, batch: DataProto) -> RewardDict:
        reward_result = self._compute_reward_output(batch)
        reward_dict = reward_result["reward_tensor_dict"]
        if not isinstance(reward_dict, dict):
            raise ValueError(
                "Reward result field `reward_tensor_dict` must be a dict of reward tensors."
            )
        return reward_dict

    def _apply_kl_penalty_without_update(self, batch: DataProto) -> DataProto:
        response_mask = batch.batch["response_mask"]
        token_level_scores = batch.batch["token_level_scores"]
        kld = ray_trainer_lib.core_algos.kl_penalty(
            batch.batch["old_log_probs"],
            batch.batch["ref_log_prob"],
            kl_penalty=self.config.algorithm.kl_penalty,
        )
        kld = kld * response_mask
        beta = self.kl_ctrl_in_reward.value
        batch.batch["token_level_rewards"] = token_level_scores - beta * kld
        return batch

    def _compute_advantage_for_reward(self, batch: DataProto) -> DataProto:
        if "token_level_rewards" not in batch.batch.keys():
            if "token_level_scores" not in batch.batch.keys():
                raise ValueError("Reward-specific advantage computation requires `token_level_scores` in the batch.")

            if self.config.algorithm.use_kl_in_reward:
                batch = self._apply_kl_penalty_without_update(batch)
            else:
                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
        return ray_trainer_lib.compute_advantage(
            batch,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=self.config.algorithm,
        )

    def _build_final_update_batch(
        self,
        batch: DataProto,
        final_reward: torch.Tensor,
    ) -> tuple[DataProto, dict[str, float]]:
        final_batch = deepcopy(batch)
        final_batch.batch["token_level_scores"] = final_reward

        kl_metrics: dict[str, float] = {}
        if self.config.algorithm.use_kl_in_reward:
            final_batch, kl_metrics = ray_trainer_lib.apply_kl_penalty(
                final_batch,
                kl_ctrl=self.kl_ctrl_in_reward,
                kl_penalty=self.config.algorithm.kl_penalty,
            )
        else:
            final_batch.batch["token_level_rewards"] = final_batch.batch["token_level_scores"]

        final_batch = self._compute_advantage_for_reward(final_batch)
        return final_batch, kl_metrics

    @staticmethod
    def _log_reward_extra_infos(metrics: dict[str, Any], reward_extra_infos_dict: dict[str, Any]) -> None:
        if not reward_extra_infos_dict:
            return

        for _key in (
            "score",
            "judge_score",
            "format_score",
            "ndcg",
            "memory_reward",
            "memory_precision",
            "memory_recall",
            "judge_weight",
            "ndcg_weight",
        ):
            _vals = reward_extra_infos_dict.get(_key, None)
            if _vals is not None and len(_vals) > 0:
                try:
                    _arr = ray_trainer_lib.np.array(_vals, dtype=float)
                    metrics[f"reward/{_key}_mean"] = float(_arr.mean())
                except Exception:
                    pass

    def _log_dynamic_weight_metrics(self, metrics: dict[str, Any], output: DynamicWeightOutput) -> None:
        metrics["dynamic_weight/updated"] = float(output.weight_updated)
        metrics["dynamic_weight/final_score_mean"] = float(output.final_reward.sum(dim=-1).float().mean().item())

        for reward_name, reward_weight, raw_score in zip(
            self.reward_names,
            output.updated_weights.detach().cpu().tolist(),
            output.raw_scores.detach().cpu().tolist(),
            strict=True,
        ):
            metrics[f"dynamic_weight/weight_{reward_name}"] = float(reward_weight)
            metrics[f"dynamic_weight/raw_score_{reward_name}"] = float(raw_score)

        if output.averaged_scores is not None:
            for reward_name, averaged_score in zip(
                self.reward_names,
                output.averaged_scores.detach().cpu().tolist(),
                strict=True,
            ):
                metrics[f"dynamic_weight/avg_score_{reward_name}"] = float(averaged_score)

    def _append_weight_history(self, output: DynamicWeightOutput) -> None:
        history_path = self._get_weight_history_path()
        payload = {
            "global_step": int(self.global_steps),
            "weight_updated": bool(output.weight_updated),
            "reward_names": list(self.reward_names),
            "weights": output.updated_weights.detach().cpu().tolist(),
            "raw_scores": output.raw_scores.detach().cpu().tolist(),
            "averaged_scores": None
            if output.averaged_scores is None
            else output.averaged_scores.detach().cpu().tolist(),
        }
        with open(history_path, "a", encoding="utf-8") as history_file:
            history_file.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self._update_weight_plot(history_path)

    def _get_weight_history_dir(self) -> str:
        history_dir = self.config.trainer.default_local_dir
        if not os.path.isabs(history_dir):
            history_dir = os.path.join(os.getcwd(), history_dir)
        return history_dir

    def _allocate_new_weight_history_path(self) -> str:
        history_dir = self._get_weight_history_dir()
        os.makedirs(history_dir, exist_ok=True)
        history_stem, history_ext = os.path.splitext(self._weight_history_filename)
        i = 0
        while True:
            candidate = os.path.join(history_dir, f"{history_stem}_{i}{history_ext}")
            if not os.path.exists(candidate):
                return candidate
            i += 1

    def _find_latest_numbered_weight_history_path(self) -> str | None:
        history_dir = self._get_weight_history_dir()
        history_stem, history_ext = os.path.splitext(self._weight_history_filename)
        latest_index = -1
        latest_path: str | None = None

        try:
            history_filenames = os.listdir(history_dir)
        except FileNotFoundError:
            return None

        prefix = f"{history_stem}_"
        for history_filename in history_filenames:
            if not history_filename.startswith(prefix) or not history_filename.endswith(history_ext):
                continue
            index_str = history_filename[len(prefix) : -len(history_ext)]
            if not index_str.isdigit():
                continue
            history_index = int(index_str)
            if history_index > latest_index:
                latest_index = history_index
                latest_path = os.path.join(history_dir, history_filename)
        return latest_path

    def _get_weight_history_path(self) -> str:
        if self._weight_history_path is not None:
            return self._weight_history_path

        history_dir = self._get_weight_history_dir()
        os.makedirs(history_dir, exist_ok=True)

        if self.global_steps > 0:
            legacy_history_path = os.path.join(history_dir, self._weight_history_filename)
            if os.path.exists(legacy_history_path):
                self._weight_history_path = legacy_history_path
                return self._weight_history_path

            latest_numbered_history_path = self._find_latest_numbered_weight_history_path()
            if latest_numbered_history_path is not None:
                self._weight_history_path = latest_numbered_history_path
                return self._weight_history_path

        self._weight_history_path = self._allocate_new_weight_history_path()
        return self._weight_history_path

    def _get_checkpoint_folder_for_global_step(self) -> str:
        if self.config.trainer.resume_mode == "resume_path" and self.config.trainer.resume_from_path:
            global_step_folder = self.config.trainer.resume_from_path
            if "global_step_" in str(global_step_folder):
                if not os.path.isabs(global_step_folder):
                    global_step_folder = os.path.join(os.getcwd(), global_step_folder)
                if os.path.basename(global_step_folder) == f"global_step_{self.global_steps}":
                    return global_step_folder

        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        return os.path.join(checkpoint_folder, f"global_step_{self.global_steps}")

    def _save_dynamic_reward_state(self) -> None:
        checkpoint_folder = self._get_checkpoint_folder_for_global_step()
        os.makedirs(checkpoint_folder, exist_ok=True)
        reward_state_path = os.path.join(checkpoint_folder, self._reward_state_filename)
        torch.save(
            {
                "reward_names": list(self.reward_names),
                "reward_weights": self.reward_weights.detach().cpu(),
                "scores_buffer": self.scores_buffer.detach().cpu(),
                "accumulation_steps": int(self.accumulation_steps),
                "alignment_step_counter": int(self.alignment_step_counter),
                "weight_history_filename": os.path.basename(self._get_weight_history_path()),
            },
            reward_state_path,
        )

    def _load_dynamic_reward_state(self) -> None:
        checkpoint_folder = self._get_checkpoint_folder_for_global_step()
        reward_state_path = os.path.join(checkpoint_folder, self._reward_state_filename)
        if not os.path.exists(reward_state_path):
            return

        state = torch.load(reward_state_path, map_location="cpu", weights_only=False)
        state_reward_names = list(state.get("reward_names", []))
        if state_reward_names and state_reward_names != list(self.reward_names):
            raise ValueError(
                f"Reward names in checkpoint {state_reward_names} do not match current configuration {self.reward_names}."
            )

        reward_weights = state.get("reward_weights", None)
        scores_buffer = state.get("scores_buffer", None)
        accumulation_steps = state.get("accumulation_steps", None)
        alignment_step_counter = state.get("alignment_step_counter", None)
        weight_history_filename = state.get("weight_history_filename", None)

        if reward_weights is not None:
            self.reward_weights = reward_weights.float().cpu()
        if scores_buffer is not None:
            self.scores_buffer = scores_buffer.float().cpu()
        if accumulation_steps is not None:
            self.accumulation_steps = int(accumulation_steps)
        if alignment_step_counter is not None:
            self.alignment_step_counter = int(alignment_step_counter)
        if weight_history_filename:
            self._weight_history_path = os.path.join(self._get_weight_history_dir(), str(weight_history_filename))

    def _save_checkpoint(self):
        super()._save_checkpoint()
        self._save_dynamic_reward_state()

    def _load_checkpoint(self):
        loaded = super()._load_checkpoint()
        if self.global_steps > 0:
            self._load_dynamic_reward_state()
        return loaded

    def _compute_flat_gradients(self, batch: DataProto) -> torch.Tensor:
        output = self.actor_rollout_wg.compute_gradients(batch)
        if output.batch is None or "flat_gradients" not in output.batch.keys():
            raise ValueError("Actor worker did not return `flat_gradients`.")
        return output.batch["flat_gradients"].reshape(-1).float().cpu()

    def _get_format_mask(self, reward_dict: RewardDict) -> torch.Tensor | None:
        """Returns a [batch_size] bool tensor: True where format passed. None if hard gating is off."""
        if not self.use_format_hard_gating:
            return None
        format_tensor = reward_dict.get("reward_tensor_format_score", None)
        if format_tensor is None:
            return None
        return format_tensor.sum(dim=-1) != 0

    def _apply_format_mask_to_final_reward(
        self, final_reward: torch.Tensor, format_mask: torch.Tensor
    ) -> torch.Tensor:
        """Zeros out final_reward for format-failing samples."""
        return final_reward * format_mask.float().to(final_reward.device).unsqueeze(-1)

    def _apply_format_mask_to_reward_dict(
        self, reward_dict: RewardDict, format_mask: torch.Tensor
    ) -> RewardDict:
        """Zeros out all individual reward tensors for format-failing samples."""
        mask = format_mask.float()
        masked = {}
        for key, tensor in reward_dict.items():
            if key.startswith("reward_tensor_"):
                masked[key] = tensor * mask.to(tensor.device).unsqueeze(-1)
            else:
                masked[key] = tensor
        return masked

    def run_reweight_stage(self, batch: DataProto, reward_dict: RewardDict | None = None) -> DynamicWeightOutput:
        reward_dict = self._compute_reward_dict(batch) if reward_dict is None else reward_dict
        self._validate_reward_dict(reward_dict, self.reward_names)

        self.alignment_step_counter += 1

        format_mask = self._get_format_mask(reward_dict)

        def _make_fast_return(reward_dict, format_mask):
            final_reward = self._aggregate_rewards(reward_dict, self.reward_names, self.reward_weights)
            if format_mask is not None:
                final_reward = self._apply_format_mask_to_final_reward(final_reward, format_mask)
            return DynamicWeightOutput(
                reward_dict=reward_dict,
                flat_grads={},
                alignment_matrix=torch.zeros(len(self.reward_names), len(self.reward_names)),
                raw_scores=torch.zeros(len(self.reward_names)),
                averaged_scores=None,
                updated_weights=self.reward_weights.clone(),
                final_reward=final_reward,
                weight_updated=False,
            )

        # Fast path: skip on non-alignment steps
        if self.alignment_step_counter % self.alignment_compute_steps != 0:
            return _make_fast_return(reward_dict, format_mask)

        # Hard gating: skip alignment if valid_ratio < min_valid_ratio
        if format_mask is not None:
            valid_ratio = format_mask.float().mean().item()
            if valid_ratio < self.min_valid_ratio:
                return _make_fast_return(reward_dict, format_mask)
            # Mask individual reward tensors so format-failing samples don't affect alignment
            reward_dict = self._apply_format_mask_to_reward_dict(reward_dict, format_mask)

        # Slow path: full gradient computation for alignment
        flat_grads: dict[str, torch.Tensor] = {}
        for reward_name in self.reward_names:
            reward_batch = deepcopy(batch)
            reward_tensor = reward_dict[f"reward_tensor_{reward_name}"]
            reward_batch.batch["token_level_rewards"] = reward_tensor
            reward_batch.batch["token_level_scores"] = reward_tensor
            reward_batch = self._compute_advantage_for_reward(reward_batch)
            flat_grads[reward_name] = self._compute_flat_gradients(reward_batch)

        flat_grad_list = [flat_grads[reward_name] for reward_name in self.reward_names]
        alignment_matrix = self._build_alignment_matrix(
            flat_grad_list,
            use_cosine_alignment=self.use_cosine_alignment,
        )
        raw_scores = self._compute_alignment_scores(
            alignment_matrix,
            self.alignment_indices,
        )

        self.scores_buffer += raw_scores.to(self.scores_buffer.device, dtype=self.scores_buffer.dtype)
        self.accumulation_steps += 1

        averaged_scores: torch.Tensor | None = None
        weight_updated = False
        if self.accumulation_steps % self.weight_accumulation_steps == 0:
            averaged_scores = self.scores_buffer / float(self.weight_accumulation_steps)
            effective_regularization = self.regularization_factor / float(self.alignment_compute_steps)
            self.reward_weights = self._update_reward_weights(
                self.reward_weights,
                averaged_scores,
                lr_t=self._get_current_actor_lr(),
                regularization_factor=effective_regularization,
            )
            self.scores_buffer.zero_()
            weight_updated = True

        final_reward = self._aggregate_rewards(
            reward_dict,
            self.reward_names,
            self.reward_weights,
        )
        if format_mask is not None:
            final_reward = self._apply_format_mask_to_final_reward(final_reward, format_mask)

        return DynamicWeightOutput(
            reward_dict=reward_dict,
            flat_grads=flat_grads,
            alignment_matrix=alignment_matrix,
            raw_scores=raw_scores,
            averaged_scores=averaged_scores,
            updated_weights=self.reward_weights.clone(),
            final_reward=final_reward,
            weight_updated=weight_updated,
        )

    def fit(self):
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self._get_weight_history_path()

        current_epoch = self.global_steps // len(self.train_dataloader)

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            ray_trainer_lib.pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = ray_trainer_lib.RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        progress_bar = ray_trainer_lib.tqdm(
            total=self.total_training_steps, initial=self.global_steps, desc="Training Progress"
        )

        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with ray_trainer_lib.marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                if "id" in batch.non_tensor_batch:
                    batch.non_tensor_batch["uid"] = batch.non_tensor_batch["id"]
                else:
                    batch.non_tensor_batch["uid"] = ray_trainer_lib.np.array(
                        [str(ray_trainer_lib.uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )

                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with ray_trainer_lib.marked_timer("step", timing_raw):
                    with ray_trainer_lib.marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == ray_trainer_lib.AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                        with ray_trainer_lib.marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                if not self.use_reward_loop:
                                    rm_scores = self.rm_wg.compute_rm_score(batch)
                                else:
                                    assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                    rm_scores = self.reward_loop_manager.compute_rm_score(batch)
                                batch = batch.union(rm_scores)

                            reward_baseline_tensor = self._compute_or_extract_reward(
                                batch, reward_fn=self.reward_fn, sum_reward=True
                            )

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))
                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output

                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = ray_trainer_lib.compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all

                    with ray_trainer_lib.marked_timer("reward", timing_raw, color="yellow"):
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            if not self.use_reward_loop:
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                            else:
                                assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                reward_tensor = self.reward_loop_manager.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        reward_result = self._compute_reward_output(batch)
                        reward_tensor = reward_result["reward_tensor"]
                        reward_dict = reward_result["reward_tensor_dict"]
                        reward_extra_infos_dict = reward_result.get("reward_extra_info", {})

                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:
                        with ray_trainer_lib.marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = ray_trainer_lib.agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        with ray_trainer_lib.marked_timer(str(ray_trainer_lib.Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with ray_trainer_lib.marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with ray_trainer_lib.marked_timer("adv", timing_raw, color="brown"):
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update(
                                {k: ray_trainer_lib.np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )
                        self._log_reward_extra_infos(metrics, reward_extra_infos_dict)

                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            metrics.update(is_metrics)

                        reweight_output = self.run_reweight_stage(batch, reward_dict=reward_dict)
                        self._log_dynamic_weight_metrics(metrics, reweight_output)
                        self._append_weight_history(reweight_output)
                        batch, kl_metrics = self._build_final_update_batch(batch, reweight_output.final_reward)
                        metrics.update(kl_metrics)

                    if self.use_critic:
                        with ray_trainer_lib.marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = ray_trainer_lib.reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with ray_trainer_lib.marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)
                        actor_output_metrics = ray_trainer_lib.reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with ray_trainer_lib.marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        self._last_val_metrics = val_metrics
                        self._last_val_metrics_step = self.global_steps
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                esi_close_to_expiration = ray_trainer_lib.should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with ray_trainer_lib.marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with ray_trainer_lib.marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                metrics.update(ray_trainer_lib.compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(ray_trainer_lib.compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(ray_trainer_lib.compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(ray_trainer_lib.compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))

                if isinstance(self.train_dataloader.sampler, ray_trainer_lib.AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    ray_trainer_lib.pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                if hasattr(self.train_dataset, "on_batch_end"):
                    self.train_dataset.on_batch_end(batch=batch)
