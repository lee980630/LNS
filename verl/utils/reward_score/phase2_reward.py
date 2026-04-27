import importlib.util
import os


def _load_function(module_filename: str, function_name: str):
    module_path = os.path.join(os.path.dirname(__file__), module_filename)
    spec = importlib.util.spec_from_file_location(f"_lns_{module_filename[:-3]}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load reward helper from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


compute_format_reward = _load_function("format_reward.py", "compute_format_reward")
compute_judge_reward = _load_function("judge_reward.py", "compute_judge_reward")
compute_em_reward = _load_function("em_reward.py", "compute_em_reward")
compute_ndcg_reward = _load_function("ndcg_reward.py", "compute_ndcg_reward")
compute_memory_reward = _load_function("memory_reward.py", "compute_memory_reward")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    extra_info = extra_info or {}

    format_info = compute_format_reward(data_source, solution_str, ground_truth, extra_info)
    judge_info = compute_judge_reward(solution_str, ground_truth, extra_info)
    em_info = compute_em_reward(solution_str, ground_truth, extra_info)
    ndcg_info = compute_ndcg_reward(extra_info)
    memory_info = compute_memory_reward(extra_info.get("memory_state"), ndcg_info["reference_raw"])

    format_score = float(format_info["format_score"])
    judge_score = float(judge_info["judge_score"])
    em_reward = float(em_info["em_reward"])
    accuracy = 0.5 * judge_score + 0.5 * em_reward
    ndcg_value = float(ndcg_info["ndcg"])
    memory_reward = float(memory_info["memory_reward"])

    score = 0.1 * format_score + 0.5 * accuracy + 0.2 * ndcg_value + 0.2 * memory_reward

    return {
        "score": float(score),
        "accuracy": float(accuracy),
        "judge_score": judge_score,
        "em_reward": em_reward,
        "memory_reward": memory_reward,
        "judge_error": judge_info["judge_error"],
        "judge_model": judge_info["judge_model"],
        "judge_api_key_set": judge_info["judge_api_key_set"],
        "judge_parse_ok": judge_info["judge_parse_ok"],
        "judge_response_trunc": judge_info["judge_response_trunc"],
        "format_score": format_score,
        "ndcg": ndcg_value,
        "format_fail_reason": format_info["format_fail_reason"],
        "retrieved_doc": ndcg_info["retrieved_doc"],
        "golden_doc": ndcg_info["golden_doc"],
        "retrieved_count": ndcg_info["retrieved_count"],
        "reference_count": ndcg_info["reference_count"],
    }
