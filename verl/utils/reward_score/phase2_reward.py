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
    ndcg_value = float(ndcg_info["ndcg"])
    memory_reward     = float(memory_info["memory_reward"])
    memory_precision  = float(memory_info["memory_precision"])
    memory_recall     = float(memory_info["memory_recall"])

    w_fmt   = float(os.environ.get("REWARD_W_FORMAT", 0.25))
    w_judge = float(os.environ.get("REWARD_W_JUDGE",  0.25))
    w_ndcg  = float(os.environ.get("REWARD_W_NDCG",   0.25))
    w_mem   = float(os.environ.get("REWARD_W_MEMORY",  0.25))
    
    #score = w_fmt * format_score + w_judge * judge_score + w_ndcg * ndcg_value + w_mem * memory_reward
    #format hard gatinig
    if format_score == 0:
        score = 0.0
    else:
        score = w_fmt * format_score + w_judge * judge_score + w_ndcg * ndcg_value + w_mem * memory_reward

    return {
        "score": float(score),
        "judge_score": judge_score,
        "em_reward": em_reward,
        "memory_reward": memory_reward,
        "memory_precision": memory_precision,
        "memory_recall": memory_recall,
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
