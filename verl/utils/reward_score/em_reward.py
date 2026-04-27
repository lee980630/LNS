import re
import string
from typing import Any


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _normalize_answer(text: Any) -> str:
    text = "" if text is None else str(text)
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _extract_frozen_answer(solution_str: str) -> str | None:
    matches = list(_ANSWER_RE.finditer(solution_str or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _extract_golden_answers(ground_truth: Any, extra_info: dict | None = None) -> list[str]:
    extra_info = extra_info or {}
    candidates = []

    if isinstance(ground_truth, dict):
        for key in ("target", "golden_answer", "golden_answers", "answer", "answers"):
            if key in ground_truth:
                candidates.extend(_to_list(ground_truth.get(key)))
    else:
        candidates.extend(_to_list(ground_truth))

    for key in ("golden_answer", "golden_answers", "answer", "answers", "target"):
        if key in extra_info:
            candidates.extend(_to_list(extra_info.get(key)))

    return [str(answer) for answer in candidates if str(answer).strip()]


def compute_em_reward(solution_str: str, ground_truth: Any, extra_info: dict | None = None) -> dict[str, Any]:
    frozen_answer = _extract_frozen_answer(solution_str)
    golden_answers = _extract_golden_answers(ground_truth, extra_info)

    normalized_frozen = _normalize_answer(frozen_answer)
    normalized_goldens = [_normalize_answer(answer) for answer in golden_answers]

    em_reward = 0.0
    if normalized_frozen and normalized_goldens:
        em_reward = 1.0 if normalized_frozen in normalized_goldens else 0.0

    return {
        "em_reward": float(em_reward),
        "frozen_answer": frozen_answer or "",
    }
