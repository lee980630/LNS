import json
import os
from typing import Any


LLM_JUDGE_PROMPT = """You are an expert evaluation system for a question answering chatbot.

You are given the following information:
- the query
- a generated answer
- a reference answer

Your task is to evaluate the correctness of the generated answer.

## Query
{query}

## Reference Answer
{reference_answer}

## Generated Answer
{generated_answer}

## Evaluation Guidelines
- Evaluate if the generated answer is semantically equivalent to the reference answer
- Consider semantic equivalence, not just exact string match
- If the core meaning is the same, judge it as correct even if the wording differs
- Be lenient with minor formatting differences (e.g., "$4.5B" vs "4.5 billion dollars")

## Scoring
Provide a score from 0.0 to 1.0:
- 1.0: Semantically equivalent (correct)
- 0.5-0.9: Partially correct
- 0.0: Incorrect or unrelated
"""

LLM_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number",
            "description": "Semantic correctness score from 0.0 (wrong) to 1.0 (correct)",
        }
    },
    "required": ["score"],
}

_GEMINI_CLIENT = None


def _parse_env_line(line: str):
    line = line.strip()
    if not line or line.startswith("#"):
        return None, None
    if "=" not in line:
        return None, None
    key, val = line.split("=", 1)
    key = key.strip()
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1]
    return key, val


def _load_env_fallback() -> None:
    keys_to_load = {"GEMINI_API_KEY", "GEMINI_MODEL", "GOOGLE_CLOUD_PROJECT"}
    if all(os.environ.get(k) for k in keys_to_load):
        return

    candidates = []
    project_dir = os.environ.get("PROJECT_DIR")
    if project_dir:
        candidates.append(os.path.join(project_dir, ".env"))
    candidates.append(os.path.join(os.getcwd(), ".env"))

    try:
        cur = os.path.abspath(os.path.dirname(__file__))
        for _ in range(6):
            candidates.append(os.path.join(cur, ".env"))
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    except Exception:
        pass

    for env_path in candidates:
        if not env_path or not os.path.isfile(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    key, val = _parse_env_line(line)
                    if not key or val is None:
                        continue
                    if key in keys_to_load and not os.environ.get(key):
                        os.environ[key] = val
        except Exception:
            continue
        break


def _get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        _load_env_fallback()
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        import google.generativeai as genai
    except Exception:
        return None

    genai.configure(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
    generation_config = {
        "response_mime_type": "application/json",
        "response_schema": LLM_RESPONSE_SCHEMA,
    }
    _GEMINI_CLIENT = genai.GenerativeModel(
        model_name=model_name,
        generation_config=generation_config,
    )
    return _GEMINI_CLIENT


def _parse_llm_score(text: str) -> float:
    try:
        result = json.loads(text)
        raw_score = result.get("score", 0.0)
        return max(0.0, min(1.0, float(raw_score)))
    except Exception:
        return 0.0


def _extract_answer_from_response(text: str) -> str | None:
    end_tag = "</answer>"
    start_tag = "<answer>"
    end_pos = text.rfind(end_tag)
    if end_pos == -1:
        return None
    start_pos = text.rfind(start_tag, 0, end_pos)
    if start_pos == -1:
        return None
    start_pos += len(start_tag)
    return text[start_pos:end_pos]


def compute_judge_reward(solution_str: str, ground_truth: str, extra_info: dict | None = None) -> dict[str, Any]:
    extra_info = extra_info or {}
    query = extra_info.get("question", "")
    generated_answer = _extract_answer_from_response(solution_str) or ""

    judge_score = 0.0
    judge_error = None
    judge_parse_ok = None
    judge_response_trunc = None
    client = _get_gemini_client()
    judge_model = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
    judge_api_key_set = bool(os.environ.get("GEMINI_API_KEY"))

    if client is None:
        judge_error = "no_client"
    else:
        prompt = LLM_JUDGE_PROMPT.format(
            query=query,
            generated_answer=generated_answer,
            reference_answer=ground_truth,
        )
        try:
            response = client.generate_content(prompt)
            response_text = getattr(response, "text", "") or ""
            judge_response_trunc = response_text[:200]
            try:
                json.loads(response_text)
                judge_parse_ok = True
            except Exception:
                judge_parse_ok = False
            judge_score = _parse_llm_score(response_text)
        except Exception as exc:
            judge_error = type(exc).__name__
            judge_score = 0.0

    return {
        "judge_score": float(judge_score),
        "judge_error": judge_error,
        "judge_model": judge_model,
        "judge_api_key_set": judge_api_key_set,
        "judge_parse_ok": judge_parse_ok,
        "judge_response_trunc": judge_response_trunc,
    }
