import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


PROMPT_DIR = Path(__file__).resolve().parent / "prompt"

AXIS1_PROMPTS = {
    "factoid": "axis1_factoid.txt",
    "numeric": "axis1_numeric.txt",
    "entity": "axis1_entity.txt",
}

AXIS2_PROMPTS = {
    "single": "axis2_single.txt",
    "multiple": "axis2_multiple.txt",
    "comparative": "axis2_comparative.txt",
}

MEMORY_PROMPTS = {
    "": "mem_base_prompt.txt",
    "single": "mem_single_prompt.txt",
    "multiple": "mem_multiple_prompt.txt",
    "comparative": "mem_comparative_prompt.txt",
}

AXIS_CLASSIFIER_TEMPLATE = """You are a question classifier.

Classify the question into:
- axis1: factoid | numeric | entity
- axis2: single | multiple | comparative

Axis1:
- factoid: asks for a short factual answer such as a name, date, location, or phrase.
- numeric: asks for a number, percentage, amount, count, or measurement.
- entity: asks to identify one or more entities.

Axis2:
- single: asks for one target.
- multiple: asks for multiple target slots.
- comparative: asks to compare entities, values, or conditions.

If you cannot decide an axis, use an empty string for that axis.

Return only one tool call:
<tool_call>
{{"name": "select_axis", "arguments": {{"axis1": "...", "axis2": "..."}}}}
</tool_call>

Question:
{question}"""

AXIS_CLASSIFIER_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "select_axis",
            "description": "Select axis labels for an LNS question before rollout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "axis1": {
                        "type": "string",
                        "description": "One of: factoid, numeric, entity. Use an empty string if undecidable.",
                    },
                    "axis2": {
                        "type": "string",
                        "description": "One of: single, multiple, comparative. Use an empty string if undecidable.",
                    },
                },
                "required": ["axis1", "axis2"],
            },
        },
    }
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


@lru_cache(maxsize=None)
def _read_prompt(filename: str) -> str:
    return (PROMPT_DIR / filename).read_text(encoding="utf-8").strip()


def _normalize_axis(value: Any, allowed: set[str]) -> str:
    if value is None:
        return ""
    label = str(value).strip().lower()
    if label in allowed:
        return label
    return ""


def normalize_axis1(axis1: Any) -> str:
    return _normalize_axis(axis1, set(AXIS1_PROMPTS))


def normalize_axis2(axis2: Any) -> str:
    return _normalize_axis(axis2, set(AXIS2_PROMPTS))


def build_axis_classifier_messages(question: str) -> list[dict[str, str]]:
    question = str(question).strip()
    if not question:
        raise ValueError("question must be provided for axis classification")
    return [{"role": "system", "content": AXIS_CLASSIFIER_TEMPLATE.format(question=question)}]


def parse_axis_response(text: str) -> tuple[str, str]:
    if not text:
        return "", ""

    match = _TOOL_CALL_RE.search(text)
    payload = match.group(1).strip() if match else text.strip()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        json_match = _JSON_OBJECT_RE.search(payload)
        if json_match is None:
            return "", ""
        try:
            data = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            return "", ""

    if not isinstance(data, dict):
        return "", ""

    if data.get("name") == "select_axis" and isinstance(data.get("arguments"), dict):
        data = data["arguments"]

    axis1 = normalize_axis1(data.get("axis1"))
    axis2 = normalize_axis2(data.get("axis2"))
    return axis1, axis2


def _select_axis1_prompt(axis1: str) -> str:
    axis1 = normalize_axis1(axis1)
    if not axis1:
        return ""
    return _read_prompt(AXIS1_PROMPTS[axis1])


def _select_axis2_prompt(axis2: str) -> str:
    axis2 = normalize_axis2(axis2)
    if not axis2:
        return ""
    return _read_prompt(AXIS2_PROMPTS[axis2])


def _select_memory_prompt(axis2: str) -> str:
    axis2 = normalize_axis2(axis2)
    return _read_prompt(MEMORY_PROMPTS[axis2])


def _format_memory_state(memory_state: Any) -> str:
    if memory_state is None:
        return ""
    if isinstance(memory_state, str):
        return memory_state.strip()
    return json.dumps(memory_state, ensure_ascii=False, indent=2)


def build_lns_messages(
    *,
    question: str,
    axis1: str = "",
    axis2: str = "",
    memory_state: Any = None,
) -> list[dict[str, str]]:
    question = str(question).strip()
    if not question:
        raise ValueError("question must be provided for LNS prompt building")

    axis1 = normalize_axis1(axis1)
    axis2 = normalize_axis2(axis2)

    axis_fragments = "\n\n".join(
        part for part in [_select_axis1_prompt(axis1), _select_axis2_prompt(axis2)] if part
    )
    user_sections = [f"Question:\n{question}"]
    if axis_fragments:
        user_sections.append(axis_fragments)
    user_sections.append(f"Memory:\n{_select_memory_prompt(axis2)}")

    memory_state_text = _format_memory_state(memory_state)
    if memory_state_text:
        user_sections.append(f"Memory state:\n{memory_state_text}")

    return [
        {"role": "system", "content": _read_prompt("base_prompt.txt")},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]
