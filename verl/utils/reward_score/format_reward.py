import json
import os
import re
from typing import Any


_VALID_TOOL_NAMES = {"search", "bbox", "write"}
_VALID_AXIS2 = {"single", "multiple", "comparative"}
_ASSISTANT_TURN_RE = re.compile(r"<\|im_start\|>assistant(.*?)<\|im_end\|>", re.DOTALL)
_FALLBACK_TURN_RE = re.compile(
    r"(<reason>.*?</reason>\s*(?:<tool_call>.*?</tool_call>|<end>)|<answer>.*?</answer>)",
    re.DOTALL,
)
_ACTION_TURN_RE = re.compile(
    r"^<reason>\s*(.*?)\s*</reason>\s*(?:(?:<tool_call>\s*(.*?)\s*</tool_call>)|(<end>))\s*$",
    re.DOTALL,
)
_ANSWER_TURN_RE = re.compile(r"^<answer>.*?</answer>$", re.DOTALL)


def _extract_assistant_turns(solution_str: str) -> list[str]:
    assistant_turns = _ASSISTANT_TURN_RE.findall(solution_str)
    if assistant_turns:
        return [turn.strip() for turn in assistant_turns if turn.strip()]

    assistant_turns = _FALLBACK_TURN_RE.findall(solution_str)
    if assistant_turns:
        return [turn.strip() for turn in assistant_turns if turn.strip()]

    cleaned = solution_str.strip()
    return [cleaned] if cleaned else []


def _normalize_axis2(axis2: Any) -> str:
    axis = str(axis2 or "").strip().lower()
    return axis if axis in _VALID_AXIS2 else ""


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _validate_required_fields(item: dict[str, Any], required_keys: tuple[str, ...], path: str) -> tuple[bool, str | None]:
    for key in required_keys:
        if key not in item:
            return False, f"{path} missing {key}"
        if not _has_value(item.get(key)):
            return False, f"{path}.{key} is empty"
    return True, None


def _validate_source_object(value: Any, required_keys: tuple[str, ...], path: str) -> tuple[bool, str | None]:
    if not isinstance(value, dict):
        return False, f"{path} must be an object"
    return _validate_required_fields(value, required_keys, path)


def _validate_source_list(value: Any, required_keys: tuple[str, ...], path: str = "write.source") -> tuple[bool, str | None]:
    if not isinstance(value, list):
        return False, f"{path} must be a list"
    for idx, item in enumerate(value):
        ok, reason = _validate_source_object(item, required_keys, f"{path}[{idx}]")
        if not ok:
            return False, reason
    return True, None


def _validate_pending_target_list(value: Any, path: str = "write.target") -> tuple[bool, str | None]:
    if not isinstance(value, list):
        return False, f"{path} must be a list"
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            return False, f"{path}[{idx}] must be a non-empty string"
    return True, None


def _validate_pending_target_groups(value: Any, path: str = "write.target_groups") -> tuple[bool, str | None]:
    if not isinstance(value, list):
        return False, f"{path} must be a list"
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            return False, f"{path}[{idx}] must be an object"
        ok, reason = _validate_required_fields(item, ("entity",), f"{path}[{idx}]")
        if not ok:
            return False, reason
    return True, None


def _validate_single_write(arguments: dict[str, Any]) -> tuple[bool, str | None, bool]:
    target = arguments.get("target")
    if not isinstance(target, dict):
        return False, "write.target must be an object", False
    if target:
        ok, reason = _validate_required_fields(target, ("target",), "write.target")
        if not ok:
            return False, reason, False

    if "source" not in arguments:
        return False, "write.source is missing", False
    source = arguments.get("source")
    if source is not None:
        ok, reason = _validate_source_object(source, ("target", "value"), "write.source")
        if not ok:
            return False, reason, False

    return True, None, target == {}


def _validate_list_write(arguments: dict[str, Any]) -> tuple[bool, str | None, bool]:
    target = arguments.get("target")
    ok, reason = _validate_pending_target_list(target)
    if not ok:
        return False, reason, False

    ok, reason = _validate_source_list(arguments.get("source"), ("target", "value"))
    if not ok:
        return False, reason, False

    return True, None, target == []


def _validate_comparative_write(arguments: dict[str, Any]) -> tuple[bool, str | None, bool]:
    target_groups = arguments.get("target_groups")
    ok, reason = _validate_pending_target_groups(target_groups)
    if not ok:
        return False, reason, False

    ok, reason = _validate_source_list(arguments.get("source"), ("entity", "value"))
    if not ok:
        return False, reason, False

    return True, None, target_groups == []


def _validate_legacy_write_arguments(arguments: dict[str, Any], axis2: Any) -> tuple[bool, str | None, bool]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return False, "write.query must be a non-empty string", False

    axis = _normalize_axis2(axis2)
    if axis == "comparative":
        return _validate_comparative_write(arguments)
    if axis == "single":
        return _validate_single_write(arguments)
    return _validate_list_write(arguments)


def _validate_static_write_arguments(arguments: dict[str, Any]) -> tuple[bool, str | None, bool]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return False, "write.query must be a non-empty string", False

    ok, reason = _validate_pending_target_list(arguments.get("target"))
    if not ok:
        return False, reason, False

    ok, reason = _validate_source_list(arguments.get("source"), ("target", "fact", "evidence_id"))
    if not ok:
        return False, reason, False

    return True, None, arguments.get("target") == []


def _use_static_memory_mode() -> bool:
    return os.getenv("MEMORY_DYNAMIC", "TRUE") == "FALSE"


def _validate_tool_call(raw_tool_call: str, extra_info: dict) -> tuple[bool, str | None, str | None, bool]:
    try:
        parsed_tool_call = json.loads(raw_tool_call)
    except json.JSONDecodeError:
        return False, "tool_call JSON decode error", None, False

    if not isinstance(parsed_tool_call, dict):
        return False, "tool_call must be a JSON object", None, False

    tool_name = str(parsed_tool_call.get("name", "")).strip()
    if tool_name not in _VALID_TOOL_NAMES:
        return False, f"unknown tool_call name: {tool_name}", None, False

    arguments = parsed_tool_call.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return False, f"{tool_name}.arguments must be an object", tool_name, False

    if tool_name == "search":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return False, "search.query must be a non-empty string", tool_name, False
    elif tool_name == "bbox":
        bbox = arguments.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False, "bbox.bbox must be a list of four numbers", tool_name, False
        if not all(isinstance(coord, (int, float)) for coord in bbox):
            return False, "bbox.bbox contains non-number values", tool_name, False
    elif tool_name == "write":
        if _use_static_memory_mode():
            ok, reason, is_complete = _validate_static_write_arguments(arguments)
        else:
            ok, reason, is_complete = _validate_legacy_write_arguments(arguments, extra_info.get("axis2"))
        if not ok:
            return False, reason, tool_name, False
        return True, None, tool_name, is_complete

    return True, None, tool_name, False


def simple_format_checker(data_source, solution_str, ground_truth, extra_info):
    extra_info = extra_info or {}
    assistant_turns = _extract_assistant_turns(solution_str)

    action_turns = []
    answer_only_turns = []

    for i, turn in enumerate(assistant_turns):
        cleaned_turn = turn.strip()

        if _ANSWER_TURN_RE.fullmatch(cleaned_turn):
            answer_only_turns.append((i, cleaned_turn))
            continue

        match = _ACTION_TURN_RE.fullmatch(cleaned_turn)
        if not match:
            if "<answer>" in cleaned_turn or "</answer>" in cleaned_turn:
                return 0.0, f"Turn {i} contains malformed/mixed <answer> block"
            if "<reason>" not in cleaned_turn or "</reason>" not in cleaned_turn:
                return 0.0, f"Turn {i} missing <reason> block"
            return 0.0, f"Turn {i} malformed reason/action block"

        reason_text = match.group(1)
        raw_tool_call = match.group(2)
        end_tag = match.group(3)

        if not reason_text.strip():
            return 0.0, f"Turn {i} empty <reason> block"

        if end_tag:
            action_turns.append({"idx": i, "name": "end", "write_complete": False})
            continue

        ok, fail_reason, tool_name, write_complete = _validate_tool_call(raw_tool_call, extra_info)
        if not ok:
            return 0.0, f"Turn {i} {fail_reason}"

        action_turns.append({"idx": i, "name": tool_name, "write_complete": write_complete})

    if not action_turns:
        return 0.0, "No action turns found"

    if action_turns[0]["name"] != "write":
        return 0.0, "First action turn must be write"

    last_action = action_turns[-1]
    last_action_idx = last_action["idx"]
    if last_action["name"] != "end":
        return 0.0, "Last action turn missing <end>"

    previous_actions = action_turns[:-1]
    if not previous_actions or previous_actions[-1]["name"] != "write":
        return 0.0, "Turn before <end> must be write"
    if not previous_actions[-1]["write_complete"]:
        return 0.0, "Turn before <end> has unresolved targets"

    for idx, _turn in answer_only_turns:
        if idx < last_action_idx:
            return 0.0, "Answer block appears before end"

    return 1.0, None


def compute_format_reward(data_source, solution_str, ground_truth, extra_info=None) -> dict[str, Any]:
    score, fail_reason = simple_format_checker(data_source, solution_str, ground_truth, extra_info or {})
    return {
        "format_score": float(score),
        "format_fail_reason": fail_reason,
    }
