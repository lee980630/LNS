import json
import logging
import os
from typing import Any

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

logger = logging.getLogger(__name__)


class MemoryTool(BaseTool):
    def __init__(self, config: dict, tool_schema: Any):
        super().__init__(config, tool_schema)

    def _use_static_memory_mode(self) -> bool:
        return os.getenv("MEMORY_DYNAMIC", "TRUE") == "FALSE"

    def _latest_source(self, agent_data: Any) -> dict[str, str]:
        latest_source = agent_data.extra_fields.get("latest_source")
        if isinstance(latest_source, dict):
            return {
                "evidence_id": str(latest_source.get("evidence_id", "")),
                "crop_path": str(latest_source.get("crop_path", "")),
                "original_path": str(latest_source.get("original_path", "")),
            }

        image_paths = agent_data.extra_fields.get("image_paths", [])
        if image_paths:
            return {"evidence_id": "", "crop_path": "", "original_path": str(image_paths[-1])}
        return {}

    def _normalize_source_entries(self, source: Any) -> list[dict[str, Any]]:
        if isinstance(source, dict):
            return [dict(source)]
        if isinstance(source, list):
            return [dict(item) for item in source if isinstance(item, dict)]
        return []

    def _build_source_path_record(self, source_entry: dict[str, Any], latest_source: dict[str, str]) -> dict[str, Any]:
        record = {}
        for field in ("target", "entity", "value"):
            value = source_entry.get(field)
            if isinstance(value, str) and value.strip():
                record[field] = value

        if latest_source.get("crop_path"):
            record["crop_path"] = latest_source["crop_path"]
        if latest_source.get("original_path"):
            record["original_path"] = latest_source["original_path"]
        return record

    def _attach_source_paths(self, memory_state: dict[str, Any], agent_data: Any) -> dict[str, Any]:
        latest_source = self._latest_source(agent_data)
        source_entries = self._normalize_source_entries(memory_state.get("source"))

        existing_memory_state = agent_data.extra_fields.get("memory_state")
        existing_source_paths = []
        if isinstance(existing_memory_state, dict):
            value = existing_memory_state.get("source_paths")
            if isinstance(value, list):
                existing_source_paths = [dict(item) for item in value if isinstance(item, dict)]

        if not source_entries:
            memory_state["source_paths"] = []
            return memory_state

        source_paths = existing_source_paths[: len(source_entries)]
        if latest_source:
            for source_entry in source_entries[len(source_paths) :]:
                source_paths.append(self._build_source_path_record(source_entry, latest_source))

        memory_state["source_paths"] = source_paths

        return memory_state

    def _sanitize_memory_state(self, memory_state: Any) -> Any:
        if isinstance(memory_state, dict):
            sanitized = {}
            for key, value in memory_state.items():
                if key == "source_paths":
                    continue
                if key in {"original_path", "crop_path"}:
                    continue
                sanitized[key] = self._sanitize_memory_state(value)
            return sanitized
        if isinstance(memory_state, list):
            return [self._sanitize_memory_state(item) for item in memory_state]
        return memory_state

    def _attach_static_source_provenance(self, memory_state: dict[str, Any], agent_data: Any) -> dict[str, Any]:
        source_entries = self._normalize_source_entries(memory_state.get("source"))
        evidence_registry = agent_data.extra_fields.get("evidence_registry", {})

        enriched_source = []
        for source_entry in source_entries:
            enriched_entry = dict(source_entry)
            evidence_id = str(enriched_entry.get("evidence_id", "")).strip()
            if evidence_id:
                source_record = evidence_registry.get(evidence_id, {})
                if isinstance(source_record, dict):
                    if source_record.get("original_path"):
                        enriched_entry["original_path"] = str(source_record.get("original_path", ""))
                    if source_record.get("crop_path"):
                        enriched_entry["crop_path"] = str(source_record.get("crop_path", ""))
            enriched_source.append(enriched_entry)

        memory_state["source"] = enriched_source
        memory_state.pop("source_paths", None)
        return memory_state

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> ToolResponse:
        agent_data = kwargs.get("agent_data")
        if agent_data is None or not hasattr(agent_data, "extra_fields"):
            return ToolResponse(text="Error: agent_data is required to update memory_state.")

        memory_state = parameters if isinstance(parameters, dict) else {}
        if self._use_static_memory_mode():
            memory_state = self._attach_static_source_provenance(memory_state, agent_data)
        else:
            memory_state = self._attach_source_paths(memory_state, agent_data)
        axis2_guide = agent_data.extra_fields.get("axis2_guide")
        if axis2_guide and "guide" not in memory_state:
            memory_state["guide"] = axis2_guide
        agent_data.extra_fields["memory_state"] = memory_state

        memory_text = json.dumps(self._sanitize_memory_state(memory_state), ensure_ascii=False, indent=2)
        return ToolResponse(text=f"Memory was updated.\n\nMemory state:\n{memory_text}")
