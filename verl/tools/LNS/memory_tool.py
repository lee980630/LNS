import json
import logging
from typing import Any

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

logger = logging.getLogger(__name__)


class MemoryTool(BaseTool):
    def __init__(self, config: dict, tool_schema: Any):
        super().__init__(config, tool_schema)

    def _latest_source(self, agent_data: Any) -> dict[str, str]:
        latest_source = agent_data.extra_fields.get("latest_source")
        if isinstance(latest_source, dict):
            return {
                "crop_path": str(latest_source.get("crop_path", "")),
                "original_path": str(latest_source.get("original_path", "")),
            }

        image_paths = agent_data.extra_fields.get("image_paths", [])
        if image_paths:
            return {"crop_path": "", "original_path": str(image_paths[-1])}
        return {}

    def _merge_source(self, source: Any, latest_source: dict[str, str]) -> Any:
        if not latest_source:
            return source

        if isinstance(source, dict):
            updated_source = dict(source)
            if "crop_path" not in updated_source and latest_source.get("crop_path"):
                updated_source["crop_path"] = latest_source["crop_path"]
            if "original_path" not in updated_source and latest_source.get("original_path"):
                updated_source["original_path"] = latest_source["original_path"]
            return updated_source

        return {
            "crop_path": latest_source.get("crop_path", ""),
            "original_path": latest_source.get("original_path", ""),
        }

    def _attach_source_paths(self, memory_state: dict[str, Any], agent_data: Any) -> dict[str, Any]:
        latest_source = self._latest_source(agent_data)
        if not latest_source:
            return memory_state

        source = memory_state.get("source")
        if isinstance(source, dict):
            memory_state["source"] = self._merge_source(source, latest_source)
        elif isinstance(source, list):
            memory_state["source"] = [
                self._merge_source(item, latest_source) if isinstance(item, dict) else item
                for item in source
            ]

        return memory_state

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> ToolResponse:
        agent_data = kwargs.get("agent_data")
        if agent_data is None or not hasattr(agent_data, "extra_fields"):
            return ToolResponse(text="Error: agent_data is required to update memory_state.")

        memory_state = parameters if isinstance(parameters, dict) else {}
        memory_state = self._attach_source_paths(memory_state, agent_data)
        agent_data.extra_fields["memory_state"] = memory_state

        memory_text = json.dumps(memory_state, ensure_ascii=False, indent=2)
        return ToolResponse(text=f"Memory was updated.\n\nMemory state:\n{memory_text}")
