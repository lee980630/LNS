import logging
import asyncio
import aiohttp
import os
import threading
import time
from dataclasses import dataclass
from PIL import Image
from typing import Any
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

logger = logging.getLogger(__name__)


@dataclass
class _PendingSearchRequest:
    query: str
    numeric_id: str | None
    data_source: str | None
    future: asyncio.Future[Any]
    enqueued_at: float


class _BatchingSearchDispatcher:
    def __init__(self, url: str, timeout: int, max_batch_size: int, batch_timeout_ms: int):
        self.url = url
        self.timeout = timeout
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_timeout_ms = max(0, int(batch_timeout_ms))
        self._lock = asyncio.Lock()
        self._pending: list[_PendingSearchRequest] = []
        self._flush_task: asyncio.Task[None] | None = None
        self._session: aiohttp.ClientSession | None = None

    async def search(self, query: str, numeric_id: str | None, data_source: str | None = None) -> Any:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        request = _PendingSearchRequest(
            query=query,
            numeric_id=numeric_id,
            data_source=data_source,
            future=future,
            enqueued_at=time.perf_counter(),
        )

        batch_to_flush: list[_PendingSearchRequest] | None = None
        flush_task_to_cancel: asyncio.Task[None] | None = None

        async with self._lock:
            self._pending.append(request)

            # For disabled batching (size=1 or timeout=0), flush immediately.
            if self.max_batch_size == 1 or self.batch_timeout_ms == 0:
                batch_to_flush = self._take_pending_locked()
            else:
                if len(self._pending) == 1:
                    self._flush_task = asyncio.create_task(self._flush_after_timeout())
                if len(self._pending) >= self.max_batch_size:
                    batch_to_flush = self._take_pending_locked()
                    flush_task_to_cancel = self._flush_task
                    self._flush_task = None

        if flush_task_to_cancel is not None:
            flush_task_to_cancel.cancel()

        if batch_to_flush:
            asyncio.create_task(self._flush_batch(batch_to_flush))

        return await future

    async def _flush_after_timeout(self) -> None:
        try:
            await asyncio.sleep(self.batch_timeout_ms / 1000.0)
        except asyncio.CancelledError:
            return

        batch_to_flush: list[_PendingSearchRequest] | None = None
        async with self._lock:
            if self._pending:
                batch_to_flush = self._take_pending_locked()
            self._flush_task = None

        if batch_to_flush:
            await self._flush_batch(batch_to_flush)

    def _take_pending_locked(self) -> list[_PendingSearchRequest]:
        batch = self._pending
        self._pending = []
        return batch

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _flush_batch(self, batch: list[_PendingSearchRequest]) -> None:
        payload = [
            {"query": request.query, "request_idx": idx, "id": request.numeric_id, "data_source": request.data_source}
            for idx, request in enumerate(batch)
        ]
        max_queue_wait_ms = max((time.perf_counter() - request.enqueued_at) * 1000.0 for request in batch)

        try:
            session = await self._get_session()
            async with session.post(self.url, json=payload, timeout=self.timeout) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Search API Error: {resp.status} - {error_text}")
                raw_results = await resp.json()

            ordered_results = self._order_results(raw_results, expected_size=len(batch))
            for request, result in zip(batch, ordered_results, strict=True):
                if not request.future.done():
                    request.future.set_result(result)

            logger.debug(
                "Flushed search micro-batch size=%d max_queue_wait_ms=%.2f url=%s",
                len(batch),
                max_queue_wait_ms,
                self.url,
            )
        except Exception as exc:
            if isinstance(exc, asyncio.TimeoutError):
                error_factory = lambda: asyncio.TimeoutError("Search request timed out.")
            else:
                error_factory = lambda: RuntimeError(str(exc))

            for request in batch:
                if not request.future.done():
                    request.future.set_exception(error_factory())

    def _order_results(self, raw_results: Any, expected_size: int) -> list[Any]:
        if not isinstance(raw_results, list):
            if expected_size == 1:
                return [raw_results]
            raise RuntimeError(
                f"Expected list response for search batch of size {expected_size}, "
                f"got {type(raw_results).__name__}"
            )

        ordered_results: list[Any | None] = [None] * expected_size
        fallback_results: list[Any] = []

        for idx, item in enumerate(raw_results):
            request_idx = item.get("request_idx") if isinstance(item, dict) else None
            if isinstance(request_idx, int) and 0 <= request_idx < expected_size and ordered_results[request_idx] is None:
                ordered_results[request_idx] = item
                continue

            if idx < expected_size:
                fallback_results.append(item)

        fallback_iter = iter(fallback_results)
        for idx in range(expected_size):
            if ordered_results[idx] is None:
                try:
                    ordered_results[idx] = next(fallback_iter)
                except StopIteration as stop_exc:
                    raise RuntimeError(
                        f"Search API returned {len(raw_results)} results for batch size {expected_size}"
                    ) from stop_exc

        return ordered_results


class SearchTool(BaseTool):
    _dispatcher_registry: dict[tuple[int, str, int, int, int], _BatchingSearchDispatcher] = {}
    _dispatcher_registry_lock = threading.Lock()

    def __init__(self, config: dict, tool_schema: Any):
        super().__init__(config, tool_schema)
        self.url = config.get("retrieval_service_url", "http://localhost:5002/search")
        self.timeout = config.get("timeout", 30)
        self.k = config.get("k", 5)
        self.allow_revisit_top_seen_page = self._coerce_bool(config.get("allow_revisit_top_seen_page", True))
        micro_batch_config = config.get("micro_batch", {})
        self.micro_batch_enabled = config.get("micro_batch_enabled", micro_batch_config.get("enabled", False))
        self.micro_batch_max_batch_size = config.get(
            "micro_batch_max_batch_size", micro_batch_config.get("max_batch_size", 4)
        )
        self.micro_batch_timeout_ms = config.get(
            "micro_batch_timeout_ms", micro_batch_config.get("batch_timeout_ms", 5)
        )
        # 프로젝트 루트 경로 계산 (search_tool.py 기준으로 상위 4단계)
        self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        logger.info(
            "Initialized SearchTool with URL: %s, allow_revisit_top_seen_page: %s, "
            "micro_batch_enabled: %s, micro_batch_max_batch_size: %s, micro_batch_timeout_ms: %s",
            self.url,
            self.allow_revisit_top_seen_page,
            self.micro_batch_enabled,
            self.micro_batch_max_batch_size,
            self.micro_batch_timeout_ms,
        )

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _get_dispatcher(self) -> _BatchingSearchDispatcher:
        loop = asyncio.get_running_loop()
        batch_size = self.micro_batch_max_batch_size if self.micro_batch_enabled else 1
        batch_timeout_ms = self.micro_batch_timeout_ms if self.micro_batch_enabled else 0
        dispatcher_key = (id(loop), self.url, int(self.timeout), int(batch_size), int(batch_timeout_ms))

        with self._dispatcher_registry_lock:
            dispatcher = self._dispatcher_registry.get(dispatcher_key)
            if dispatcher is None:
                dispatcher = _BatchingSearchDispatcher(
                    url=self.url,
                    timeout=self.timeout,
                    max_batch_size=batch_size,
                    batch_timeout_ms=batch_timeout_ms,
                )
                self._dispatcher_registry[dispatcher_key] = dispatcher
        return dispatcher

    def _resolve_local_image_path(self, image_path: str, is_validation: bool = False) -> str:
        if not image_path:
            return image_path

        if os.path.isabs(image_path):
            if os.path.exists(image_path):
                return image_path
            # Server returned its own absolute path; remap via the /data/ segment.
            normalized = image_path.replace("\\", "/")
            idx = normalized.find("/data/")
            if idx != -1:
                rel_path = normalized[idx + 1:]  # "data/..."
                resolved = os.path.normpath(os.path.join(self.project_root, rel_path))
                return self._try_alt_extensions(resolved)
            return image_path

        clean_path = str(image_path).replace("\\", "/")
        while clean_path.startswith("../"):
            clean_path = clean_path[3:]
        while clean_path.startswith("./"):
            clean_path = clean_path[2:]

        resolved = os.path.normpath(os.path.join(self.project_root, clean_path))
        return self._try_alt_extensions(resolved)

    def _try_alt_extensions(self, path: str) -> str:
        if os.path.exists(path):
            return path
        stem, ext = os.path.splitext(path)
        for alt_ext in (".png", ".jpg", ".jpeg"):
            if alt_ext != ext.lower():
                alt_path = stem + alt_ext
                if os.path.exists(alt_path):
                    return alt_path
        return path

    def _load_local_image(self, final_path: str) -> Image.Image | None:
        if not os.path.exists(final_path):
            return None
        try:
            return Image.open(final_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to load image {final_path}: {e}")
            return None

    def _register_search_evidence(self, agent_data: Any, image_path: str) -> str | None:
        if not agent_data or not hasattr(agent_data, "extra_fields"):
            return None

        extra_fields = agent_data.extra_fields
        next_evidence_id = int(extra_fields.get("next_evidence_id", 1))
        evidence_id = f"e{next_evidence_id}"
        extra_fields["next_evidence_id"] = next_evidence_id + 1

        source_record = {
            "evidence_id": evidence_id,
            "original_path": os.path.abspath(image_path),
            "crop_path": "",
        }
        extra_fields.setdefault("evidence_registry", {})[evidence_id] = source_record
        return evidence_id

    def _select_result_image(
        self,
        result_list: list[dict[str, Any]],
        existing_image_paths: set[str],
        is_validation: bool,
    ) -> tuple[Image.Image | None, str | None]:
        if self.allow_revisit_top_seen_page and result_list:
            top_image_path = result_list[0].get("image_file")
            if top_image_path:
                final_path = self._resolve_local_image_path(top_image_path, is_validation=is_validation)
                if final_path in existing_image_paths:
                    img_obj = self._load_local_image(final_path)
                    if img_obj is not None:
                        return img_obj, final_path

        for item in result_list:
            image_path = item.get("image_file")
            if not image_path:
                continue

            final_path = self._resolve_local_image_path(image_path, is_validation=is_validation)
            if final_path in existing_image_paths:
                logger.debug(f"Skipping duplicate image: {final_path}")
                continue

            img_obj = self._load_local_image(final_path)
            if img_obj is not None:
                return img_obj, final_path

        return None, None

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> ToolResponse:
        agent_data = kwargs.get('agent_data')
        query = parameters.get('query')

        # Extract sample_id from agent_data (original dataset id like "train_14")
        # This is REQUIRED - the search server needs the dataset id to find relevant documents
        sample_id = None
        if agent_data and hasattr(agent_data, 'sample_id'):
            sample_id = agent_data.sample_id

        if sample_id is None:
            error_msg = (
                "CRITICAL: sample_id is None! "
                "The data pipeline failed to pass the original dataset id (e.g., 'train_14'). "
                "Check: 1) ray_trainer.py uid assignment, 2) tool_agent_loop.py kwargs extraction"
            )
            logger.error(f"🚨 {error_msg}")
            raise ValueError(error_msg)

        # sample_id를 원본 그대로 전달 (예: "train_14", "validation_34")
        numeric_id = sample_id

        # data_source로 train/validation 구분 (예: "slidevqa_val" → validation)
        data_source = None
        if agent_data and hasattr(agent_data, 'extra_fields'):
            data_source = agent_data.extra_fields.get('data_source')
        is_validation = (data_source == "slidevqa_val")

        max_retries = 3
        search_result = None
        for attempt in range(max_retries):
            try:
                search_result = await self._get_dispatcher().search(query=query, numeric_id=numeric_id, data_source=data_source)
                break
            except asyncio.TimeoutError:
                if attempt < max_retries - 1:
                    wait = 0.5 * (attempt + 1)
                    logger.warning(f"Search API Timeout (attempt {attempt + 1}/{max_retries}) for query: {query}, retrying in {wait}s")
                    await asyncio.sleep(wait)
                else:
                    logger.warning(f"Search API Timeout for query: {query}")
                    return ToolResponse(text="Error: Search request timed out.")
            except Exception as e:
                logger.error(f"Search Tool Exception: {e}", exc_info=True)
                return ToolResponse(text=f"Error: An unexpected error occurred. {str(e)}")

        try:
            text_content = "No search results found."
            images_found = []
            image_paths_found = []
            evidence_id = None

            if search_result:
                text_content = self._format_results(search_result)

                if isinstance(search_result, dict) and 'results' in search_result:
                    existing_image_paths = set()
                    if agent_data:
                        existing_paths = agent_data.extra_fields.get('image_paths', [])
                        existing_image_paths = set(existing_paths)

                    img_obj, final_path = self._select_result_image(
                        search_result['results'],
                        existing_image_paths,
                        is_validation,
                    )
                    if img_obj is not None and final_path is not None:
                        images_found.append(img_obj)
                        image_paths_found.append(final_path)

            if agent_data and image_paths_found:
                if 'image_paths' not in agent_data.extra_fields:
                    agent_data.extra_fields['image_paths'] = []
                agent_data.extra_fields['image_paths'].extend(image_paths_found)
                evidence_id = self._register_search_evidence(agent_data, image_paths_found[-1])

            if evidence_id:
                text_content = f"{text_content}\nevidence_id: {evidence_id}"

            return ToolResponse(
                text=text_content,
                image=images_found
            )

        except Exception as e:
            logger.error(f"Search Tool Exception: {e}", exc_info=True)
            return ToolResponse(text=f"Error: An unexpected error occurred. {str(e)}")

    def _format_results(self, result_data: Any) -> str:
        """Format search results for model consumption."""
        if isinstance(result_data, dict) and 'results' in result_data:
            result_list = result_data['results']
            snippets = []
            for idx, item in enumerate(result_list[:self.k]):
                # Extract image filename from path (e.g., "./data/img/14_18.jpg" -> "14_18.jpg")
                image_file = item.get("image_file", "")
                if image_file:
                    image_name = os.path.basename(image_file)
                    snippets.append(f"[{idx+1}] {image_name}")
                else:
                    # Fallback to text/snippet if no image
                    content = item.get("text", item.get("snippet", str(item)))
                    snippets.append(f"[{idx+1}] {content}")
            return "\n".join(snippets)
        return str(result_data)
