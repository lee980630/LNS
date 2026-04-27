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

    async def search(self, query: str, numeric_id: str | None) -> Any:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        request = _PendingSearchRequest(
            query=query,
            numeric_id=numeric_id,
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
            {"query": request.query, "request_idx": idx, "id": request.numeric_id}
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
        # 이미지 파일의 로컬 루트 경로 (config에서 상대 경로로 설정 가능)
        local_image_root = config.get("local_image_root", "./data/img")
        # 상대 경로면 프로젝트 루트 기준으로 절대 경로로 변환
        if local_image_root.startswith("./"):
            self.local_image_root = os.path.join(self.project_root, local_image_root[2:])
        else:
            self.local_image_root = local_image_root
        logger.info(
            "Initialized SearchTool with URL: %s, local_image_root: %s, micro_batch_enabled: %s, "
            "micro_batch_max_batch_size: %s, micro_batch_timeout_ms: %s",
            self.url,
            self.local_image_root,
            self.micro_batch_enabled,
            self.micro_batch_max_batch_size,
            self.micro_batch_timeout_ms,
        )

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

    def _resolve_local_image_path(self, image_path: str) -> str:
        clean_path = image_path.lstrip("./")
        for marker in ("data/img/", "corpus/img/", "corpus/image/", "img/", "image/"):
            if marker in clean_path:
                relative_part = clean_path.split(marker, 1)[1]
                return os.path.join(self.local_image_root, relative_part)
        return os.path.join(self.local_image_root, os.path.basename(clean_path))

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

        # sample_id에서 숫자만 추출 (예: "train_14" -> "14")
        numeric_id = sample_id.split("_")[-1] if sample_id else None

        max_retries = 3
        search_result = None
        for attempt in range(max_retries):
            try:
                search_result = await self._get_dispatcher().search(query=query, numeric_id=numeric_id)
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

            if search_result:
                text_content = self._format_results(search_result)

                if isinstance(search_result, dict) and 'results' in search_result:
                    existing_image_paths = set()
                    if agent_data:
                        existing_paths = agent_data.extra_fields.get('image_paths', [])
                        existing_image_paths = set(existing_paths)

                    for item in search_result['results']:
                        image_path = item.get('image_file')
                        if image_path:
                            final_path = self._resolve_local_image_path(image_path)

                            if final_path in existing_image_paths:
                                logger.debug(f"Skipping duplicate image: {final_path}")
                                continue

                            if os.path.exists(final_path):
                                try:
                                    img_obj = Image.open(final_path).convert("RGB")
                                    images_found.append(img_obj)
                                    image_paths_found.append(final_path)
                                    break
                                except Exception as e:
                                    logger.warning(f"Failed to load image {final_path}: {e}")

            if agent_data and image_paths_found:
                if 'image_paths' not in agent_data.extra_fields:
                    agent_data.extra_fields['image_paths'] = []
                agent_data.extra_fields['image_paths'].extend(image_paths_found)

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
