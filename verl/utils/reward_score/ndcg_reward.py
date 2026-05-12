import json
import math
import os
from typing import Any, Iterable


def _dcg(relevance_scores: Iterable[int]) -> float:
    dcg_value = 0.0
    for i, relevance in enumerate(relevance_scores, start=1):
        dcg_value += (2**relevance - 1) / math.log2(i + 1)
    return dcg_value


def _ndcg(sorted_docs: list[str], golden_answer_list: list[str]) -> float:
    relevance_scores = [1 if doc in golden_answer_list else 0 for doc in sorted_docs]
    dcg_value = _dcg(relevance_scores)

    ideal_relevance_scores = [1] * len(golden_answer_list) + [0] * (
        max(len(sorted_docs) - len(golden_answer_list), 0)
    )
    idcg_value = _dcg(ideal_relevance_scores)
    if idcg_value == 0:
        return 0.0
    return dcg_value / idcg_value


def _to_list(value: Any) -> list:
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


def _normalize_doc_id(doc: Any) -> str:
    s = str(doc)
    return os.path.splitext(s)[0]


def _basename_no_ext(path: Any) -> str:
    p = str(path).rstrip("/")
    base = os.path.basename(p)
    return os.path.splitext(base)[0]


def _extract_retrieved(extra_info: dict) -> list[str]:
    for key in (
        "retrievaled_images",
        "retrieved_images",
        "retrievaled_image_paths",
        "retrieved_image_paths",
        "image_paths",
        "retrieved_documents",
    ):
        if key in extra_info:
            return _to_list(extra_info.get(key))
    return []


def extract_reference_docs(extra_info: dict) -> list[str]:
    reference_docs = extra_info.get("reference_documents")
    if reference_docs is None:
        reference_docs = extra_info.get("reference_page") or extra_info.get("reference_pages") or extra_info.get("pages")
    if reference_docs is not None:
        return [str(x) for x in _to_list(reference_docs)]

    file_name = extra_info.get("file_name") or extra_info.get("file") or extra_info.get("pdf_name")
    if not file_name:
        return []
    base = os.path.basename(str(file_name))
    if ".pdf" in base:
        stem = base.split(".pdf")[0]
    else:
        stem = os.path.splitext(base)[0]

    pages = extra_info.get("reference_page") or extra_info.get("reference_pages") or extra_info.get("pages")
    pages = _to_list(pages)
    return [f"{stem}_{page}" for page in pages]


def compute_ndcg_reward(extra_info: dict | None) -> dict[str, Any]:
    extra_info = extra_info or {}

    retrieved = _extract_retrieved(extra_info)
    retrieved_basenames = [_basename_no_ext(item) for item in retrieved]
    retrieved_norm = [_normalize_doc_id(x) for x in retrieved_basenames]

    seen: set[str] = set()
    retrieved_dedup = [x for x in retrieved_norm if not (x in seen or seen.add(x))]

    reference_raw = extract_reference_docs(extra_info)
    reference_norm = [_normalize_doc_id(x) for x in reference_raw]

    return {
        "ndcg": float(_ndcg(retrieved_dedup, reference_norm)),
        "retrieved_doc": json.dumps(retrieved_basenames, ensure_ascii=False),
        "golden_doc": json.dumps(reference_norm, ensure_ascii=False),
        "retrieved_count": len(retrieved_norm),
        "reference_count": len(reference_norm),
        "reference_raw": reference_raw,
    }
