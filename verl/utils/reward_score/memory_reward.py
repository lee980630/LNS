import os
import re
from typing import Any


_DOC_ID_RE = re.compile(r"(?<![\w.-])([A-Za-z0-9]+_\d+)(?:_crop_[A-Za-z0-9]+)?(?:\.(?:jpg|jpeg|png))?", re.I)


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


def _basename_no_ext(path: Any) -> str:
    p = str(path).rstrip("/")
    base = os.path.basename(p)
    return os.path.splitext(base)[0]


def _normalize_doc_id(doc: Any) -> str:
    s = str(doc)
    return os.path.splitext(s)[0]


def _doc_id_from_path(path: Any) -> str | None:
    if not path:
        return None
    stem = _basename_no_ext(path)
    if not stem:
        return None
    return _normalize_doc_id(stem)


def _doc_id_from_text(text: Any) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    match = _DOC_ID_RE.search(text)
    if not match:
        return None
    return _normalize_doc_id(match.group(1))


def _iter_source_entries(memory_state: Any) -> list[Any]:
    if not isinstance(memory_state, dict):
        return []

    source_paths = memory_state.get("source_paths")
    if isinstance(source_paths, list):
        return source_paths
    if isinstance(source_paths, dict):
        return [source_paths]

    source = memory_state.get("source")
    if isinstance(source, list):
        return source
    if isinstance(source, dict):
        return [source]
    if source:
        return [source]
    return []


def _source_entry_to_doc_id(source_entry: Any) -> str | None:
    if isinstance(source_entry, dict):
        doc_id = _doc_id_from_path(source_entry.get("original_path"))
        if doc_id:
            return doc_id

        doc_id = _doc_id_from_path(source_entry.get("crop_path"))
        if doc_id:
            return doc_id

        return _doc_id_from_text(source_entry.get("source"))

    return _doc_id_from_text(source_entry)


def extract_memory_source_docs(memory_state: Any) -> list[str]:
    docs = []
    for source_entry in _iter_source_entries(memory_state):
        doc_id = _source_entry_to_doc_id(source_entry)
        if doc_id:
            docs.append(doc_id)
    return sorted(set(docs))


def normalize_reference_docs(reference_docs: Any) -> list[str]:
    docs = []
    for doc in _to_list(reference_docs):
        doc_id = _doc_id_from_path(doc)
        if doc_id:
            docs.append(doc_id)
    return sorted(set(docs))


def compute_memory_reward(memory_state: Any, reference_docs: Any) -> dict[str, Any]:
    source_docs = extract_memory_source_docs(memory_state)
    golden_docs = normalize_reference_docs(reference_docs)

    source_set = set(source_docs)
    golden_set = set(golden_docs)
    matched = sorted(source_set & golden_set)

    precision = len(matched) / len(source_set) if source_set else 0.0
    recall = len(matched) / len(golden_set) if golden_set else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "memory_reward": float(f1),
        "memory_precision": float(precision),
        "memory_recall": float(recall),
        "memory_source_docs": source_docs,
        "memory_golden_docs": golden_docs,
        "memory_matched_docs": matched,
        "memory_source_count": len(source_docs),
        "memory_golden_count": len(golden_docs),
        "memory_matched_count": len(matched),
    }
