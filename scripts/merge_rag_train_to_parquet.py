#!/usr/bin/env python3
"""Merge selected LNS RAG training JSON files into one shuffled parquet dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "rag"

DEFAULT_INPUTS = [
    DATA_DIR / "lns_musique_train_filtered.json",
    DATA_DIR / "lns_VDR_train_filtered.json",
    DATA_DIR / "lns_hotpotqa_train_filtered.json",
    DATA_DIR / "lns_MADQA_train.json",
]
DEFAULT_OUTPUT = DATA_DIR / "lns_rag_mixed_train.parquet"
DEFAULT_METADATA_OUTPUT = DATA_DIR / "lns_rag_mixed_train.meta.json"
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        type=Path,
        help="Input JSON path. Repeat to override the default input list.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output parquet path.",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=DEFAULT_METADATA_OUTPUT,
        help="Output metadata JSON path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed used for shuffling.",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable row shuffling before parquet export.",
    )
    return parser.parse_args()


def _to_str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _to_list_of_str(values: Any) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list):
        return [str(values)]
    return [str(value) for value in values]


def _to_list_of_list_of_str(values: Any) -> list[list[str]]:
    if values is None:
        return []
    if not isinstance(values, list):
        return [[str(values)]]

    normalized: list[list[str]] = []
    for value in values:
        if isinstance(value, list):
            normalized.append([str(item) for item in value])
        else:
            normalized.append([str(value)])
    return normalized


def _normalize_prompt(prompt: Any) -> list[dict[str, str]]:
    if not isinstance(prompt, list):
        return []

    normalized: list[dict[str, str]] = []
    for message in prompt:
        if not isinstance(message, dict):
            continue
        normalized.append(
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
        )
    return normalized


def _strip_question_prefix(text: str) -> str:
    prefix = "Question: "
    if text.startswith(prefix):
        return text[len(prefix) :]
    return text


def _extract_question(row: dict[str, Any], prompt: list[dict[str, str]], extra_info: dict[str, Any]) -> str:
    if row.get("question") is not None:
        return str(row["question"])
    if extra_info.get("question") is not None:
        return str(extra_info["question"])
    if prompt:
        return _strip_question_prefix(prompt[0].get("content", ""))
    return ""


def _normalize_extra_info(
    row: dict[str, Any],
    question: str,
    answer: list[list[str]],
    page_titles: list[str],
    reference_page: list[str],
    type_value: str | None,
    level: str | None,
    image_dir: str | None,
    source_file: str,
) -> dict[str, Any]:
    raw_extra_info = row.get("extra_info") or {}
    if not isinstance(raw_extra_info, dict):
        raw_extra_info = {}

    return {
        "answer": answer,
        "domain": _to_str_or_none(raw_extra_info.get("domain")),
        "image_dir": image_dir,
        "index": raw_extra_info.get("index"),
        "level": level,
        "page_titles": page_titles,
        "question": question,
        "reference_page": reference_page,
        "sample_id": _to_str_or_none(raw_extra_info.get("sample_id")),
        "source_file": source_file,
        "split": _to_str_or_none(raw_extra_info.get("split")),
        "type": type_value,
    }


def normalize_row(row: dict[str, Any], source_file: str) -> dict[str, Any]:
    prompt = _normalize_prompt(row.get("prompt"))
    reward_model = row.get("reward_model") or {}
    if not isinstance(reward_model, dict):
        reward_model = {}

    answer = _to_list_of_list_of_str(row.get("answer"))
    if not answer:
        answer = _to_list_of_list_of_str((row.get("extra_info") or {}).get("answer"))
    if not answer:
        answer = _to_list_of_list_of_str(reward_model.get("ground_truth"))

    page_titles = _to_list_of_str(row.get("page_titles") or (row.get("extra_info") or {}).get("page_titles"))
    reference_page = _to_list_of_str(row.get("reference_page"))
    if not reference_page:
        reference_page = _to_list_of_str((row.get("extra_info") or {}).get("reference_page"))

    type_value = _to_str_or_none(row.get("type") or (row.get("extra_info") or {}).get("type"))
    level = _to_str_or_none(row.get("level") or (row.get("extra_info") or {}).get("level"))
    image_dir = _to_str_or_none(row.get("image_dir") or (row.get("extra_info") or {}).get("image_dir"))
    question = _extract_question(row, prompt, row.get("extra_info") or {})

    normalized_reward_model = {
        "ground_truth": _to_list_of_list_of_str(reward_model.get("ground_truth")),
        "style": _to_str_or_none(reward_model.get("style")) or "rule",
    }

    return {
        "id": str(row.get("id", "")),
        "question": question,
        "answer": answer,
        "type": type_value,
        "level": level,
        "image_dir": image_dir,
        "page_titles": page_titles,
        "reference_page": reference_page,
        "data_source": _to_str_or_none(row.get("data_source")) or "",
        "source_file": source_file,
        "prompt": prompt,
        "reward_model": normalized_reward_model,
        "extra_info": _normalize_extra_info(
            row=row,
            question=question,
            answer=answer,
            page_titles=page_titles,
            reference_page=reference_page,
            type_value=type_value,
            level=level,
            image_dir=image_dir,
            source_file=source_file,
        ),
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list in {path}, got {type(payload).__name__}.")
    return payload


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_table(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> pa.Table:
    table = pa.Table.from_pylist(rows)
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata[b"lns_metadata"] = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    return table.replace_schema_metadata(schema_metadata)


def main() -> None:
    args = parse_args()
    input_paths = args.inputs if args.inputs else DEFAULT_INPUTS

    combined_rows: list[dict[str, Any]] = []
    input_counts: dict[str, int] = {}
    input_data_sources: dict[str, dict[str, int]] = {}

    for path in input_paths:
        rows = load_rows(path)
        input_counts[path.name] = len(rows)
        input_data_sources[path.name] = dict(Counter(str(row.get("data_source", "")) for row in rows))
        combined_rows.extend(normalize_row(row, path.name) for row in rows)

    if not args.no_shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(combined_rows)

    data_source_counts = dict(Counter(row["data_source"] for row in combined_rows))
    source_file_counts = dict(Counter(row["source_file"] for row in combined_rows))
    type_counts = dict(Counter(row["type"] or "" for row in combined_rows))

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_files": [
            {
                "path": str(path),
                "name": path.name,
                "rows": input_counts[path.name],
                "sha256": file_sha256(path),
                "data_sources": input_data_sources[path.name],
            }
            for path in input_paths
        ],
        "output_file": str(args.output),
        "metadata_file": str(args.metadata_output),
        "output_rows": len(combined_rows),
        "seed": args.seed,
        "shuffled": not args.no_shuffle,
        "counts": {
            "by_source_file": source_file_counts,
            "by_data_source": data_source_counts,
            "by_type": type_counts,
        },
        "output_columns": [
            "id",
            "question",
            "answer",
            "type",
            "level",
            "image_dir",
            "page_titles",
            "reference_page",
            "data_source",
            "source_file",
            "prompt",
            "reward_model",
            "extra_info",
        ],
        "normalization": {
            "answer": "list[list[str]]",
            "page_titles": "list[str]",
            "reference_page": "list[str]",
            "reward_model.ground_truth": "list[list[str]]",
            "prompt": "list[{'role': str, 'content': str}]",
            "extra_info.answer": "list[list[str]]",
            "extra_info.reference_page": "list[str]",
            "missing_scalar_fields": None,
            "missing_list_fields": [],
        },
    }

    table = build_table(combined_rows, metadata)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.output, compression="snappy")

    metadata["parquet_sha256"] = file_sha256(args.output)
    metadata["parquet_schema"] = str(table.schema)
    write_json(args.metadata_output, metadata)

    print(f"Wrote {len(combined_rows):,} rows to {args.output}")
    print(f"Wrote metadata to {args.metadata_output}")
    print("Counts by source file:")
    for name, count in source_file_counts.items():
        print(f"  {name}: {count:,}")


if __name__ == "__main__":
    main()
