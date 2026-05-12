#!/usr/bin/env python3
"""Sample a semi-balanced 10k subset from lns_VDR_train.json."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_QUOTAS = {
    "direct_question": 4640,
    "infographic": 1685,
    "industry_document": 1408,
    "table_image": 1083,
    "screenshot": 1011,
    "manual": 155,
    "other_instruction": 18,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/rag/lns_VDR_train.json"),
        help="Path to the source VDR training dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/rag/lns_VDR_train_semibalanced_10k.json"),
        help="Path to the sampled dataset JSON file.",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("data/rag/lns_VDR_train_semibalanced_10k.meta.json"),
        help="Path to write sampling metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    return parser.parse_args()


def strip_question_prefix(text: str) -> str:
    prefix = "Question: "
    if text.startswith(prefix):
        return text[len(prefix) :]
    return text


def classify_bucket(example: dict) -> str:
    prompt = example["prompt"][0]["content"]
    question = strip_question_prefix(prompt)
    question_lower = question.lower()

    if not question.startswith("Instruct:"):
        return "direct_question"
    if "manual pages" in question_lower:
        return "manual"
    if "infographic" in question_lower:
        return "infographic"
    if "table image" in question_lower:
        return "table_image"
    if "screenshot image" in question_lower:
        return "screenshot"
    if "industry document" in question_lower:
        return "industry_document"
    return "other_instruction"


def load_dataset(path: Path) -> list[dict]:
    with path.open() as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}.")
    return data


def sample_dataset(
    data: list[dict],
    quotas: dict[str, int],
    seed: int,
) -> tuple[list[dict], dict[str, object]]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    source_counts = Counter()

    for index, example in enumerate(data):
        bucket = classify_bucket(example)
        grouped_indices[bucket].append(index)
        source_counts[bucket] += 1

    missing_buckets = set(quotas) - set(grouped_indices)
    if missing_buckets:
        raise ValueError(f"Missing buckets in source data: {sorted(missing_buckets)}")

    rng = random.Random(seed)
    sampled_indices: list[int] = []
    sampled_counts = Counter()

    for bucket, quota in quotas.items():
        available = grouped_indices[bucket]
        if len(available) < quota:
            raise ValueError(
                f"Bucket '{bucket}' has only {len(available)} examples, "
                f"but quota is {quota}."
            )
        chosen = rng.sample(available, quota)
        sampled_indices.extend(chosen)
        sampled_counts[bucket] = len(chosen)

    sampled_indices.sort()
    sampled_examples = [data[index] for index in sampled_indices]

    metadata = {
        "input_size": len(data),
        "output_size": len(sampled_examples),
        "seed": seed,
        "quotas": quotas,
        "source_counts": dict(source_counts),
        "sampled_counts": dict(sampled_counts),
    }
    return sampled_examples, metadata


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> None:
    args = parse_args()
    data = load_dataset(args.input)
    sampled_examples, metadata = sample_dataset(data, DEFAULT_QUOTAS, args.seed)
    write_json(args.output, sampled_examples)
    write_json(args.metadata_output, metadata)

    print(f"Wrote {metadata['output_size']} examples to {args.output}")
    print(f"Wrote metadata to {args.metadata_output}")
    for bucket, count in metadata["sampled_counts"].items():
        print(f"{bucket}: {count}")


if __name__ == "__main__":
    main()
