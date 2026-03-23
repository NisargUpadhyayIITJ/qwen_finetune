"""Utilities for loading router SFT JSONL datasets with heterogeneous metadata."""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset


def load_router_dataset(dataset_path: str) -> Dataset:
    """Load a router JSONL file into a Dataset, normalizing metadata keys."""
    path = Path(dataset_path)
    rows: List[Dict[str, Any]] = []
    metadata_keys = set()

    with path.open() as f:
        for line in f:
            row = json.loads(line)
            metadata = row.get("metadata")
            if isinstance(metadata, dict):
                metadata_keys.update(metadata.keys())
            else:
                row["metadata"] = {}
            rows.append(row)

    normalized_keys = sorted(metadata_keys)
    for row in rows:
        metadata = row.get("metadata") or {}
        row["metadata"] = {key: metadata.get(key) for key in normalized_keys}

    return Dataset.from_list(rows)
