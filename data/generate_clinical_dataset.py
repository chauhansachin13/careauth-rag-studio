"""CLI script to generate zero-leakage clinical prior-auth dataset splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ml.dataset import save_dataset_jsonl  # noqa: E402


def main() -> None:
    manifest = save_dataset_jsonl(PROJECT_ROOT / "data")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
