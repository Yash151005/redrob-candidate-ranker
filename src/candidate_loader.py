"""
Candidate Loader — streams candidates.jsonl efficiently.
Supports both plain .jsonl and gzipped .jsonl.gz files.
Never loads all 100K candidates into RAM at once.
"""

import gzip
import json
import logging
from pathlib import Path
from typing import Dict, Generator, List, Optional

from src.config import CANDIDATES_FILE, CANDIDATES_GZ_FILE, BATCH_SIZE

logger = logging.getLogger(__name__)


def stream_candidates(filepath: Optional[Path] = None) -> Generator[Dict, None, None]:
    """Stream candidates one-by-one from JSONL file.

    Args:
        filepath: Path to candidates file. Auto-detects .jsonl vs .jsonl.gz.

    Yields:
        Dict representing a single candidate record.
    """
    if filepath is None:
        if CANDIDATES_FILE.exists():
            filepath = CANDIDATES_FILE
        elif CANDIDATES_GZ_FILE.exists():
            filepath = CANDIDATES_GZ_FILE
        else:
            raise FileNotFoundError(
                f"No candidates file found at {CANDIDATES_FILE} or {CANDIDATES_GZ_FILE}"
            )

    logger.info("Streaming candidates from %s", filepath)
    count = 0
    errors = 0

    opener = gzip.open if str(filepath).endswith(".gz") else open

    with opener(filepath, "rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
                count += 1
                yield candidate
            except json.JSONDecodeError as e:
                errors += 1
                if errors <= 5:
                    logger.warning("JSON parse error at line %d: %s", line_num, e)

    logger.info("Streamed %d candidates (%d parse errors)", count, errors)


def stream_batches(
    filepath: Optional[Path] = None, batch_size: int = BATCH_SIZE
) -> Generator[List[Dict], None, None]:
    """Stream candidates in batches for efficient processing.

    Args:
        filepath: Path to candidates file.
        batch_size: Number of candidates per batch.

    Yields:
        List of candidate dicts (batch).
    """
    batch: List[Dict] = []
    for candidate in stream_candidates(filepath):
        batch.append(candidate)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def count_candidates(filepath: Optional[Path] = None) -> int:
    """Count total candidates without loading all into memory.

    Args:
        filepath: Path to candidates file.

    Returns:
        Total number of valid candidate records.
    """
    return sum(1 for _ in stream_candidates(filepath))


def load_sample_candidates(filepath: Optional[Path] = None, n: int = 5) -> List[Dict]:
    """Load a small sample of candidates for inspection.

    Args:
        filepath: Path to candidates file.
        n: Number of candidates to load.

    Returns:
        List of candidate dicts.
    """
    sample = []
    for candidate in stream_candidates(filepath):
        sample.append(candidate)
        if len(sample) >= n:
            break
    return sample
