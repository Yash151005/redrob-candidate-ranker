"""
Submission Generator — writes output/final_submission.csv in the exact format
required by validate_submission.py.
"""

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List

from src.config import OUTPUT_DIR, SUBMISSION_CSV

logger = logging.getLogger(__name__)


class SubmissionGenerator:
    """Generates the final submission CSV file."""

    def __init__(self):
        logger.info("SubmissionGenerator initialized")

    def generate(
        self,
        ranked_results: List[Dict[str, Any]],
        reasonings: List[str],
        output_path: Path = SUBMISSION_CSV,
    ) -> Path:
        """Write the final submission CSV.

        Args:
            ranked_results: List of dicts with candidate_id, rank, score.
            reasonings: List of reasoning strings (same order as ranked_results).
            output_path: Output file path.

        Returns:
            Path to the generated CSV file.
        """
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Validate we have exactly 100 results
        if len(ranked_results) != 100:
            logger.warning("Expected 100 results, got %d. Adjusting.", len(ranked_results))

        # Ensure strictly descending scores
        for i in range(1, len(ranked_results)):
            if ranked_results[i]["score"] >= ranked_results[i - 1]["score"]:
                ranked_results[i]["score"] = round(
                    ranked_results[i - 1]["score"] - 0.0001, 4
                )

        # Write CSV
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])

            for i, result in enumerate(ranked_results[:100]):
                cid = result["candidate_id"]
                rank = result["rank"]
                score = f"{result['score']:.4f}"

                reasoning = reasonings[i] if i < len(reasonings) else ""
                # Clean reasoning for CSV safety
                reasoning = reasoning.replace('"', "'").replace("\n", " ").strip()

                writer.writerow([cid, rank, score, reasoning])

        logger.info("Submission written to %s (%d rows)", output_path, min(len(ranked_results), 100))
        return output_path

    def validate_output(self, output_path: Path = SUBMISSION_CSV) -> List[str]:
        """Run basic validation on the output file.

        Args:
            output_path: Path to CSV file.

        Returns:
            List of validation errors (empty = valid).
        """
        errors = []

        if not output_path.exists():
            errors.append(f"Output file not found: {output_path}")
            return errors

        with open(output_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)

            if header != ["candidate_id", "rank", "score", "reasoning"]:
                errors.append(f"Invalid header: {header}")

            rows = list(reader)
            non_empty = [r for r in rows if any(c.strip() for c in r)]

            if len(non_empty) != 100:
                errors.append(f"Expected 100 data rows, found {len(non_empty)}")

            seen_ids = set()
            seen_ranks = set()
            prev_score = float("inf")

            for i, row in enumerate(non_empty):
                if len(row) != 4:
                    errors.append(f"Row {i + 2}: expected 4 columns, got {len(row)}")
                    continue

                cid, rank_s, score_s, reasoning = row

                if cid in seen_ids:
                    errors.append(f"Row {i + 2}: duplicate candidate_id {cid}")
                seen_ids.add(cid)

                try:
                    rank = int(rank_s)
                    if rank in seen_ranks:
                        errors.append(f"Row {i + 2}: duplicate rank {rank}")
                    seen_ranks.add(rank)
                except ValueError:
                    errors.append(f"Row {i + 2}: invalid rank {rank_s}")

                try:
                    score = float(score_s)
                    if score >= prev_score and i > 0:
                        errors.append(f"Row {i + 2}: score {score} >= prev {prev_score}")
                    prev_score = score
                except ValueError:
                    errors.append(f"Row {i + 2}: invalid score {score_s}")

        return errors
