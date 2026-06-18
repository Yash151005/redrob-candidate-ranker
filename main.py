#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking System
CLI Entry Point — run with: python main.py

Processes 100K candidates and produces top 100 ranking in output/final_submission.csv
"""

import logging
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LOG_FORMAT, LOG_LEVEL, OUTPUT_DIR, SUBMISSION_CSV
from src.pipeline import Pipeline


def setup_logging() -> None:
    """Configure logging with timestamps."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "pipeline.log", mode="w", encoding="utf-8"),
        ],
    )


def main() -> None:
    """Main entry point for the ranking pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging()
    logger = logging.getLogger("main")

    logger.info("=" * 70)
    logger.info("REDROB INTELLIGENT CANDIDATE DISCOVERY & RANKING SYSTEM")
    logger.info("=" * 70)
    logger.info("Starting pipeline...")

    start_time = time.time()

    try:
        pipeline = Pipeline()
        output_path = pipeline.run()

        elapsed = time.time() - start_time
        logger.info("\n" + "=" * 70)
        logger.info("SUCCESS — Pipeline completed in %.2f seconds", elapsed)
        logger.info("Output: %s", output_path)
        logger.info("=" * 70)

        # Run official validator
        logger.info("\nRunning official validator...")
        try:
            validator_path = PROJECT_ROOT / "validate_submission.py"
            if validator_path.exists():
                # Import and run the validator
                import importlib.util
                spec = importlib.util.spec_from_file_location("validate_submission", str(validator_path))
                validator = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(validator)

                errors = validator.validate_submission(str(output_path))
                if errors:
                    logger.error("Official validation FAILED (%d errors):", len(errors))
                    for e in errors:
                        logger.error("  - %s", e)
                    sys.exit(1)
                else:
                    logger.info("Official validation PASSED ✓")
            else:
                logger.warning("Validator not found at %s", validator_path)
        except Exception as e:
            logger.error("Error running validator: %s", e)

        # Print summary
        stats = pipeline.stats
        print("\n" + "=" * 70)
        print("FINAL SUMMARY")
        print("=" * 70)
        print(f"Total time:          {elapsed:.2f}s")
        print(f"Candidates processed: {stats.get('total_processed', 0):,}")
        print(f"Honeypots detected:  {stats.get('honeypots_detected', 0)}")
        print(f"Output file:         {output_path}")
        print()

        final_ranking = stats.get("final_ranking", [])
        if final_ranking:
            print("Top 5 Candidates:")
            print("-" * 70)
            for r in final_ranking[:5]:
                raw = r.get("raw_candidate", {})
                profile = raw.get("profile", {})
                print(
                    f"  Rank {r['rank']:3d}: {r['candidate_id']} "
                    f"(score={r['score']:.4f}) — "
                    f"{profile.get('current_title', 'N/A')} at "
                    f"{profile.get('current_company', 'N/A')}"
                )
        print("=" * 70)

    except Exception as e:
        logger.exception("Pipeline failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
