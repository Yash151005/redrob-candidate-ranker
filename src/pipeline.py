"""
Pipeline — orchestrates all modules end-to-end.
Stage 1: Fast scoring of all 100K candidates.
Stage 2: Deep scoring of top 500 with semantic matching.
Final: Top 100 with reasoning generation.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from src.config import (
    CANDIDATES_FILE, JD_FILE, OUTPUT_DIR, SUBMISSION_CSV,
    TOP_N_STAGE1, TOP_N_FINAL, SEMANTIC_MODEL_NAME, REPORT_FILE,
)
from src.candidate_loader import stream_candidates, stream_batches
from src.jd_parser import JDParser
from src.feature_engineering import FeatureEngineering
from src.semantic_matcher import SemanticMatcher
from src.scoring_engine import ScoringEngine
from src.ranking_engine import RankingEngine
from src.reasoning_generator import ReasoningGenerator
from src.submission_generator import SubmissionGenerator

logger = logging.getLogger(__name__)


class Pipeline:
    """End-to-end candidate ranking pipeline."""

    def __init__(self):
        self.jd_parser = JDParser()
        self.feature_eng = FeatureEngineering()
        self.semantic_matcher = SemanticMatcher(SEMANTIC_MODEL_NAME)
        self.scoring_engine = ScoringEngine()
        self.ranking_engine = RankingEngine()
        self.reasoning_gen = ReasoningGenerator()
        self.submission_gen = SubmissionGenerator()

        self.stats: Dict[str, Any] = {}
        logger.info("Pipeline initialized with all modules")

    def run(
        self,
        candidates_path: Optional[Path] = None,
        jd_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        progress_callback=None,
    ) -> Path:
        """Run the complete ranking pipeline.

        Args:
            candidates_path: Path to candidates.jsonl (or .jsonl.gz).
            jd_path: Path to job_description.docx.
            output_path: Path for output CSV.
            progress_callback: Optional callable(current, total, message) for UI updates.

        Returns:
            Path to generated submission CSV.
        """
        total_start = time.time()
        candidates_path = candidates_path or CANDIDATES_FILE
        jd_path = jd_path or JD_FILE
        output_path = output_path or SUBMISSION_CSV

        logger.info("=" * 70)
        logger.info("REDROB CANDIDATE RANKING PIPELINE")
        logger.info("=" * 70)

        # ── Step 1: Parse JD ──────────────────────────────────────────────
        logger.info("Step 1: Parsing Job Description")
        step_start = time.time()
        parsed_jd = self.jd_parser.parse(jd_path)
        jd_texts = self.jd_parser.get_jd_embedding_texts(parsed_jd)
        self.stats["jd_parse_time"] = time.time() - step_start
        logger.info("JD parsed in %.2fs", self.stats["jd_parse_time"])

        # ── Step 2: Stage 1 — Fast scoring all candidates ────────────────
        logger.info("Step 2: Stage 1 — Fast scoring all candidates")
        step_start = time.time()

        scored_candidates: List[Tuple[str, float, Dict[str, Any], Dict]] = []
        total_processed = 0
        honeypots_detected = 0

        for i, candidate in enumerate(tqdm(
            stream_candidates(candidates_path),
            desc="Stage 1 scoring",
            total=100000,
            unit="cand",
        )):
            if progress_callback and i % 1000 == 0:
                progress_callback(i, 100000, "Processing candidates... [Stage 1]")

            cid = candidate.get("candidate_id", "unknown")

            # Compute features
            features = self.feature_eng.compute_all_features(candidate)

            # Compute Stage 1 score
            stage1_score = self.scoring_engine.compute_stage1_score(features)

            if features.get("is_honeypot", False):
                honeypots_detected += 1

            scored_candidates.append((cid, stage1_score, features, candidate))
            total_processed += 1

        self.stats["stage1_time"] = time.time() - step_start
        self.stats["total_processed"] = total_processed
        self.stats["honeypots_detected"] = honeypots_detected
        logger.info(
            "Stage 1 complete: %d candidates in %.2fs (%.0f cand/sec), %d honeypots detected",
            total_processed, self.stats["stage1_time"],
            total_processed / max(self.stats["stage1_time"], 0.01),
            honeypots_detected,
        )

        # ── Step 3: Select top N for Stage 2 ─────────────────────────────
        logger.info("Step 3: Selecting top %d for Stage 2", TOP_N_STAGE1)
        step_start = time.time()

        ranked_stage1 = self.ranking_engine.stage1_rank(
            [(cid, s, f) for cid, s, f, _ in scored_candidates]
        )

        # Get top N with their raw candidate data
        top_n_ids = set(cid for cid, _, _ in ranked_stage1[:TOP_N_STAGE1])
        top_n_with_raw = []
        for cid, score, features, raw in scored_candidates:
            if cid in top_n_ids:
                top_n_with_raw.append((cid, score, features, raw))

        # Sort by stage1 score
        top_n_with_raw.sort(key=lambda x: x[1], reverse=True)
        top_n_with_raw = top_n_with_raw[:TOP_N_STAGE1]

        self.stats["stage1_select_time"] = time.time() - step_start
        logger.info("Selected top %d candidates", len(top_n_with_raw))

        # ── Step 4: Stage 2 — Semantic scoring ───────────────────────────
        logger.info("Step 4: Stage 2 — Semantic scoring top %d candidates", len(top_n_with_raw))
        step_start = time.time()

        # Pre-compute JD embeddings
        self.semantic_matcher.precompute_jd_embeddings(jd_texts)

        # Batch compute semantic features
        raw_candidates_for_semantic = [raw for _, _, _, raw in top_n_with_raw]
        semantic_features_list = self.semantic_matcher.batch_compute_semantic_features(
            raw_candidates_for_semantic
        )

        # Compute Stage 2 scores
        stage2_results = []
        for i, (cid, s1_score, features, raw) in enumerate(top_n_with_raw):
            sem_features = semantic_features_list[i]
            # Merge semantic features into features dict
            features.update(sem_features)

            stage2_score = self.scoring_engine.compute_stage2_score(features, sem_features)
            stage2_results.append((cid, stage2_score, features, raw))

        self.stats["stage2_time"] = time.time() - step_start
        logger.info("Stage 2 complete in %.2fs", self.stats["stage2_time"])

        # ── Step 5: Final ranking ─────────────────────────────────────────
        logger.info("Step 5: Producing final ranking")
        step_start = time.time()

        reranked = self.ranking_engine.stage2_rerank(stage2_results)
        final_ranking = self.ranking_engine.produce_final_ranking(
            reranked, top_n=TOP_N_FINAL
        )

        self.stats["ranking_time"] = time.time() - step_start

        # ── Step 6: Generate reasoning ────────────────────────────────────
        logger.info("Step 6: Generating reasoning for top %d", TOP_N_FINAL)
        step_start = time.time()

        reasonings = self.reasoning_gen.batch_generate(final_ranking)

        self.stats["reasoning_time"] = time.time() - step_start

        # ── Step 7: Write submission ──────────────────────────────────────
        logger.info("Step 7: Writing submission CSV")
        step_start = time.time()

        csv_path = self.submission_gen.generate(final_ranking, reasonings, output_path)

        self.stats["write_time"] = time.time() - step_start

        # ── Step 8: Validate ──────────────────────────────────────────────
        logger.info("Step 8: Validating submission")
        validation_errors = self.submission_gen.validate_output(csv_path)
        if validation_errors:
            logger.error("Validation errors: %s", validation_errors)
        else:
            logger.info("Submission passed internal validation ✓")

        # ── Final stats ───────────────────────────────────────────────────
        total_time = time.time() - total_start
        self.stats["total_time"] = total_time

        logger.info("=" * 70)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 70)
        logger.info("Total time: %.2fs", total_time)
        logger.info("Candidates processed: %d", total_processed)
        logger.info("Honeypots detected: %d", honeypots_detected)
        logger.info("Output: %s", csv_path)

        # Print top 5
        logger.info("\nTop 5 Candidates:")
        for r in final_ranking[:5]:
            logger.info(
                "  Rank %d: %s (score=%.4f)",
                r["rank"], r["candidate_id"], r["score"]
            )

        # Store final ranking for report generation
        self.stats["final_ranking"] = final_ranking
        self.stats["reasonings"] = reasonings

        # Generate report
        self._generate_report(final_ranking)

        return csv_path

    def _generate_report(self, final_ranking: List[Dict[str, Any]]) -> None:
        """Generate output/report.md with statistics."""
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            lines = [
                "# Redrob Candidate Ranking — Pipeline Report\n",
                f"## Runtime Statistics\n",
                f"| Stage | Time (seconds) |",
                f"|-------|---------------|",
                f"| JD Parsing | {self.stats.get('jd_parse_time', 0):.2f}s |",
                f"| Stage 1 (Fast Scoring) | {self.stats.get('stage1_time', 0):.2f}s |",
                f"| Stage 2 (Semantic) | {self.stats.get('stage2_time', 0):.2f}s |",
                f"| Ranking | {self.stats.get('ranking_time', 0):.2f}s |",
                f"| Reasoning Generation | {self.stats.get('reasoning_time', 0):.2f}s |",
                f"| CSV Writing | {self.stats.get('write_time', 0):.2f}s |",
                f"| **Total** | **{self.stats.get('total_time', 0):.2f}s** |",
                f"\n## Processing Summary\n",
                f"- Total candidates processed: {self.stats.get('total_processed', 0):,}",
                f"- Honeypots detected: {self.stats.get('honeypots_detected', 0)}",
                f"- Stage 1 throughput: {self.stats.get('total_processed', 0) / max(self.stats.get('stage1_time', 1), 0.01):.0f} candidates/sec",
                f"\n## Score Distribution (Top 100)\n",
            ]

            if final_ranking:
                scores = [r["score"] for r in final_ranking]
                lines.append(f"- Max score: {max(scores):.4f}")
                lines.append(f"- Min score: {min(scores):.4f}")
                lines.append(f"- Mean score: {sum(scores)/len(scores):.4f}")
                lines.append(f"- Median score: {sorted(scores)[len(scores)//2]:.4f}")

                lines.append(f"\n## Top 10 Candidates\n")
                lines.append("| Rank | Candidate ID | Score | Title |")
                lines.append("|------|-------------|-------|-------|")
                for r in final_ranking[:10]:
                    raw = r.get("raw_candidate", {})
                    title = raw.get("profile", {}).get("current_title", "N/A")
                    lines.append(
                        f"| {r['rank']} | {r['candidate_id']} | {r['score']:.4f} | {title} |"
                    )

                # Title distribution
                lines.append(f"\n## Title Distribution in Top 100\n")
                title_counts: Dict[str, int] = {}
                for r in final_ranking:
                    raw = r.get("raw_candidate", {})
                    title = raw.get("profile", {}).get("current_title", "Unknown")
                    title_counts[title] = title_counts.get(title, 0) + 1

                lines.append("| Title | Count |")
                lines.append("|-------|-------|")
                for title, count in sorted(title_counts.items(), key=lambda x: -x[1]):
                    lines.append(f"| {title} | {count} |")

            report_path = REPORT_FILE
            with open(report_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            logger.info("Report written to %s", report_path)

        except Exception as e:
            logger.error("Error generating report: %s", e)
