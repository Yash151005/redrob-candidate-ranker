"""
Ranking Engine — sorts candidates, re-ranks top 500 with semantic scoring,
and produces final top 100 ranking.
"""

import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class RankingEngine:
    """Produces final ranked list of top 100 candidates."""

    def __init__(self):
        logger.info("RankingEngine initialized")

    def stage1_rank(
        self, scored_candidates: List[Tuple[str, float, Dict[str, Any]]]
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Rank all candidates by Stage 1 score, return top N.

        Args:
            scored_candidates: List of (candidate_id, stage1_score, features).

        Returns:
            Top N candidates sorted by score descending.
        """
        # Filter out auto-excluded honeypots
        valid = [(cid, score, feat) for cid, score, feat in scored_candidates
                 if score > -900]

        # Sort by score descending
        valid.sort(key=lambda x: x[1], reverse=True)

        logger.info("Stage 1: %d valid candidates (excluded %d honeypots/low-scorers)",
                     len(valid), len(scored_candidates) - len(valid))

        return valid

    def stage2_rerank(
        self,
        candidates_with_scores: List[Tuple[str, float, Dict[str, Any], Dict]],
    ) -> List[Tuple[str, float, Dict[str, Any], Dict]]:
        """Re-rank top candidates after Stage 2 deep scoring.

        Args:
            candidates_with_scores: List of (cid, stage2_score, features, raw_candidate).

        Returns:
            Sorted list by stage2_score descending.
        """
        valid = [(cid, score, feat, raw) for cid, score, feat, raw in candidates_with_scores
                 if score > -900]
        valid.sort(key=lambda x: x[1], reverse=True)

        logger.info("Stage 2 re-rank complete: %d candidates", len(valid))
        return valid

    def produce_final_ranking(
        self,
        ranked_candidates: List[Tuple[str, float, Dict[str, Any], Dict]],
        top_n: int = 100,
    ) -> List[Dict[str, Any]]:
        """Produce final ranking with ranks 1-100 and strictly descending scores.

        Args:
            ranked_candidates: Sorted candidates from Stage 2.
            top_n: Number of candidates to include (default 100).

        Returns:
            List of dicts with candidate_id, rank, score, features, raw_candidate.
        """
        final = ranked_candidates[:top_n]

        # Ensure strictly descending scores
        result = []
        for i, (cid, score, features, raw) in enumerate(final):
            rank = i + 1

            # Ensure each score is strictly less than the previous
            if i > 0:
                prev_score = result[i - 1]["score"]
                if score >= prev_score:
                    score = prev_score - 0.0001

            # Round to 4 decimal places
            score = round(score, 4)

            result.append({
                "candidate_id": cid,
                "rank": rank,
                "score": score,
                "features": features,
                "raw_candidate": raw,
            })

        # Final validation: ensure strictly descending
        for i in range(1, len(result)):
            if result[i]["score"] >= result[i - 1]["score"]:
                result[i]["score"] = round(result[i - 1]["score"] - 0.0001, 4)

        logger.info("Final ranking produced: %d candidates, scores %.4f to %.4f",
                     len(result),
                     result[0]["score"] if result else 0,
                     result[-1]["score"] if result else 0)

        return result
