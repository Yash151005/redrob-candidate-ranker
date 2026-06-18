"""
Scoring Engine — computes weighted composite scores for Stage 1 (fast) and Stage 2 (deep).
"""

import logging
from typing import Dict, Any

from src.config import (
    STAGE1_WEIGHTS, STAGE1_HONEYPOT_PENALTY,
    STAGE2_WEIGHTS, STAGE2_HONEYPOT_PENALTY,
    HONEYPOT_SCORE_THRESHOLD,
)

logger = logging.getLogger(__name__)


class ScoringEngine:
    """Computes weighted composite scores for ranking."""

    def __init__(self):
        logger.info("ScoringEngine initialized")

    def compute_stage1_score(self, features: Dict[str, Any]) -> float:
        """Compute fast Stage 1 score for initial filtering.

        Args:
            features: All computed features for a candidate.

        Returns:
            Stage 1 composite score.
        """
        try:
            jd_match = features.get("jd_match_score", 0.0)
            experience = features.get("experience_score", 0.0)
            behavior = features.get("behavior_score", 0.0)
            consistency = features.get("overall_consistency", 0.5)
            title_relevance = features.get("title_relevance", 0.0)
            honeypot = features.get("honeypot_score", 0.0)

            # Consulting-only penalty
            consulting_penalty = features.get("consulting_only", 0.0) * 0.3

            # Builder bonus
            builder_bonus = features.get("builder_score", 0.0) * 0.1

            # GitHub bonus
            github_bonus = features.get("github_norm", 0.0) * 0.05

            score = (
                STAGE1_WEIGHTS["jd_match"] * jd_match
                + STAGE1_WEIGHTS["experience"] * experience
                + STAGE1_WEIGHTS["behavior"] * behavior
                + STAGE1_WEIGHTS["consistency"] * consistency
                + STAGE1_WEIGHTS["title_relevance"] * title_relevance
                + builder_bonus
                + github_bonus
                - STAGE1_HONEYPOT_PENALTY * honeypot
                - consulting_penalty
            )

            # Auto-exclude honeypots
            if honeypot > HONEYPOT_SCORE_THRESHOLD:
                score = -999.0

            return score

        except Exception as e:
            logger.error("Error computing Stage 1 score: %s", e)
            return 0.0

    def compute_stage2_score(
        self, features: Dict[str, Any], semantic_features: Dict[str, float]
    ) -> float:
        """Compute deep Stage 2 score with semantic matching.

        Args:
            features: All computed features for a candidate.
            semantic_features: Semantic similarity features.

        Returns:
            Stage 2 composite score.
        """
        try:
            jd_match = features.get("jd_match_score", 0.0)
            experience = features.get("experience_score", 0.0)
            semantic = semantic_features.get("semantic_score", 0.0)
            production = features.get("production_norm", 0.0)
            behavior = features.get("behavior_score", 0.0)
            consistency = features.get("overall_consistency", 0.5)
            title_relevance = features.get("title_relevance", 0.0)
            honeypot = features.get("honeypot_score", 0.0)

            # Builder bonus
            builder_bonus = features.get("builder_score", 0.0) * 0.08

            # GitHub bonus
            github_bonus = features.get("github_norm", 0.0) * 0.05

            # Experience fit bonus
            exp_fit = features.get("experience_fit", 0.5) * 0.05

            # Consulting penalty
            consulting_penalty = features.get("consulting_only", 0.0) * 0.25

            score = (
                STAGE2_WEIGHTS["jd_match"] * jd_match
                + STAGE2_WEIGHTS["experience"] * experience
                + STAGE2_WEIGHTS["semantic"] * semantic
                + STAGE2_WEIGHTS["production"] * production
                + STAGE2_WEIGHTS["behavior"] * behavior
                + STAGE2_WEIGHTS["consistency"] * consistency
                + STAGE2_WEIGHTS["title_relevance"] * title_relevance
                + builder_bonus
                + github_bonus
                + exp_fit
                - STAGE2_HONEYPOT_PENALTY * honeypot
                - consulting_penalty
            )

            # Auto-exclude honeypots
            if honeypot > HONEYPOT_SCORE_THRESHOLD:
                score = -999.0

            return score

        except Exception as e:
            logger.error("Error computing Stage 2 score: %s", e)
            return 0.0
