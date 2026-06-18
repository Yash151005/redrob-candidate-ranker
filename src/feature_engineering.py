"""
Feature Engineering — generates all features per candidate.
Orchestrates skill, experience, behavioral, consistency, and honeypot modules.
"""

import logging
from typing import Dict, Any

from src.skill_matcher import SkillMatcher
from src.experience_matcher import ExperienceMatcher
from src.behavioral_analyzer import BehavioralAnalyzer
from src.consistency_engine import ConsistencyEngine
from src.honeypot_detector import HoneypotDetector

logger = logging.getLogger(__name__)


class FeatureEngineering:
    """Generates all features for a single candidate."""

    def __init__(self):
        self.skill_matcher = SkillMatcher()
        self.experience_matcher = ExperienceMatcher()
        self.behavioral_analyzer = BehavioralAnalyzer()
        self.consistency_engine = ConsistencyEngine()
        self.honeypot_detector = HoneypotDetector()
        logger.info("FeatureEngineering initialized with all sub-modules")

    def compute_all_features(self, candidate: Dict) -> Dict[str, Any]:
        """Compute all features for a candidate (Stage 1 — fast).

        Args:
            candidate: Raw candidate dict from JSONL.

        Returns:
            Dict with all computed features.
        """
        try:
            cid = candidate.get("candidate_id", "unknown")

            # Skill features
            jd_match_score, category_scores = self.skill_matcher.compute_score(candidate)

            # Experience features
            exp_features = self.experience_matcher.compute_experience_features(candidate)

            # Title relevance (critical differentiator)
            title_relevance = self.experience_matcher.compute_title_relevance(candidate)

            # Behavioral features
            beh_features = self.behavioral_analyzer.compute_behavioral_features(candidate)

            # Consistency features
            cons_features = self.consistency_engine.compute_consistency_features(candidate)

            # Honeypot detection
            honeypot_score, honeypot_flags = self.honeypot_detector.compute_honeypot_score(candidate)

            return {
                "candidate_id": cid,
                # Skill scores
                "jd_match_score": jd_match_score,
                "category_scores": category_scores,
                # Experience
                **exp_features,
                "title_relevance": title_relevance,
                # Behavioral
                **beh_features,
                # Consistency
                **cons_features,
                # Honeypot
                "honeypot_score": honeypot_score,
                "honeypot_flags": honeypot_flags,
                "is_honeypot": self.honeypot_detector.is_honeypot(honeypot_score),
            }

        except Exception as e:
            logger.error("Error computing features for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return {
                "candidate_id": candidate.get("candidate_id", "unknown"),
                "jd_match_score": 0.0,
                "category_scores": {},
                "title_relevance": 0.0,
                "experience_score": 0.0,
                "behavior_score": 0.0,
                "overall_consistency": 0.5,
                "honeypot_score": 0.0,
                "honeypot_flags": [],
                "is_honeypot": False,
                "total_years": 0.0,
                "relevant_years": 0.0,
                "production_years": 0.0,
                "builder_score": 0.0,
            }
