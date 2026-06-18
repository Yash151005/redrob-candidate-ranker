"""
Skill Matcher — scores candidate skills against JD requirements.
Uses pre-compiled regex sets for fast matching across 100K candidates.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from src.config import SKILL_CATEGORIES, JD_MATCH_WEIGHTS

logger = logging.getLogger(__name__)


class SkillMatcher:
    """Matches candidate skills against JD requirements using regex patterns."""

    def __init__(self):
        self._compiled_patterns: Dict[str, List[re.Pattern]] = {}
        self._compile_patterns()
        logger.info("SkillMatcher initialized with %d skill categories", len(SKILL_CATEGORIES))

    def _compile_patterns(self) -> None:
        """Pre-compile all regex patterns for performance."""
        for category, patterns in SKILL_CATEGORIES.items():
            self._compiled_patterns[category] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def _extract_text_corpus(self, candidate: Dict) -> str:
        """Extract all searchable text from a candidate profile.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Combined text corpus from skills, career, summary.
        """
        parts: List[str] = []

        # Skills names
        for skill in candidate.get("skills", []):
            parts.append(skill.get("name", ""))

        # Career history descriptions and titles
        for job in candidate.get("career_history", []):
            parts.append(job.get("title", ""))
            parts.append(job.get("description", ""))

        # Profile summary and headline
        profile = candidate.get("profile", {})
        parts.append(profile.get("summary", ""))
        parts.append(profile.get("headline", ""))
        parts.append(profile.get("current_title", ""))

        # Certifications
        for cert in candidate.get("certifications", []):
            parts.append(cert.get("name", ""))

        return " ".join(parts)

    def _match_category(self, text: str, category: str) -> float:
        """Check if text matches a skill category.

        Args:
            text: Combined candidate text.
            category: Skill category name.

        Returns:
            Score 0-1 based on match strength.
        """
        patterns = self._compiled_patterns.get(category, [])
        if not patterns:
            return 0.0

        matches = sum(1 for p in patterns if p.search(text))
        # Normalize: more keyword hits = stronger signal, cap at 1.0
        return min(matches / max(len(patterns) * 0.3, 1.0), 1.0)

    def compute_category_scores(self, candidate: Dict) -> Dict[str, float]:
        """Compute per-category skill scores for a candidate.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Dict mapping category name to score (0-1).
        """
        text = self._extract_text_corpus(candidate)
        scores: Dict[str, float] = {}

        for category in SKILL_CATEGORIES:
            scores[category] = self._match_category(text, category)

        return scores

    def compute_skill_proficiency_score(self, candidate: Dict) -> float:
        """Compute score based on skill proficiency levels and endorsements.

        Weights: expert=1.0, advanced=0.75, intermediate=0.5, beginner=0.25
        Also considers duration_months and endorsements.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Score 0-1 for overall skill proficiency depth.
        """
        proficiency_map = {"expert": 1.0, "advanced": 0.75, "intermediate": 0.5, "beginner": 0.25}
        skills = candidate.get("skills", [])
        if not skills:
            return 0.0

        # Check which skills are AI-relevant
        ai_relevant_patterns = []
        for cat in ["retrieval", "vector_db", "ranking", "llm", "embeddings",
                     "nlp", "ml_core", "search_infra", "eval"]:
            ai_relevant_patterns.extend(self._compiled_patterns.get(cat, []))

        total_score = 0.0
        relevant_count = 0

        for skill in skills:
            name = skill.get("name", "")
            is_relevant = any(p.search(name) for p in ai_relevant_patterns)
            if not is_relevant:
                continue

            relevant_count += 1
            prof = proficiency_map.get(skill.get("proficiency", "beginner"), 0.25)
            duration = skill.get("duration_months", 0)
            endorsements = skill.get("endorsements", 0)

            # Duration bonus: more months = more credible
            duration_factor = min(duration / 36.0, 1.0)  # Cap at 3 years
            endorsement_factor = min(endorsements / 20.0, 1.0)

            skill_score = prof * 0.5 + duration_factor * 0.3 + endorsement_factor * 0.2
            total_score += skill_score

        if relevant_count == 0:
            return 0.0

        return min(total_score / max(relevant_count, 3), 1.0)

    def compute_jd_match_score(self, candidate: Dict) -> float:
        """Compute weighted JD match score across all categories.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Weighted JD match score (0-1).
        """
        category_scores = self.compute_category_scores(candidate)

        jd_match = 0.0
        for category, weight in JD_MATCH_WEIGHTS.items():
            jd_match += weight * category_scores.get(category, 0.0)

        return jd_match

    def compute_score(self, candidate: Dict) -> Tuple[float, Dict[str, float]]:
        """Compute overall skill score and category breakdown.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Tuple of (overall_score, category_scores_dict).
        """
        try:
            category_scores = self.compute_category_scores(candidate)
            jd_match = 0.0
            for category, weight in JD_MATCH_WEIGHTS.items():
                jd_match += weight * category_scores.get(category, 0.0)

            proficiency = self.compute_skill_proficiency_score(candidate)
            combined = jd_match * 0.7 + proficiency * 0.3

            return combined, category_scores

        except Exception as e:
            logger.error("Error scoring candidate %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return 0.0, {}
