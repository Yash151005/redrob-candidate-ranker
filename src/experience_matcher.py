"""
Experience Matcher — scores experience depth and relevance.
Computes total years, relevant AI/ML years, production years, startup years.
"""

import logging
import re
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

from src.config import (
    AI_RELEVANT_TITLES, NON_RELEVANT_TITLES, CONSULTING_COMPANIES,
    PRODUCTION_KEYWORDS, BUILDER_KEYWORDS, EXPERIENCE_WEIGHTS,
    IDEAL_MIN_YEARS, IDEAL_MAX_YEARS, ACCEPTABLE_MIN_YEARS, ACCEPTABLE_MAX_YEARS,
)

logger = logging.getLogger(__name__)

# Pre-compile patterns
_PRODUCTION_PATTERN = re.compile(
    "|".join(re.escape(kw) for kw in PRODUCTION_KEYWORDS), re.IGNORECASE
)
_BUILDER_PATTERN = re.compile(
    "|".join(re.escape(kw) for kw in BUILDER_KEYWORDS), re.IGNORECASE
)
_AI_TITLE_PATTERNS = [re.compile(re.escape(t), re.IGNORECASE) for t in AI_RELEVANT_TITLES]
_NON_RELEVANT_PATTERNS = [re.compile(re.escape(t), re.IGNORECASE) for t in NON_RELEVANT_TITLES]

# Startup sizes
_STARTUP_SIZES = {"1-10", "11-50", "51-200"}


def _parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse a date string in YYYY-MM-DD format."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _is_ai_relevant_title(title: str) -> bool:
    """Check if a job title is AI/ML relevant."""
    title_lower = title.lower().strip()
    return any(p.search(title_lower) for p in _AI_TITLE_PATTERNS)


def _is_non_relevant_title(title: str) -> bool:
    """Check if a job title is clearly non-relevant."""
    title_lower = title.lower().strip()
    return any(p.search(title_lower) for p in _NON_RELEVANT_PATTERNS)


def _has_production_evidence(description: str) -> bool:
    """Check if job description mentions production deployment."""
    return bool(_PRODUCTION_PATTERN.search(description))


def _has_builder_evidence(description: str) -> bool:
    """Check if job description shows builder mentality."""
    matches = _BUILDER_PATTERN.findall(description)
    return len(matches) >= 2


class ExperienceMatcher:
    """Scores candidate experience depth and relevance to the JD."""

    def __init__(self):
        logger.info("ExperienceMatcher initialized")

    def compute_experience_features(self, candidate: Dict) -> Dict[str, float]:
        """Compute all experience-related features.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Dict with experience feature scores.
        """
        try:
            career = candidate.get("career_history", [])
            profile = candidate.get("profile", {})

            total_months = 0
            relevant_months = 0
            production_months = 0
            startup_months = 0
            leadership_months = 0
            builder_evidence_count = 0
            product_company_months = 0
            consulting_only = True

            for job in career:
                duration = job.get("duration_months", 0)
                title = job.get("title", "")
                description = job.get("description", "")
                company = job.get("company", "")
                company_size = job.get("company_size", "")

                total_months += duration

                # Check if company is consulting
                if company.lower().strip() not in CONSULTING_COMPANIES:
                    consulting_only = False
                    product_company_months += duration

                # AI-relevant role
                if _is_ai_relevant_title(title):
                    relevant_months += duration

                    # Also check description for AI keywords
                    ai_keywords = re.compile(
                        r"(ml|machine.?learn|deep.?learn|ai\b|nlp|retrieval|"
                        r"embedding|ranking|search|recommend|neural|model|"
                        r"training|inference|vector|transformer)",
                        re.IGNORECASE
                    )
                    if ai_keywords.search(description):
                        relevant_months = max(relevant_months, relevant_months)
                elif not _is_non_relevant_title(title):
                    # Ambiguous title — check description for AI content
                    ai_desc = re.compile(
                        r"(ml|machine.?learn|deep.?learn|nlp|retrieval|"
                        r"embedding|ranking|search|recommend|neural|vector|"
                        r"transformer|model.?train|model.?deploy)",
                        re.IGNORECASE
                    )
                    if ai_desc.search(description):
                        relevant_months += int(duration * 0.5)

                # Production evidence
                if _has_production_evidence(description):
                    production_months += duration

                # Builder evidence
                if _has_builder_evidence(description):
                    builder_evidence_count += 1

                # Startup experience
                if company_size in _STARTUP_SIZES:
                    startup_months += duration

                # Leadership
                leadership_keywords = re.compile(
                    r"(lead|senior|staff|principal|manager|director|head|vp|architect)",
                    re.IGNORECASE
                )
                if leadership_keywords.search(title):
                    leadership_months += duration

            total_years = total_months / 12.0
            relevant_years = relevant_months / 12.0
            production_years = production_months / 12.0
            startup_years = startup_months / 12.0
            leadership_years = leadership_months / 12.0

            # Normalize to 0-1
            relevant_norm = min(relevant_years / 8.0, 1.0)
            production_norm = min(production_years / 6.0, 1.0)
            startup_norm = min(startup_years / 5.0, 1.0)
            leadership_norm = min(leadership_years / 5.0, 1.0)

            # Experience fit score (ideal range 5-9 years)
            experience_fit = self._compute_experience_fit(total_years)

            # Builder score
            builder_score = min(builder_evidence_count / 3.0, 1.0)

            # Consulting penalty
            consulting_penalty = 1.0 if consulting_only and len(career) > 1 else 0.0

            # Weighted experience score
            experience_score = (
                EXPERIENCE_WEIGHTS["relevant_years"] * relevant_norm
                + EXPERIENCE_WEIGHTS["production_years"] * production_norm
                + EXPERIENCE_WEIGHTS["startup_years"] * startup_norm
                + EXPERIENCE_WEIGHTS["leadership_years"] * leadership_norm
            )

            return {
                "total_years": total_years,
                "relevant_years": relevant_years,
                "production_years": production_years,
                "startup_years": startup_years,
                "leadership_years": leadership_years,
                "relevant_norm": relevant_norm,
                "production_norm": production_norm,
                "startup_norm": startup_norm,
                "leadership_norm": leadership_norm,
                "experience_fit": experience_fit,
                "experience_score": experience_score,
                "builder_score": builder_score,
                "consulting_only": consulting_penalty,
                "product_company_years": product_company_months / 12.0,
            }

        except Exception as e:
            logger.error("Error computing experience for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return {k: 0.0 for k in [
                "total_years", "relevant_years", "production_years",
                "startup_years", "leadership_years", "relevant_norm",
                "production_norm", "startup_norm", "leadership_norm",
                "experience_fit", "experience_score", "builder_score",
                "consulting_only", "product_company_years",
            ]}

    def _compute_experience_fit(self, total_years: float) -> float:
        """Compute how well total experience fits the ideal range.

        Args:
            total_years: Total years of experience.

        Returns:
            Score 0-1 where 1 = perfect fit.
        """
        if IDEAL_MIN_YEARS <= total_years <= IDEAL_MAX_YEARS:
            return 1.0
        elif ACCEPTABLE_MIN_YEARS <= total_years < IDEAL_MIN_YEARS:
            return 0.6 + 0.4 * (total_years - ACCEPTABLE_MIN_YEARS) / (IDEAL_MIN_YEARS - ACCEPTABLE_MIN_YEARS)
        elif IDEAL_MAX_YEARS < total_years <= ACCEPTABLE_MAX_YEARS:
            return 1.0 - 0.3 * (total_years - IDEAL_MAX_YEARS) / (ACCEPTABLE_MAX_YEARS - IDEAL_MAX_YEARS)
        elif total_years > ACCEPTABLE_MAX_YEARS:
            return max(0.3, 0.7 - 0.05 * (total_years - ACCEPTABLE_MAX_YEARS))
        else:
            return max(0.2, total_years / ACCEPTABLE_MIN_YEARS * 0.6)

    def compute_title_relevance(self, candidate: Dict) -> float:
        """Score how relevant the candidate's current title is.

        This is a critical differentiator: Marketing Managers with AI keywords
        should be scored very low despite keyword matches.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Score 0-1 for title relevance.
        """
        profile = candidate.get("profile", {})
        current_title = profile.get("current_title", "")

        if _is_ai_relevant_title(current_title):
            return 1.0
        elif _is_non_relevant_title(current_title):
            return 0.05  # Heavy penalty for non-relevant titles
        else:
            # Ambiguous — check career for AI roles
            career = candidate.get("career_history", [])
            ai_roles = sum(1 for j in career if _is_ai_relevant_title(j.get("title", "")))
            if ai_roles > 0:
                return 0.5 + min(ai_roles / len(career), 0.5) if career else 0.5
            return 0.15
