"""
Honeypot Detector — identifies synthetic/fake candidate profiles.
Detects impossible timelines, skill inflation, education conflicts,
career contradictions, and statistically impossible signal combinations.
"""

import logging
import re
from datetime import datetime, date
from typing import Dict, List, Tuple

from src.config import (
    HONEYPOT_SCORE_THRESHOLD, SKILL_INFLATION_MIN_MONTHS,
    PERFECT_SIGNAL_THRESHOLD,
)

logger = logging.getLogger(__name__)


def _parse_date(date_str):
    """Parse date string."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


class HoneypotDetector:
    """Detects synthetic/fake candidate profiles (~80 in the dataset)."""

    def __init__(self):
        logger.info("HoneypotDetector initialized")

    def compute_honeypot_score(self, candidate: Dict) -> Tuple[float, List[str]]:
        """Compute honeypot probability score.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Tuple of (honeypot_score 0-1, list of reasons).
        """
        try:
            flags: List[str] = []
            scores: List[float] = []

            # 1. Skill inflation: "Expert" with < 6 months
            skill_inflation = self._check_skill_inflation(candidate)
            if skill_inflation > 0:
                flags.append(f"skill_inflation ({skill_inflation} expert skills with <6mo)")
                scores.append(min(skill_inflation * 0.25, 0.5))

            # 2. Education conflict: PhD before Bachelor
            edu_conflict = self._check_education_conflict(candidate)
            if edu_conflict:
                flags.append("education_conflict (degree sequence impossible)")
                scores.append(0.4)

            # 3. Career contradictions: title vs description mismatch
            career_mismatch = self._check_career_contradiction(candidate)
            if career_mismatch > 0:
                flags.append(f"career_contradiction ({career_mismatch} title-desc mismatches)")
                scores.append(min(career_mismatch * 0.2, 0.5))

            # 4. Behavioral anomalies: impossibly perfect signals
            behavioral_anomaly = self._check_behavioral_anomaly(candidate)
            if behavioral_anomaly > 0:
                flags.append("behavioral_anomaly (too-perfect signals)")
                scores.append(behavioral_anomaly)

            # 5. Non-AI title + many AI skills (keyword stuffer)
            keyword_stuffer = self._check_keyword_stuffer(candidate)
            if keyword_stuffer:
                flags.append("keyword_stuffer (non-AI title with many AI skills)")
                scores.append(0.3)

            # 6. Duration inconsistency
            duration_issue = self._check_duration_inconsistency(candidate)
            if duration_issue > 0:
                flags.append(f"duration_inconsistency ({duration_issue} mismatches)")
                scores.append(min(duration_issue * 0.15, 0.4))

            # Combine scores: take max + average of others
            if not scores:
                return 0.0, []

            max_score = max(scores)
            avg_rest = sum(s for s in scores if s != max_score) / max(len(scores) - 1, 1)
            honeypot_score = min(max_score + avg_rest * 0.5, 1.0)

            return honeypot_score, flags

        except Exception as e:
            logger.error("Error detecting honeypot for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return 0.0, []

    def _check_skill_inflation(self, candidate: Dict) -> int:
        """Check for expert-level skills with minimal duration."""
        skills = candidate.get("skills", [])
        inflated = 0
        for skill in skills:
            if (skill.get("proficiency") == "expert"
                    and skill.get("duration_months", 0) < SKILL_INFLATION_MIN_MONTHS):
                inflated += 1
        return inflated

    def _check_education_conflict(self, candidate: Dict) -> bool:
        """Check if education degree sequence is impossible."""
        education = candidate.get("education", [])
        if len(education) < 2:
            return False

        degree_levels = {
            "b.sc": 1, "b.e.": 1, "b.tech": 1, "b.a.": 1, "bba": 1, "bachelor": 1,
            "m.sc": 2, "m.e.": 2, "m.tech": 2, "mba": 2, "master": 2, "mca": 2,
            "ph.d": 3, "phd": 3, "doctorate": 3,
        }

        edu_parsed = []
        for edu in education:
            degree = edu.get("degree", "").lower().strip().rstrip(".")
            level = 0
            for key, val in degree_levels.items():
                if key in degree:
                    level = val
                    break
            end_year = edu.get("end_year", 0)
            if level > 0 and end_year > 0:
                edu_parsed.append((level, end_year))

        # Check: higher degree ending before lower degree
        for i in range(len(edu_parsed)):
            for j in range(i + 1, len(edu_parsed)):
                level_i, year_i = edu_parsed[i]
                level_j, year_j = edu_parsed[j]
                if level_i > level_j and year_i < year_j:
                    return True
                if level_j > level_i and year_j < year_i:
                    return True

        return False

    def _check_career_contradiction(self, candidate: Dict) -> int:
        """Check for title-description semantic mismatches."""
        career = candidate.get("career_history", [])
        mismatches = 0

        mismatch_rules = [
            (r"marketing.?manager", r"(mechanical|CAD|SolidWorks|FEA|ANSYS|manufacturing)"),
            (r"hr.?manager", r"(accounting|financial|GL|tax|audit|fixed.?asset)"),
            (r"accountant", r"(marketing|SEO|content.?writing|social.?media|brand.?design)"),
            (r"operations.?manager", r"(mechanical|CAD|SolidWorks|prototype|tooling)"),
            (r"customer.?support", r"(consulting|business.?diagnostics|process.?re-engineering)"),
            (r"sales.?executive", r"(CAD|SolidWorks|manufacturing|mechanical)"),
            (r"graphic.?designer", r"(accounting|financial|GL|tax|compliance)"),
            (r"content.?writer", r"(mechanical|manufacturing|CAD|prototype)"),
            (r"civil.?engineer", r"(marketing|content|SEO|social.?media)"),
            (r"mechanical.?engineer", r"(marketing|SEO|content|social.?media)"),
            (r"business.?analyst", r"(mechanical|CAD|manufacturing|prototype)"),
            (r"project.?manager", r"(accounting|financial|GL|tax|audit)"),
        ]

        for job in career:
            title = job.get("title", "")
            desc = job.get("description", "")
            for title_pat, desc_pat in mismatch_rules:
                if (re.search(title_pat, title, re.IGNORECASE)
                        and re.search(desc_pat, desc, re.IGNORECASE)):
                    mismatches += 1
                    break

        return mismatches

    def _check_behavioral_anomaly(self, candidate: Dict) -> float:
        """Check for impossibly perfect behavioral signals."""
        signals = candidate.get("redrob_signals", {})
        if not signals:
            return 0.0

        perfect_count = 0
        checks = 0

        # Check for too-perfect combinations
        response_rate = signals.get("recruiter_response_rate", 0)
        if response_rate >= PERFECT_SIGNAL_THRESHOLD:
            perfect_count += 1
        checks += 1

        completion_rate = signals.get("interview_completion_rate", 0)
        if completion_rate >= PERFECT_SIGNAL_THRESHOLD:
            perfect_count += 1
        checks += 1

        offer_rate = signals.get("offer_acceptance_rate", -1)
        if offer_rate >= PERFECT_SIGNAL_THRESHOLD:
            perfect_count += 1
        checks += 1

        completeness = signals.get("profile_completeness_score", 0)
        if completeness >= 99:
            perfect_count += 1
        checks += 1

        # All three perfect = very suspicious
        if perfect_count >= 3:
            return 0.4
        elif perfect_count >= 2:
            return 0.2

        return 0.0

    def _check_keyword_stuffer(self, candidate: Dict) -> bool:
        """Check for non-AI title with suspiciously many AI skills."""
        profile = candidate.get("profile", {})
        current_title = profile.get("current_title", "").lower()

        non_ai_titles = [
            "marketing manager", "hr manager", "operations manager",
            "accountant", "sales executive", "content writer",
            "graphic designer", "customer support", "civil engineer",
            "mechanical engineer", "project manager",
        ]

        is_non_ai = any(t in current_title for t in non_ai_titles)
        if not is_non_ai:
            return False

        # Count AI-relevant skills
        ai_skill_patterns = re.compile(
            r"(ml|machine.?learn|deep.?learn|nlp|retrieval|embedding|"
            r"ranking|search|vector|transformer|pytorch|tensorflow|"
            r"llm|gpt|bert|fine.?tun|rag|faiss|milvus|qdrant|"
            r"pinecone|elasticsearch|recommendation|neural|"
            r"computer.?vision|object.?detect|image.?class|"
            r"speech|lora|gan|reinforcement)",
            re.IGNORECASE
        )

        skills = candidate.get("skills", [])
        ai_skill_count = sum(
            1 for s in skills if ai_skill_patterns.search(s.get("name", ""))
        )

        # Non-AI title with 5+ AI skills = suspicious
        return ai_skill_count >= 5

    def _check_duration_inconsistency(self, candidate: Dict) -> int:
        """Check if career duration_months doesn't match start/end dates."""
        career = candidate.get("career_history", [])
        issues = 0

        for job in career:
            start = _parse_date(job.get("start_date"))
            end = _parse_date(job.get("end_date"))
            claimed = job.get("duration_months", 0)

            if start and end and claimed > 0:
                actual = (end.year - start.year) * 12 + (end.month - start.month)
                if abs(actual - claimed) > 12:
                    issues += 1

        return issues

    def is_honeypot(self, honeypot_score: float) -> bool:
        """Check if candidate is classified as honeypot.

        Args:
            honeypot_score: Computed honeypot score.

        Returns:
            True if candidate is a honeypot.
        """
        return honeypot_score > HONEYPOT_SCORE_THRESHOLD
