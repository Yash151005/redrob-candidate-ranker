"""
Consistency Engine — checks timeline, education, and career consistency.
Detects impossible date overlaps, education sequence conflicts, and
title-description semantic mismatches.
"""

import logging
import re
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse date string."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


class ConsistencyEngine:
    """Checks candidate profile consistency for timeline, education, career."""

    def __init__(self):
        logger.info("ConsistencyEngine initialized")

    def compute_consistency_features(self, candidate: Dict) -> Dict[str, float]:
        """Compute all consistency scores.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Dict with consistency feature scores.
        """
        try:
            timeline = self._check_timeline(candidate)
            education = self._check_education(candidate)
            career = self._check_career(candidate)
            experience_vs_claimed = self._check_experience_claim(candidate)

            overall = (
                0.30 * timeline
                + 0.25 * education
                + 0.25 * career
                + 0.20 * experience_vs_claimed
            )

            return {
                "timeline_score": timeline,
                "education_score": education,
                "career_score": career,
                "experience_claim_score": experience_vs_claimed,
                "overall_consistency": overall,
            }
        except Exception as e:
            logger.error("Error checking consistency for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return {
                "timeline_score": 0.5, "education_score": 0.5,
                "career_score": 0.5, "experience_claim_score": 0.5,
                "overall_consistency": 0.5,
            }

    def _check_timeline(self, candidate: Dict) -> float:
        """Check for impossible timeline overlaps and gaps.

        Returns:
            Score 0-1 where 1 = perfectly consistent.
        """
        career = candidate.get("career_history", [])
        if len(career) <= 1:
            return 1.0

        issues = 0
        total_checks = 0

        # Parse all dates
        jobs_with_dates = []
        for job in career:
            start = _parse_date(job.get("start_date"))
            end = _parse_date(job.get("end_date"))
            if start:
                jobs_with_dates.append((start, end, job))

        jobs_with_dates.sort(key=lambda x: x[0])

        for i in range(len(jobs_with_dates) - 1):
            total_checks += 1
            s1, e1, j1 = jobs_with_dates[i]
            s2, e2, j2 = jobs_with_dates[i + 1]

            # Check for impossible overlap (> 3 months)
            if e1 and s2 < e1:
                overlap_days = (e1 - s2).days
                if overlap_days > 90:
                    issues += 1

            # Check for huge gap (> 10 years)
            if e1:
                gap_days = (s2 - e1).days
                if gap_days > 3650:
                    issues += 1

            # Check future dates
            today = date(2026, 6, 15)
            if s1 > today:
                issues += 1
            if e1 and e1 > today and not jobs_with_dates[i][2].get("is_current", False):
                issues += 1

        # Check duration_months vs actual dates
        for job in career:
            total_checks += 1
            start = _parse_date(job.get("start_date"))
            end = _parse_date(job.get("end_date"))
            claimed_months = job.get("duration_months", 0)

            if start and end:
                actual_months = (end.year - start.year) * 12 + (end.month - start.month)
                if actual_months > 0 and abs(actual_months - claimed_months) > 6:
                    issues += 1

        if total_checks == 0:
            return 1.0

        return max(0.0, 1.0 - issues / max(total_checks, 1))

    def _check_education(self, candidate: Dict) -> float:
        """Check education sequence for logical consistency.

        Returns:
            Score 0-1 where 1 = perfectly consistent.
        """
        education = candidate.get("education", [])
        if len(education) <= 1:
            return 1.0

        issues = 0
        total_checks = 0

        degree_order = {
            "b.sc": 1, "b.e.": 1, "b.tech": 1, "b.a.": 1, "bba": 1, "b.com": 1,
            "bachelor": 1, "bs": 1, "be": 1,
            "m.sc": 2, "m.e.": 2, "m.tech": 2, "m.a.": 2, "mba": 2, "m.com": 2,
            "master": 2, "ms": 2, "me": 2, "mca": 2,
            "ph.d": 3, "phd": 3, "doctorate": 3,
        }

        edu_with_level = []
        for edu in education:
            degree = edu.get("degree", "").lower().strip().rstrip(".")
            level = degree_order.get(degree, 0)
            # Try partial match
            if level == 0:
                for key, val in degree_order.items():
                    if key in degree:
                        level = val
                        break
            edu_with_level.append((level, edu))

        for i in range(len(edu_with_level)):
            for j in range(i + 1, len(edu_with_level)):
                total_checks += 1
                level_i, edu_i = edu_with_level[i]
                level_j, edu_j = edu_with_level[j]

                if level_i > 0 and level_j > 0:
                    end_i = edu_i.get("end_year", 0)
                    end_j = edu_j.get("end_year", 0)

                    # PhD should end after Bachelor
                    if level_i > level_j and end_i < end_j:
                        issues += 1
                    elif level_j > level_i and end_j < end_i:
                        issues += 1

        # Check for impossible year ranges
        for edu in education:
            total_checks += 1
            start_year = edu.get("start_year", 0)
            end_year = edu.get("end_year", 0)
            if start_year and end_year:
                duration = end_year - start_year
                if duration < 0 or duration > 10:
                    issues += 1

        if total_checks == 0:
            return 1.0

        return max(0.0, 1.0 - issues / max(total_checks, 1))

    def _check_career(self, candidate: Dict) -> float:
        """Check if job titles match descriptions semantically.

        Returns:
            Score 0-1 where 1 = consistent.
        """
        career = candidate.get("career_history", [])
        if not career:
            return 1.0

        issues = 0
        total_checks = 0

        # Title-description mismatch patterns
        mismatches = [
            (r"marketing.?manager", r"(mechanical|engineering|design|CAD|SolidWorks|FEA|ANSYS)"),
            (r"hr.?manager", r"(accounting|financial|GL|fixed.?asset|tax|audit)"),
            (r"accountant", r"(marketing|SEO|content|social.?media|brand)"),
            (r"operations.?manager", r"(software|developer|code|algorithm|machine.?learn)"),
            (r"sales.?executive", r"(machine.?learn|neural|deep.?learn|NLP)"),
            (r"customer.?support", r"(machine.?learn|algorithm|model.?train)"),
            (r"graphic.?designer", r"(backend|database|API|microservice|pipeline)"),
            (r"civil.?engineer", r"(machine.?learn|NLP|deep.?learn|neural)"),
            (r"mechanical.?engineer", r"(machine.?learn|NLP|deep.?learn|software.?develop)"),
            (r"content.?writer", r"(machine.?learn|backend|system.?design|deploy)"),
        ]

        for job in career:
            total_checks += 1
            title = job.get("title", "")
            desc = job.get("description", "")

            for title_pat, desc_pat in mismatches:
                if re.search(title_pat, title, re.IGNORECASE):
                    if re.search(desc_pat, desc, re.IGNORECASE):
                        issues += 1
                        break

        if total_checks == 0:
            return 1.0

        return max(0.0, 1.0 - issues / max(total_checks, 1))

    def _check_experience_claim(self, candidate: Dict) -> float:
        """Check if claimed years of experience matches career history dates.

        Returns:
            Score 0-1 where 1 = claim matches reality.
        """
        profile = candidate.get("profile", {})
        claimed_years = profile.get("years_of_experience", 0)

        career = candidate.get("career_history", [])
        if not career:
            return 0.5

        # Compute actual years from dates
        total_months = sum(job.get("duration_months", 0) for job in career)
        actual_years = total_months / 12.0

        if claimed_years <= 0:
            return 0.5

        ratio = actual_years / claimed_years if claimed_years > 0 else 0
        if 0.7 <= ratio <= 1.5:
            return 1.0
        elif 0.5 <= ratio < 0.7 or 1.5 < ratio <= 2.0:
            return 0.6
        else:
            return 0.2
