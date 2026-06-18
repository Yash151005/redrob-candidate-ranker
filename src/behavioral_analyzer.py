"""
Behavioral Analyzer — scores redrob_signals for engagement, availability, recency.
Normalizes all signals to [0, 1] range.
"""

import logging
from datetime import datetime, date
from typing import Dict, Optional

from src.config import BEHAVIOR_WEIGHTS

logger = logging.getLogger(__name__)

# Reference date for recency calculations
REFERENCE_DATE = date(2026, 6, 15)


def _parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse date string."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


class BehavioralAnalyzer:
    """Analyzes redrob behavioral signals for candidate scoring."""

    def __init__(self):
        logger.info("BehavioralAnalyzer initialized")

    def compute_behavioral_features(self, candidate: Dict) -> Dict[str, float]:
        """Compute all behavioral features from redrob_signals.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Dict with behavioral feature scores (all 0-1).
        """
        try:
            signals = candidate.get("redrob_signals", {})
            if not signals:
                return self._empty_features()

            # Engagement score
            response_rate = signals.get("recruiter_response_rate", 0.0)
            completion_rate = signals.get("interview_completion_rate", 0.0)
            response_time = signals.get("avg_response_time_hours", 200)
            response_time_norm = max(0, 1.0 - min(response_time / 168.0, 1.0))  # 168h = 1 week

            engagement = (
                0.40 * response_rate
                + 0.30 * completion_rate
                + 0.30 * response_time_norm
            )

            # Recruiter interest
            saved_30d = signals.get("saved_by_recruiters_30d", 0)
            views_30d = signals.get("profile_views_received_30d", 0)
            search_30d = signals.get("search_appearance_30d", 0)

            saved_norm = min(saved_30d / 15.0, 1.0)
            views_norm = min(views_30d / 30.0, 1.0)
            search_norm = min(search_30d / 200.0, 1.0)

            recruiter_interest = (
                0.50 * saved_norm
                + 0.30 * views_norm
                + 0.20 * search_norm
            )

            # Availability
            open_to_work = 1.0 if signals.get("open_to_work_flag", False) else 0.0
            notice_days = signals.get("notice_period_days", 90)
            notice_norm = max(0, 1.0 - min(notice_days / 90.0, 1.0))
            relocate = 0.3 if signals.get("willing_to_relocate", False) else 0.0

            availability = (
                0.40 * open_to_work
                + 0.40 * notice_norm
                + 0.20 * relocate
            )

            # Recency
            last_active_str = signals.get("last_active_date")
            last_active = _parse_date(last_active_str)
            if last_active:
                days_since = (REFERENCE_DATE - last_active).days
                recency = max(0, 1.0 - min(max(days_since, 0) / 180.0, 1.0))
            else:
                recency = 0.0

            # Authenticity
            verified_email = 1.0 if signals.get("verified_email", False) else 0.0
            verified_phone = 1.0 if signals.get("verified_phone", False) else 0.0
            linkedin = 1.0 if signals.get("linkedin_connected", False) else 0.0

            authenticity = (
                0.40 * verified_email
                + 0.30 * verified_phone
                + 0.30 * linkedin
            )

            # GitHub activity
            github_score = signals.get("github_activity_score", -1)
            if github_score < 0:
                github_norm = 0.0
            else:
                github_norm = min(github_score / 80.0, 1.0)

            # Profile completeness
            completeness = signals.get("profile_completeness_score", 0) / 100.0

            # Offer acceptance (moderate is best — too high is suspicious)
            offer_rate = signals.get("offer_acceptance_rate", -1)
            if offer_rate < 0:
                offer_score = 0.3  # No data — neutral
            elif 0.4 <= offer_rate <= 0.8:
                offer_score = 1.0  # Ideal range
            elif offer_rate > 0.8:
                offer_score = 0.7  # Slightly suspicious
            else:
                offer_score = offer_rate / 0.4 * 0.5

            # Overall behavioral score
            behavior_score = (
                BEHAVIOR_WEIGHTS["engagement"] * engagement
                + BEHAVIOR_WEIGHTS["recruiter_interest"] * recruiter_interest
                + BEHAVIOR_WEIGHTS["availability"] * availability
                + BEHAVIOR_WEIGHTS["recency"] * recency
                + BEHAVIOR_WEIGHTS["authenticity"] * authenticity
            )

            return {
                "engagement": engagement,
                "recruiter_interest": recruiter_interest,
                "availability": availability,
                "recency": recency,
                "authenticity": authenticity,
                "github_norm": github_norm,
                "completeness": completeness,
                "offer_score": offer_score,
                "behavior_score": behavior_score,
                "response_rate": response_rate,
                "saved_by_recruiters": saved_30d,
                "notice_period_days": notice_days,
                "open_to_work": open_to_work > 0.5,
            }

        except Exception as e:
            logger.error("Error computing behavior for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return self._empty_features()

    def _empty_features(self) -> Dict[str, float]:
        """Return empty feature dict."""
        return {
            "engagement": 0.0, "recruiter_interest": 0.0,
            "availability": 0.0, "recency": 0.0, "authenticity": 0.0,
            "github_norm": 0.0, "completeness": 0.0, "offer_score": 0.0,
            "behavior_score": 0.0, "response_rate": 0.0,
            "saved_by_recruiters": 0, "notice_period_days": 90,
            "open_to_work": False,
        }
