"""
JD Parser — extracts structured requirements from job_description.docx.
Pre-computes JD text for semantic matching.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.config import (
    JD_FILE, JD_FULL_TEXT, JD_TITLE_TEXT,
    JD_REQUIRED_SKILLS, JD_PREFERRED_SKILLS,
    IDEAL_MIN_YEARS, IDEAL_MAX_YEARS,
)

logger = logging.getLogger(__name__)


@dataclass
class ParsedJD:
    """Structured representation of the job description."""

    title: str = "Senior AI Engineer — Founding Team"
    company: str = "Redrob AI"
    required_skills: List[str] = field(default_factory=lambda: list(JD_REQUIRED_SKILLS))
    preferred_skills: List[str] = field(default_factory=lambda: list(JD_PREFERRED_SKILLS))
    min_experience: float = IDEAL_MIN_YEARS
    max_experience: float = IDEAL_MAX_YEARS
    title_text: str = JD_TITLE_TEXT
    full_text: str = JD_FULL_TEXT
    disqualifiers: List[str] = field(default_factory=lambda: [
        "Pure research without production deployment",
        "Only LangChain/OpenAI experience under 12 months",
        "No production code in last 18 months",
        "Entire career at consulting firms (TCS, Infosys, Wipro, etc.)",
        "Primary expertise is computer vision/speech/robotics without NLP/IR",
    ])
    location_preferences: List[str] = field(default_factory=lambda: [
        "Pune", "Noida", "Hyderabad", "Mumbai", "Delhi NCR", "India"
    ])
    notice_period_ideal_days: int = 30


class JDParser:
    """Parses job description into structured requirements."""

    def __init__(self):
        logger.info("JDParser initialized")

    def parse(self, jd_path: Optional[Path] = None) -> ParsedJD:
        """Parse the job description file into structured format.

        Args:
            jd_path: Optional path to JD .docx file.

        Returns:
            ParsedJD dataclass with all extracted requirements.
        """
        parsed = ParsedJD()

        if jd_path and jd_path.exists():
            try:
                from docx import Document
                doc = Document(str(jd_path))
                full_text = "\n".join([p.text for p in doc.paragraphs])
                if full_text.strip():
                    parsed.full_text = full_text
                    logger.info("Parsed JD from %s (%d chars)", jd_path, len(full_text))
            except Exception as e:
                logger.warning("Could not parse JD file %s: %s. Using defaults.", jd_path, e)
        else:
            logger.info("Using pre-extracted JD requirements from config")

        return parsed

    def get_jd_embedding_texts(self, parsed_jd: ParsedJD) -> Dict[str, str]:
        """Get text segments for semantic embedding.

        Args:
            parsed_jd: Parsed JD object.

        Returns:
            Dict mapping segment name to text for embedding.
        """
        return {
            "full_jd": parsed_jd.full_text,
            "title": parsed_jd.title_text,
            "required_skills": ", ".join(parsed_jd.required_skills),
        }
