"""
Semantic Matcher — computes embedding similarity using sentence-transformers.
Only used for Stage 2 (top 500 candidates) to stay within CPU/time budget.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SemanticMatcher:
    """Computes semantic similarity between candidate profiles and JD."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._jd_embeddings: Dict[str, np.ndarray] = {}
        logger.info("SemanticMatcher initialized (model loaded on first use)")

    def _load_model(self):
        """Lazy-load the sentence-transformers model."""
        if self._model is None:
            logger.info("Loading sentence-transformers model: %s", self.model_name)
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully")

    def precompute_jd_embeddings(self, jd_texts: Dict[str, str]) -> None:
        """Pre-compute JD embeddings (called once).

        Args:
            jd_texts: Dict mapping segment name to JD text.
        """
        self._load_model()
        for name, text in jd_texts.items():
            embedding = self._model.encode(text, normalize_embeddings=True)
            self._jd_embeddings[name] = embedding
        logger.info("Pre-computed %d JD embeddings", len(self._jd_embeddings))

    def compute_semantic_features(self, candidate: Dict) -> Dict[str, float]:
        """Compute semantic similarity features for a candidate.

        Args:
            candidate: Raw candidate dict.

        Returns:
            Dict with semantic similarity scores.
        """
        try:
            self._load_model()

            # Extract candidate texts
            profile = candidate.get("profile", {})
            profile_text = f"{profile.get('headline', '')} {profile.get('summary', '')}"

            career_parts = []
            for job in candidate.get("career_history", []):
                career_parts.append(
                    f"{job.get('title', '')} at {job.get('company', '')}: "
                    f"{job.get('description', '')}"
                )
            career_text = " ".join(career_parts)

            skills_text = ", ".join(
                s.get("name", "") for s in candidate.get("skills", [])
            )

            # Encode candidate texts
            texts = [profile_text, career_text, skills_text]
            embeddings = self._model.encode(texts, normalize_embeddings=True)

            # Compute cosine similarities against JD
            jd_full = self._jd_embeddings.get("full_jd")
            jd_skills = self._jd_embeddings.get("required_skills")

            if jd_full is None:
                return {"profile_similarity": 0.0, "career_similarity": 0.0,
                        "skills_similarity": 0.0, "semantic_score": 0.0}

            profile_sim = float(np.dot(embeddings[0], jd_full))
            career_sim = float(np.dot(embeddings[1], jd_full))

            if jd_skills is not None:
                skills_sim = float(np.dot(embeddings[2], jd_skills))
            else:
                skills_sim = float(np.dot(embeddings[2], jd_full))

            # Clamp to [0, 1]
            profile_sim = max(0.0, min(profile_sim, 1.0))
            career_sim = max(0.0, min(career_sim, 1.0))
            skills_sim = max(0.0, min(skills_sim, 1.0))

            semantic_score = (
                0.40 * profile_sim
                + 0.35 * career_sim
                + 0.25 * skills_sim
            )

            return {
                "profile_similarity": profile_sim,
                "career_similarity": career_sim,
                "skills_similarity": skills_sim,
                "semantic_score": semantic_score,
            }

        except Exception as e:
            logger.error("Error computing semantics for %s: %s",
                         candidate.get("candidate_id", "unknown"), e)
            return {"profile_similarity": 0.0, "career_similarity": 0.0,
                    "skills_similarity": 0.0, "semantic_score": 0.0}

    def batch_compute_semantic_features(
        self, candidates: List[Dict]
    ) -> List[Dict[str, float]]:
        """Batch compute semantic features for multiple candidates.

        More efficient than individual calls due to batch encoding.

        Args:
            candidates: List of candidate dicts.

        Returns:
            List of feature dicts.
        """
        self._load_model()

        all_profile_texts = []
        all_career_texts = []
        all_skills_texts = []

        for candidate in candidates:
            profile = candidate.get("profile", {})
            profile_text = f"{profile.get('headline', '')} {profile.get('summary', '')}"
            all_profile_texts.append(profile_text)

            career_parts = []
            for job in candidate.get("career_history", []):
                career_parts.append(
                    f"{job.get('title', '')} at {job.get('company', '')}: "
                    f"{job.get('description', '')}"
                )
            all_career_texts.append(" ".join(career_parts))

            skills_text = ", ".join(
                s.get("name", "") for s in candidate.get("skills", [])
            )
            all_skills_texts.append(skills_text)

        # Batch encode all texts
        logger.info("Batch encoding %d candidates for semantic matching", len(candidates))
        profile_embs = self._model.encode(all_profile_texts, normalize_embeddings=True,
                                           batch_size=64, show_progress_bar=False)
        career_embs = self._model.encode(all_career_texts, normalize_embeddings=True,
                                          batch_size=64, show_progress_bar=False)
        skills_embs = self._model.encode(all_skills_texts, normalize_embeddings=True,
                                          batch_size=64, show_progress_bar=False)

        jd_full = self._jd_embeddings.get("full_jd")
        jd_skills = self._jd_embeddings.get("required_skills", jd_full)

        results = []
        for i in range(len(candidates)):
            profile_sim = float(np.dot(profile_embs[i], jd_full))
            career_sim = float(np.dot(career_embs[i], jd_full))
            skills_sim = float(np.dot(skills_embs[i], jd_skills))

            profile_sim = max(0.0, min(profile_sim, 1.0))
            career_sim = max(0.0, min(career_sim, 1.0))
            skills_sim = max(0.0, min(skills_sim, 1.0))

            semantic_score = 0.40 * profile_sim + 0.35 * career_sim + 0.25 * skills_sim

            results.append({
                "profile_similarity": profile_sim,
                "career_similarity": career_sim,
                "skills_similarity": skills_sim,
                "semantic_score": semantic_score,
            })

        return results
