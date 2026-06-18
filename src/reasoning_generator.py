"""
Reasoning Generator — produces evidence-based reasoning strings for top 100 candidates.
Each reasoning is 1-2 sentences, specific, no hallucinations, evidence only.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ReasoningGenerator:
    """Generates evidence-based reasoning for ranked candidates."""

    def __init__(self):
        logger.info("ReasoningGenerator initialized")

    def generate_reasoning(
        self, candidate: Dict, features: Dict[str, Any], rank: int
    ) -> str:
        """Generate evidence-based reasoning for a single candidate.

        Args:
            candidate: Raw candidate dict.
            features: Computed features dict.
            rank: Final rank (1-100).

        Returns:
            1-2 sentence reasoning string.
        """
        try:
            profile = candidate.get("profile", {})
            title = profile.get("current_title", "Professional")
            company = profile.get("current_company", "")

            parts = []

            # Experience summary
            total_years = features.get("total_years", 0)
            relevant_years = features.get("relevant_years", 0)
            if relevant_years > 0:
                parts.append(f"{relevant_years:.1f} years of AI/ML-relevant experience")
            elif total_years > 0:
                parts.append(f"{total_years:.1f} years total experience as {title}")

            # Key skills
            key_skills = self._extract_key_skills(candidate, features)
            if key_skills:
                parts.append(f"skills in {', '.join(key_skills[:4])}")

            # Production evidence
            prod_years = features.get("production_years", 0)
            if prod_years >= 2:
                parts.append(f"{prod_years:.0f}+ years of production deployment experience")

            # Builder evidence
            builder = features.get("builder_score", 0)
            if builder >= 0.6:
                parts.append("strong builder/shipper track record")

            # Startup experience
            startup_years = features.get("startup_years", 0)
            if startup_years >= 1:
                parts.append(f"{startup_years:.0f}+ years at startups")

            # Build first sentence
            if parts:
                sentence1 = f"{title} at {company} with " + "; ".join(parts[:3]) + "."
            else:
                sentence1 = f"{title} at {company}."

            # Build second sentence with behavioral signals
            signal_parts = []

            github = features.get("github_norm", 0)
            if github > 0.3:
                raw_github = candidate.get("redrob_signals", {}).get("github_activity_score", 0)
                signal_parts.append(f"GitHub activity score of {raw_github:.0f}")

            saved = features.get("saved_by_recruiters", 0)
            if saved >= 5:
                signal_parts.append(f"saved by {saved} recruiters in 30 days")

            response_rate = features.get("response_rate", 0)
            if response_rate >= 0.5:
                signal_parts.append(f"recruiter response rate {response_rate:.0%}")

            semantic = features.get("semantic_score", 0) if "semantic_score" in features else None
            if semantic and semantic > 0.5:
                signal_parts.append(f"strong semantic match to JD ({semantic:.0%})")

            # Concerns
            concerns = []
            notice = features.get("notice_period_days", 0)
            if notice > 60:
                concerns.append(f"{notice}-day notice period")

            consulting = features.get("consulting_only", 0)
            if consulting > 0:
                concerns.append("consulting-only background")

            if signal_parts:
                sentence2 = " ".join(signal_parts[:2]) + " signal high market demand"
                if concerns:
                    sentence2 += f"; note: {concerns[0]}"
                sentence2 += "."
            elif concerns:
                sentence2 = f"Concern: {'; '.join(concerns[:2])}."
            else:
                sentence2 = ""

            reasoning = sentence1
            if sentence2:
                reasoning += " " + sentence2

            # Clean up
            reasoning = reasoning.replace("  ", " ").strip()

            # Ensure not too long (CSV-safe)
            if len(reasoning) > 300:
                reasoning = reasoning[:297] + "..."

            return reasoning

        except Exception as e:
            logger.error("Error generating reasoning for rank %d: %s", rank, e)
            profile = candidate.get("profile", {})
            return (
                f"{profile.get('current_title', 'Candidate')} with "
                f"{features.get('total_years', 0):.1f} years experience; "
                f"JD match score {features.get('jd_match_score', 0):.2f}."
            )

    def _extract_key_skills(
        self, candidate: Dict, features: Dict[str, Any]
    ) -> List[str]:
        """Extract the most relevant skills to mention in reasoning."""
        category_scores = features.get("category_scores", {})
        skills = candidate.get("skills", [])

        # Get top scoring categories
        top_categories = sorted(
            category_scores.items(), key=lambda x: x[1], reverse=True
        )[:5]

        # Map category names to actual skill names from candidate
        skill_names = [s.get("name", "") for s in skills]

        # Priority: mention actual skill names that match top categories
        key_skills = []
        category_skill_map = {
            "python": ["Python"],
            "retrieval": ["Retrieval", "RAG", "Information Retrieval", "Search"],
            "vector_db": ["FAISS", "Milvus", "Qdrant", "Pinecone", "Weaviate", "ChromaDB"],
            "ranking": ["Ranking", "Recommendation", "Learning-to-Rank"],
            "llm": ["LLM", "Fine-tuning LLMs", "GPT", "BERT", "Transformers", "LoRA"],
            "search_infra": ["Elasticsearch", "OpenSearch", "Solr"],
            "embeddings": ["Embeddings", "Sentence Transformers"],
            "nlp": ["NLP", "Natural Language Processing"],
            "ml_core": ["PyTorch", "TensorFlow", "Scikit-learn", "Machine Learning", "Deep Learning"],
            "eval": ["A/B Testing", "MLOps", "Evaluation"],
        }

        for cat, score in top_categories:
            if score > 0:
                # Try to find actual skill name from candidate
                possible_names = category_skill_map.get(cat, [])
                for name in possible_names:
                    if any(name.lower() in sn.lower() for sn in skill_names):
                        key_skills.append(name)
                        break
                else:
                    if possible_names:
                        key_skills.append(possible_names[0])

        return key_skills[:5]

    def batch_generate(
        self, ranked_results: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate reasoning for all ranked candidates.

        Args:
            ranked_results: List of dicts from RankingEngine.produce_final_ranking.

        Returns:
            List of reasoning strings.
        """
        reasonings = []
        for result in ranked_results:
            reasoning = self.generate_reasoning(
                candidate=result["raw_candidate"],
                features=result["features"],
                rank=result["rank"],
            )
            reasonings.append(reasoning)

        logger.info("Generated reasoning for %d candidates", len(reasonings))
        return reasonings
