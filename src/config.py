"""
Configuration module for the Redrob Candidate Ranking System.
All weights, thresholds, constants, and paths are defined here.
"""

import logging
from pathlib import Path
from typing import Dict, List, Set

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
SRC_DIR = PROJECT_ROOT / "src"

CANDIDATES_FILE = DATA_DIR / "candidates.jsonl"
CANDIDATES_GZ_FILE = DATA_DIR / "candidates.jsonl.gz"
JD_FILE = DATA_DIR / "job_description.docx"
SCHEMA_FILE = DATA_DIR / "candidate_schema.json"
SAMPLE_CANDIDATES_FILE = DATA_DIR / "sample_candidates.json"
SAMPLE_SUBMISSION_FILE = DATA_DIR / "sample_submission.csv"
SUBMISSION_CSV = OUTPUT_DIR / "final_submission.csv"
REPORT_FILE = OUTPUT_DIR / "report.md"

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s"

# ─── Processing ──────────────────────────────────────────────────────────────
BATCH_SIZE = 1000
TOP_N_STAGE1 = 500       # Candidates to keep after fast scoring
TOP_N_FINAL = 100        # Final output count
NUM_WORKERS = 4           # Multiprocessing workers

# ─── Semantic Model ──────────────────────────────────────────────────────────
SEMANTIC_MODEL_NAME = "all-MiniLM-L6-v2"

# ─── JD Core Requirements (extracted from job_description.docx) ──────────────
JD_REQUIRED_SKILLS: List[str] = [
    "embeddings", "retrieval", "vector database", "hybrid search",
    "sentence-transformers", "FAISS", "Milvus", "Qdrant", "Pinecone",
    "Weaviate", "OpenSearch", "Elasticsearch",
    "Python", "ranking systems", "NDCG", "MRR", "MAP",
    "evaluation frameworks", "A/B testing",
    "NLP", "information retrieval", "search",
]

JD_PREFERRED_SKILLS: List[str] = [
    "LLM fine-tuning", "LoRA", "QLoRA", "PEFT",
    "learning-to-rank", "XGBoost",
    "HR-tech", "recruiting tech", "marketplace",
    "distributed systems", "inference optimization",
    "open-source contributions",
]

JD_TITLE_TEXT = (
    "Senior AI Engineer, Founding Team. "
    "Own the intelligence layer: ranking, retrieval, and matching systems "
    "for a recruiting platform. Ship production embeddings-based retrieval, "
    "vector databases, hybrid search, evaluation frameworks, LLM re-ranking."
)

JD_FULL_TEXT = (
    "Senior AI Engineer founding team member at Redrob AI. "
    "Own the intelligence layer of Redrob's product including ranking, retrieval, "
    "and matching systems that decide what recruiters see when searching for candidates. "
    "Ship a v2 ranking system using embeddings, hybrid retrieval, and LLM-based re-ranking. "
    "Set up evaluation infrastructure with offline benchmarks, online A/B testing, "
    "and recruiter-feedback loops. "
    "Requirements: Production experience with embeddings-based retrieval systems "
    "(sentence-transformers, OpenAI embeddings, BGE, E5). "
    "Production experience with vector databases or hybrid search infrastructure "
    "(Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS). "
    "Strong Python and code quality. "
    "Hands-on evaluation frameworks for ranking systems (NDCG, MRR, MAP, A/B testing). "
    "5-9 years experience, builder not researcher, shipped end-to-end systems. "
    "Preferred: LLM fine-tuning (LoRA, QLoRA, PEFT), learning-to-rank models, "
    "HR-tech or marketplace experience, distributed systems, open-source contributions."
)

# ─── Skill Matching ─────────────────────────────────────────────────────────
# Core skill categories with keywords for regex matching
SKILL_CATEGORIES: Dict[str, List[str]] = {
    "python": [
        r"python", r"django", r"flask", r"fastapi", r"pytest",
    ],
    "retrieval": [
        r"retrieval", r"information retrieval", r"search engine",
        r"ir\b", r"re-ranking", r"reranking", r"re-ranker",
        r"bm25", r"tf-idf", r"tfidf", r"lucene",
        r"dense retrieval", r"sparse retrieval", r"hybrid retrieval",
        r"rag\b", r"retrieval.augmented",
    ],
    "vector_db": [
        r"faiss", r"milvus", r"qdrant", r"pinecone", r"weaviate",
        r"chroma", r"chromadb", r"vector.?db", r"vector.?database",
        r"vector.?search", r"vector.?store", r"ann\b",
        r"approximate.?nearest.?neighbor", r"hnsw",
    ],
    "ranking": [
        r"ranking", r"learning.?to.?rank", r"l2r\b", r"ltr\b",
        r"ndcg", r"mrr\b", r"map\b", r"precision.?at",
        r"recommendation.?system", r"recommender",
        r"collaborative.?filter", r"content.?based.?filter",
    ],
    "llm": [
        r"llm\b", r"large.?language.?model", r"gpt", r"bert",
        r"transformer", r"fine.?tun", r"lora\b", r"qlora",
        r"peft\b", r"instruction.?tun", r"rlhf",
        r"langchain", r"llama", r"mistral", r"hugging.?face",
        r"prompt.?engineer",
    ],
    "search_infra": [
        r"elasticsearch", r"elastic.?search", r"opensearch",
        r"open.?search", r"solr\b", r"sphinx", r"algolia",
        r"meili", r"typesense",
    ],
    "eval": [
        r"a/b.?test", r"ab.?test", r"experiment", r"evaluation",
        r"benchmark", r"metric", r"mlops", r"ml.?ops",
        r"model.?monitor", r"data.?drift", r"model.?drift",
    ],
    "embeddings": [
        r"embedding", r"sentence.?transform", r"sbert",
        r"bge\b", r"e5\b", r"openai.?embed", r"word2vec",
        r"glove\b", r"fasttext",
    ],
    "nlp": [
        r"nlp\b", r"natural.?language", r"text.?mining",
        r"text.?classif", r"named.?entity", r"ner\b",
        r"sentiment", r"tokeniz", r"spacy", r"nltk",
    ],
    "ml_core": [
        r"machine.?learn", r"deep.?learn", r"neural.?net",
        r"tensorflow", r"pytorch", r"torch\b", r"keras",
        r"scikit", r"sklearn", r"xgboost", r"lightgbm",
        r"catboost", r"random.?forest", r"gradient.?boost",
    ],
    "data_engineering": [
        r"spark\b", r"pyspark", r"airflow", r"kafka",
        r"data.?pipeline", r"etl\b", r"data.?warehouse",
        r"snowflake", r"databricks", r"dbt\b",
    ],
}

# ─── Skill Scoring Weights ───────────────────────────────────────────────────
JD_MATCH_WEIGHTS: Dict[str, float] = {
    "python": 0.15,
    "retrieval": 0.20,
    "vector_db": 0.15,
    "ranking": 0.15,
    "llm": 0.10,
    "search_infra": 0.10,
    "eval": 0.05,
    "embeddings": 0.05,
    "nlp": 0.03,
    "ml_core": 0.02,
}

# ─── Experience Scoring Weights ──────────────────────────────────────────────
EXPERIENCE_WEIGHTS: Dict[str, float] = {
    "relevant_years": 0.40,
    "production_years": 0.35,
    "startup_years": 0.15,
    "leadership_years": 0.10,
}

# ─── Behavioral Signal Weights ──────────────────────────────────────────────
BEHAVIOR_WEIGHTS: Dict[str, float] = {
    "engagement": 0.30,
    "recruiter_interest": 0.25,
    "availability": 0.20,
    "recency": 0.15,
    "authenticity": 0.10,
}

# ─── Semantic Weights ───────────────────────────────────────────────────────
SEMANTIC_WEIGHTS: Dict[str, float] = {
    "profile_similarity": 0.40,
    "career_similarity": 0.35,
    "skills_similarity": 0.25,
}

# ─── Stage 1 Fast Score Weights ──────────────────────────────────────────────
STAGE1_WEIGHTS: Dict[str, float] = {
    "jd_match": 0.40,
    "experience": 0.20,
    "behavior": 0.15,
    "consistency": 0.10,
    "title_relevance": 0.15,  # Added: critical for filtering non-AI roles
}
STAGE1_HONEYPOT_PENALTY = 0.50

# ─── Stage 2 Final Score Weights ─────────────────────────────────────────────
STAGE2_WEIGHTS: Dict[str, float] = {
    "jd_match": 0.30,
    "experience": 0.20,
    "semantic": 0.15,
    "production": 0.10,
    "behavior": 0.10,
    "consistency": 0.05,
    "title_relevance": 0.10,
}
STAGE2_HONEYPOT_PENALTY = 0.50

# ─── Honeypot Detection Thresholds ──────────────────────────────────────────
HONEYPOT_SCORE_THRESHOLD = 0.70   # Above this → auto-exclude
SKILL_INFLATION_MIN_MONTHS = 6    # "Expert" with < 6 months = suspicious
CAREER_GAP_MAX_YEARS = 10
PERFECT_SIGNAL_THRESHOLD = 0.95   # Suspiciously perfect behavioral signals

# ─── Title Relevance ────────────────────────────────────────────────────────
AI_RELEVANT_TITLES: List[str] = [
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "research scientist", "research engineer",
    "nlp engineer", "search engineer", "ranking engineer",
    "applied scientist", "deep learning engineer",
    "senior ai engineer", "staff engineer", "principal engineer",
    "tech lead", "engineering manager", "cto",
    "software engineer", "backend engineer", "full stack engineer",
    "platform engineer", "infrastructure engineer",
    "senior machine learning engineer", "junior ml engineer",
    "senior data scientist", "lead data scientist",
    "ml ops engineer", "mlops engineer",
]

NON_RELEVANT_TITLES: List[str] = [
    "marketing manager", "hr manager", "operations manager",
    "accountant", "sales executive", "content writer",
    "graphic designer", "customer support", "business analyst",
    "civil engineer", "mechanical engineer", "project manager",
    "product manager", "scrum master", "financial analyst",
    "teacher", "professor", "recruiter",
]

# ─── Consulting/Services Companies (disqualifier if entire career) ───────────
CONSULTING_COMPANIES: Set[str] = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis",
    "l&t infotech", "ltimindtree", "persistent", "hexaware",
}

# ─── Production Evidence Keywords ────────────────────────────────────────────
PRODUCTION_KEYWORDS: List[str] = [
    "production", "deployed", "shipped", "scaled", "built",
    "launched", "architected", "owned", "led", "end-to-end",
    "real users", "real-time", "latency", "throughput",
    "million", "billion", "scale", "infrastructure",
    "ci/cd", "monitoring", "alerting", "sla", "uptime",
    "microservice", "api", "service", "pipeline",
]

BUILDER_KEYWORDS: List[str] = [
    "built", "deployed", "shipped", "scaled", "owned", "led",
    "architected", "designed", "implemented", "created",
    "developed", "launched", "delivered", "maintained",
    "optimized", "improved", "reduced", "increased",
]

# ─── Ideal Experience Range ─────────────────────────────────────────────────
IDEAL_MIN_YEARS = 5.0
IDEAL_MAX_YEARS = 9.0
ACCEPTABLE_MIN_YEARS = 3.0
ACCEPTABLE_MAX_YEARS = 15.0
