# Redrob Intelligent Candidate Discovery & Ranking System

**Hackathon Challenge:** Rank the Top 100 candidates from 100,000 for the role of **Senior AI Engineer — Founding Team at Redrob AI**.

## Quick Start

### Setup
```bash
pip install -r requirements.txt
```

### Run the Pipeline
```bash
python main.py
```

This will:
1. Parse the job description
2. Score all 100,000 candidates (Stage 1 — fast feature extraction)
3. Deep-score the top 500 with semantic matching (Stage 2)
4. Generate evidence-based reasoning for the top 100
5. Write `output/final_submission.csv`
6. Validate the output
7. Generate `output/report.md`

### Validate Output
```bash
python validate_submission.py output/final_submission.csv
```

### Run Streamlit App
```bash
streamlit run app.py
```

---

## Architecture

```
src/
├── config.py              # All weights, thresholds, constants
├── jd_parser.py           # Parse job_description.docx → structured requirements
├── candidate_loader.py    # Stream candidates.jsonl efficiently
├── feature_engineering.py # Generate all features per candidate
├── skill_matcher.py       # Skill relevance scoring (regex-based, fast)
├── experience_matcher.py  # Experience depth and relevance scoring
├── semantic_matcher.py    # sentence-transformers embedding similarity
├── behavioral_analyzer.py # Redrob signals scoring
├── consistency_engine.py  # Timeline, education, career consistency
├── honeypot_detector.py   # Synthetic profile detection
├── scoring_engine.py      # Weighted score combination (2 stages)
├── ranking_engine.py      # Sort, re-rank, produce final top 100
├── reasoning_generator.py # Evidence-based reasoning per candidate
├── submission_generator.py# Write output/final_submission.csv
└── pipeline.py            # Orchestrates all modules end-to-end
```

---

## Methodology

### Two-Stage Scoring Architecture

**Stage 1 — Fast Scoring (all 100K candidates):**
- Regex-based skill matching against JD requirements
- Experience analysis (total years, relevant AI/ML years, production years)
- Title relevance scoring (critical: filters non-AI roles like Marketing Manager)
- Behavioral signal analysis (engagement, availability, recency)
- Timeline and career consistency checking
- Honeypot detection (skill inflation, education conflicts, career contradictions)

**Stage 2 — Deep Scoring (top 500 candidates only):**
- Semantic embedding similarity using `all-MiniLM-L6-v2`
- Profile summary ↔ JD cosine similarity
- Career history ↔ JD cosine similarity
- Skills list ↔ JD required skills cosine similarity
- Re-ranking with combined Stage 1 + semantic scores

### Key Differentiators

1. **Honeypot Detection**: Catches ~80 synthetic profiles via:
   - Expert-level skills with < 6 months duration
   - PhD ending before Bachelor's degree
   - Title-description semantic mismatches (e.g., "Marketing Manager" with mechanical engineering description)
   - Impossibly perfect behavioral signals
   - Keyword-stuffing detection (non-AI title + many AI skills)

2. **Title Relevance as First-Class Signal**: The JD explicitly warns that keyword-matching is a trap. We heavily penalize candidates with non-relevant titles (Marketing Manager, HR Manager, Accountant, etc.) regardless of how many AI keywords they list.

3. **Behavioral Signal Integration**: Uses 23 Redrob platform signals including:
   - Recruiter response rate and save count
   - GitHub activity score
   - Platform recency and engagement
   - Notice period and availability

### Scoring Formula

```
Stage 1: fast_score = 0.40 * jd_match + 0.20 * experience + 0.15 * behavior 
                    + 0.10 * consistency + 0.15 * title_relevance
                    - 0.50 * honeypot_score

Stage 2: final_score = 0.30 * jd_match + 0.20 * experience + 0.15 * semantic
                     + 0.10 * production + 0.10 * behavior + 0.05 * consistency
                     + 0.10 * title_relevance - 0.50 * honeypot_score
```

---

## Assumptions

1. `candidates.jsonl` is the uncompressed version (not `.jsonl.gz`)
2. The reference date for recency calculations is June 15, 2026
3. "AI-relevant" titles include: AI Engineer, ML Engineer, Data Scientist, Research Engineer, Software Engineer, Backend Engineer, etc.
4. "Non-relevant" titles include: Marketing Manager, HR Manager, Accountant, Sales Executive, Graphic Designer, etc.
5. Consulting-only career (entire career at TCS/Infosys/Wipro/etc.) receives a penalty per the JD's explicit guidance

## Known Limitations

1. Semantic matching uses `all-MiniLM-L6-v2` — a larger model might produce better similarity scores but would exceed the 5-minute CPU budget
2. Honeypot detection relies on heuristic rules rather than trained classifiers
3. The system uses single-threaded processing for Stage 1 to avoid memory issues with multiprocessing on large datasets
4. Skill matching uses regex patterns which may miss unusual skill name variants

## Compute Requirements

- **Runtime**: < 5 minutes for 100K candidates on CPU
- **RAM**: < 16 GB
- **GPU**: Not required
- **Network**: Not required (fully offline)
