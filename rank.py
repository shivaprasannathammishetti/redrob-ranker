#!/usr/bin/env python3
"""
Redrob Hackathon — Candidate Ranker v3 (Fast Hybrid: Rules first, Semantic on top-500)
Team: AlphaCoders
Run: python rank.py --candidates candidates.jsonl --out alphacoders.csv
"""

import json
import csv
import argparse
from datetime import date, datetime
from tqdm import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────
# JD TEXT FOR SEMANTIC MATCHING
# ─────────────────────────────────────────

JD_TEXT = """
Senior AI Engineer role requiring production experience with embeddings-based retrieval systems,
vector databases, semantic search, hybrid search, information retrieval, and ranking systems.
Must have strong Python skills and experience designing evaluation frameworks for ranking systems
like NDCG, MRR, MAP. Experience with sentence-transformers, FAISS, Elasticsearch, OpenSearch,
Pinecone, Weaviate, Qdrant, Milvus. LLM fine-tuning, learning to rank, recommendation systems.
Applied machine learning at product companies, not research or consulting. NLP, transformers,
RAG, retrieval augmented generation, reranking, neural ranking, vector search, dense retrieval.
Shipped ranking or search systems to real users at meaningful scale. 5 to 9 years experience.
Product company experience, startup experience. Not TCS Infosys Wipro Accenture Cognizant.
"""

# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────

REQUIRED_SKILLS = {
    "python", "embeddings", "vector search", "vector database",
    "semantic search", "retrieval", "ranking", "nlp", "llm",
    "transformers", "sentence-transformers", "faiss", "elasticsearch",
    "opensearch", "pinecone", "weaviate", "qdrant", "milvus",
    "machine learning", "deep learning", "information retrieval",
    "recommendation system", "search", "fine-tuning", "rag",
    "retrieval augmented generation", "hybrid search", "bm25",
    "reranking", "ndcg", "mrr", "a/b testing", "pytorch", "tensorflow",
    "xgboost", "learning to rank", "neural ranking"
}

GOOD_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "nlp engineer", "search engineer",
    "applied scientist", "research engineer", "software engineer",
    "backend engineer", "senior engineer", "staff engineer",
    "principal engineer", "tech lead", "founding engineer"
}

BAD_TITLES = {
    "marketing", "sales", "hr", "recruiter", "designer",
    "product manager", "pm", "business analyst", "consultant",
    "account manager", "finance", "operations"
}

BAD_COMPANIES = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra", "mphasis",
    "hexaware", "l&t infotech", "ltimindtree"
}

GOOD_LOCATIONS = {
    "pune", "noida", "hyderabad", "bangalore", "bengaluru",
    "mumbai", "delhi", "gurgaon", "gurugram", "chennai"
}

PREFERRED_LOCATIONS = {"pune", "noida"}


# ─────────────────────────────────────────
# HONEYPOT DETECTION
# ─────────────────────────────────────────

def is_honeypot(candidate):
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    for job in career:
        start_str = job.get("start_date", "")
        try:
            start_year = int(start_str[:4])
            duration = job.get("duration_months", 0)
            if start_year > 2020 and duration / 12 > (2026 - start_year + 1):
                return True
        except:
            pass

    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    if expert_zero >= 5:
        return True

    signup_str = signals.get("signup_date", "")
    try:
        if int(signup_str[:4]) >= 2025 and signals.get("endorsements_received", 0) > 500:
            return True
    except:
        pass

    if (signals.get("profile_completeness_score", 0) == 100
            and len(career) == 0 and len(skills) == 0):
        return True

    return False


# ─────────────────────────────────────────
# RULE-BASED SCORING
# ─────────────────────────────────────────

def rule_score(candidate):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    score = 0

    # --- Current title ---
    current_title = profile.get("current_title", "").lower()
    if any(t in current_title for t in BAD_TITLES):
        score -= 15
    if any(t in current_title for t in GOOD_TITLES):
        score += 5

    # --- Skills ---
    for skill in skills:
        name = skill.get("name", "").lower()
        proficiency = skill.get("proficiency", "beginner")
        duration = skill.get("duration_months", 0)
        endorsements = skill.get("endorsements", 0)
        if any(req in name for req in REQUIRED_SKILLS) or name in REQUIRED_SKILLS:
            base = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}.get(proficiency, 1)
            trust = 1.0
            if duration > 12: trust += 0.2
            if endorsements > 10: trust += 0.1
            if endorsements > 50: trust += 0.1
            score += base * trust

    # Skill assessments on platform
    for skill_name, val in signals.get("skill_assessment_scores", {}).items():
        if any(req in skill_name.lower() for req in REQUIRED_SKILLS):
            score += val / 100 * 3

    # --- Career ---
    for job in career:
        title = job.get("title", "").lower()
        company = job.get("company", "").lower()
        duration = job.get("duration_months", 0)
        desc = job.get("description", "").lower()

        if any(t in title for t in BAD_TITLES):
            score -= 3
            continue
        if any(bc in company for bc in BAD_COMPANIES):
            score -= 2
            continue
        if any(t in title for t in GOOD_TITLES):
            score += 3
        if duration >= 36: score += 2
        elif duration >= 18: score += 1

        kws = ["retrieval", "ranking", "embedding", "search", "nlp",
               "recommendation", "vector", "llm", "ml", "ai"]
        score += min(sum(1 for kw in kws if kw in desc) * 0.5, 3)

    # --- Experience years ---
    yoe = profile.get("years_of_experience", 0)
    if 5 <= yoe <= 9: score += 15
    elif 4 <= yoe < 5: score += 12
    elif 9 < yoe <= 12: score += 11
    elif 3 <= yoe < 4: score += 8
    elif yoe > 12: score += 7
    else: score += max(0, yoe * 1.5)

    # --- Behavioral signals ---
    if signals.get("open_to_work_flag", False): score += 4

    last_active_str = signals.get("last_active_date", "")
    try:
        days_inactive = (date(2026, 6, 27) -
                         datetime.strptime(last_active_str, "%Y-%m-%d").date()).days
        if days_inactive <= 7: score += 5
        elif days_inactive <= 30: score += 4
        elif days_inactive <= 90: score += 2
        elif days_inactive > 180: score -= 3
    except:
        pass

    score += signals.get("recruiter_response_rate", 0) * 3

    notice = signals.get("notice_period_days", 90)
    if notice <= 15: score += 3
    elif notice <= 30: score += 2
    elif notice <= 60: score += 1
    elif notice > 90: score -= 1

    github = signals.get("github_activity_score", -1)
    if github >= 70: score += 3
    elif github >= 40: score += 2
    elif github >= 10: score += 1

    score += signals.get("profile_completeness_score", 0) / 100 * 2
    score += signals.get("interview_completion_rate", 0) * 2

    # --- Location ---
    location = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    willing = signals.get("willing_to_relocate", False)
    if country not in ["india", "in", ""]:
        score -= 10
    else:
        for pref in PREFERRED_LOCATIONS:
            if pref in location: score += 5; break
        else:
            for good in GOOD_LOCATIONS:
                if good in location: score += 3; break
            else:
                if willing: score += 2

    # --- Education ---
    for edu in candidate.get("education", []):
        tier = edu.get("tier", "unknown")
        field = edu.get("field_of_study", "").lower()
        degree = edu.get("degree", "").lower()
        relevant = ["computer science", "machine learning", "ai", "data science",
                    "information technology", "statistics", "mathematics", "engineering"]
        if any(f in field for f in relevant): score += 1
        if tier == "tier_1": score += 2
        elif tier == "tier_2": score += 1
        if "phd" in degree or "doctorate" in degree: score += 1

    return score


# ─────────────────────────────────────────
# PROFILE TEXT BUILDER
# ─────────────────────────────────────────

def build_profile_text(candidate):
    parts = []
    profile = candidate.get("profile", {})
    for field in ["headline", "summary", "current_title"]:
        if profile.get(field):
            parts.append(profile[field])
    for job in candidate.get("career_history", []):
        if job.get("title"): parts.append(job["title"])
        if job.get("description"): parts.append(job["description"][:300])
    for skill in candidate.get("skills", []):
        if skill.get("name"): parts.append(skill["name"])
    for cert in candidate.get("certifications", []):
        if cert.get("name"): parts.append(cert["name"])
    return " ".join(parts)[:1000]


# ─────────────────────────────────────────
# REASONING
# ─────────────────────────────────────────

def generate_reasoning(candidate, semantic_score):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    title = profile.get("current_title", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")
    notice = signals.get("notice_period_days", 999)
    open_work = signals.get("open_to_work_flag", False)
    top_skills = [s["name"] for s in candidate.get("skills", [])
                  if s.get("proficiency") in ["advanced", "expert"]][:3]

    parts = [f"{title} with {yoe:.0f} yrs exp"]
    if top_skills: parts.append(f"skilled in {', '.join(top_skills)}")
    if location: parts.append(f"based in {location}")
    if open_work: parts.append("open to work")
    if notice <= 30: parts.append(f"notice {notice}d")
    elif notice > 90: parts.append(f"long notice ({notice}d)")
    if semantic_score > 0.45: parts.append("strong semantic match to JD")

    return ("; ".join(parts) + ".")[:300]


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="candidates.jsonl")
    parser.add_argument("--out", default="alphacoders.csv")
    parser.add_argument("--top-n", type=int, default=500,
                        help="Number of rule-based top candidates to re-rank semantically")
    args = parser.parse_args()

    # Step 1: Load
    print("Loading candidates...")
    candidates = []
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"Loaded {len(candidates)} candidates.")

    # Step 2: Filter honeypots
    print("Filtering honeypots...")
    valid = [c for c in candidates if not is_honeypot(c)]
    print(f"Removed {len(candidates)-len(valid)} honeypots. {len(valid)} remaining.")

    # Step 3: Rule-based scoring on ALL valid candidates (fast)
    print("Running rule-based scoring on all candidates...")
    scored = []
    for c in tqdm(valid):
        scored.append((rule_score(c), c))
    scored.sort(key=lambda x: (-x[0], x[1].get("candidate_id", "")))

    # Step 4: Take top-N for semantic re-ranking
    top_n = min(args.top_n, len(scored))
    top_candidates = scored[:top_n]
    print(f"Top {top_n} selected for semantic re-ranking.")

    # Step 5: Load model and encode only top-N
    print("Loading semantic model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Encoding JD...")
    jd_emb = model.encode([JD_TEXT], show_progress_bar=False)

    print(f"Encoding top {top_n} candidate profiles...")
    texts = [build_profile_text(c) for _, c in top_candidates]
    profile_embs = model.encode(texts, batch_size=64, show_progress_bar=True)

    similarities = cosine_similarity(jd_emb, profile_embs)[0]

    # Step 6: Hybrid scoring
    print("Computing hybrid scores...")
    results = []
    max_rule = max(s for s, _ in top_candidates) or 1
    for i, (rscore, candidate) in enumerate(top_candidates):
        rule_norm = rscore / max_rule        # normalize rule score 0-1
        semantic = float(similarities[i])   # already 0-1

        hybrid = round(0.50 * semantic + 0.50 * rule_norm, 4)

        results.append({
            "candidate_id": candidate.get("candidate_id"),
            "score": hybrid,
            "semantic": semantic,
            "rule": rscore,
            "candidate": candidate,
        })

    results.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    top100 = results[:100]

    # Step 7: Write CSV
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, item in enumerate(top100, start=1):
            reasoning = generate_reasoning(item["candidate"], item["semantic"])
            writer.writerow([item["candidate_id"], rank, item["score"], reasoning])

    print(f"\nDone! Written to {args.out}")
    print("Top 5 candidates:")
    for i, item in enumerate(top100[:5], 1):
        p = item["candidate"]["profile"]
        print(f"  {i}. {item['candidate_id']} | {p.get('current_title')} | "
              f"{p.get('years_of_experience')}yrs | "
              f"score={item['score']} (sem={item['semantic']:.3f}, rule={item['rule']:.1f})")


if __name__ == "__main__":
    main()