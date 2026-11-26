import pandas as pd
from candidate_search.skill_matching import (
    calculate_skill_match,
    find_matching_skills
)
from candidate_search.semantic_search import search_resumes
from resume_parser.skills_extractor import extract_skills


def rank_candidates(
    candidates,
    required_skills=None,
    query="",
    vectorizer=None,
    top_n=10,
    skill_weight=0.6,
    semantic_weight=0.4,
    resume_vectors=None
):
    """
    Rank candidate resumes using required-skill overlap and TF-IDF semantic similarity.

    Features adaptive weighting:
    - If only skills are specified, skill overlap drives 100% of the score.
    - If only semantic query is specified, semantic similarity drives 100% of the score.
    - If both are specified, they are normalized and combined according to skill_weight & semantic_weight.
    """
    if "Cleaned_Resume" not in candidates.columns:
        raise ValueError("Candidate data must contain 'Cleaned_Resume'.")

    result = candidates.copy().reset_index(drop=True)
    result["Cleaned_Resume"] = result["Cleaned_Resume"].fillna("").astype(str)

    # 1. Prepare Skills List
    if "Skills_List" in result.columns:
        pass
    elif "Skills" in result.columns:
        result["Skills_List"] = result["Skills"].apply(
            lambda value: value if isinstance(value, list)
            else [item.strip() for item in str(value).split(",") if item.strip()]
        )
    else:
        # Prefer raw text if available for more accurate skill extraction, else cleaned text
        source_col = "Resume_str" if "Resume_str" in result.columns else "Cleaned_Resume"
        result["Skills_List"] = result[source_col].fillna("").astype(str).apply(extract_skills)

    # 2. Skill Matching
    required_skills = [
        s.strip() for s in (required_skills or []) if str(s).strip()
    ]
    has_skills = len(required_skills) > 0

    if has_skills:
        result["Skill_Match"] = result["Skills_List"].apply(
            lambda skills: calculate_skill_match(skills, required_skills)
        )
        result["Matched_Skills"] = result["Skills_List"].apply(
            lambda skills: ", ".join(find_matching_skills(skills, required_skills))
        )
    else:
        result["Skill_Match"] = 0.0
        result["Matched_Skills"] = ""

    # 3. Semantic Search
    query_str = str(query).strip() if query else ""
    has_query = bool(query_str) and (vectorizer is not None)

    if has_query:
        semantic_results = search_resumes(
            query=query_str,
            resumes=result["Cleaned_Resume"],
            vectorizer=vectorizer,
            top_n=len(result),
            resume_vectors=resume_vectors
        )
        semantic_scores = [0.0] * len(result)
        for row_pos, score in semantic_results:
            semantic_scores[row_pos] = score * 100.0
        result["Semantic_Score"] = semantic_scores
    else:
        result["Semantic_Score"] = 0.0

    # 4. Adaptive Weighting Calculation
    if has_skills and not has_query:
        w_skill, w_sem = 1.0, 0.0
    elif has_query and not has_skills:
        w_skill, w_sem = 0.0, 1.0
    elif has_skills and has_query:
        total = skill_weight + semantic_weight
        w_skill = skill_weight / total if total > 0 else 0.5
        w_sem = semantic_weight / total if total > 0 else 0.5
    else:
        w_skill, w_sem = 0.5, 0.5

    result["Ranking_Score"] = (
        result["Skill_Match"] * w_skill
        + result["Semantic_Score"] * w_sem
    ).round(2)

    result["Skill_Match"] = result["Skill_Match"].round(2)
    result["Semantic_Score"] = result["Semantic_Score"].round(2)

    # 5. Sort and return top candidates
    ranked = result.sort_values(by="Ranking_Score", ascending=False).head(top_n)
    return ranked.reset_index(drop=True)
