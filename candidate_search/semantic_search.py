from sklearn.metrics.pairwise import cosine_similarity


def search_resumes(query, resumes, vectorizer, top_n=10, resume_vectors=None):
    """
    Search resume text using TF-IDF cosine similarity.

    `resumes`: pandas Series, list of strings, or None if resume_vectors is provided.
    `vectorizer`: fitted TfidfVectorizer.
    `top_n`: maximum number of matches to return.
    `resume_vectors`: optional precomputed TF-IDF matrix for instant searching.
    Returns a list of (row_position, similarity_score) pairs.
    """
    if not query or not str(query).strip():
        return []

    if resume_vectors is None:
        if resumes is None:
            return []
        resume_texts = (
            list(resumes.fillna("").astype(str))
            if hasattr(resumes, "fillna")
            else [str(text) for text in resumes]
        )
        if not resume_texts:
            return []
        resume_vectors = vectorizer.transform(resume_texts)

    query_vector = vectorizer.transform([str(query)])
    scores = cosine_similarity(query_vector, resume_vectors).flatten()

    ranked_positions = scores.argsort()[::-1][:top_n]

    return [
        (int(position), float(scores[position]))
        for position in ranked_positions
        if scores[position] > 0
    ]
