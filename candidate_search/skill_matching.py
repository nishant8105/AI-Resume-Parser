def calculate_skill_match(candidate_skills, required_skills):
    """
    Return the percentage (0-100) of required skills found in a candidate.
    Handles None, empty lists, or malformed inputs gracefully.
    """
    if not candidate_skills or not required_skills:
        return 0.0

    candidate_set = {
        str(skill).strip().lower() for skill in candidate_skills if str(skill).strip()
    }
    required_set = {
        str(skill).strip().lower() for skill in required_skills if str(skill).strip()
    }

    if not required_set:
        return 0.0

    matched = candidate_set.intersection(required_set)
    return (len(matched) / len(required_set)) * 100.0


def find_matching_skills(candidate_skills, required_skills):
    """Return a sorted list of matching skills found in both candidate and required skills."""
    if not candidate_skills or not required_skills:
        return []

    candidate_set = {
        str(skill).strip().lower() for skill in candidate_skills if str(skill).strip()
    }
    required_set = {
        str(skill).strip().lower() for skill in required_skills if str(skill).strip()
    }

    return sorted(candidate_set.intersection(required_set))
