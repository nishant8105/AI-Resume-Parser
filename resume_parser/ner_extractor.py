import spacy


def load_ner_model():
    """Load the small English spaCy model used for named-entity extraction."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError as error:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Run: python -m spacy download en_core_web_sm"
        ) from error


def extract_entities(text, nlp=None):
    """
    Extract useful resume entities.

    Returns a dictionary containing person names, organizations,
    dates, locations, and other detected entities.
    """
    if nlp is None:
        nlp = load_ner_model()

    doc = nlp(text)

    entity_types = {
        "PERSON": "names",
        "ORG": "organizations",
        "DATE": "dates",
        "GPE": "locations",
        "LOC": "locations",
        "NORP": "groups",
        "FAC": "organizations"
    }

    results = {
        "names": [],
        "organizations": [],
        "dates": [],
        "locations": [],
        "groups": [],
        "other_entities": []
    }

    for entity in doc.ents:
        key = entity_types.get(entity.label_)
        value = entity.text.strip()

        if not value:
            continue

        if key:
            if value not in results[key]:
                results[key].append(value)
        else:
            item = {
                "text": value,
                "label": entity.label_
            }
            if item not in results["other_entities"]:
                results["other_entities"].append(item)

    return results
