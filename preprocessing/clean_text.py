import re
import nltk
import spacy

# Ensure NLTK stopwords are downloaded safely without network delays if present
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))

# Load spaCy model with error handling
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    try:
        # Fallback to downloading if missing
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except Exception as error:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not available. "
            "Please run: python -m spacy download en_core_web_sm"
        ) from error

# Replacements to preserve programming languages and symbols from being stripped by tokenizers
SYMBOL_REPLACEMENTS = [
    (re.compile(r"(?<!\w)c\+\+(?!\w)", re.IGNORECASE), "cplusplus"),
    (re.compile(r"(?<!\w)c\#(?!\w)", re.IGNORECASE), "csharp"),
    (re.compile(r"(?<!\w)\.net(?!\w)", re.IGNORECASE), "dotnet"),
    (re.compile(r"(?<!\w)node\.js(?!\w)", re.IGNORECASE), "nodejs"),
]


def clean_text(text):
    """
    Clean and normalize resume text:
    - Lowercase conversion
    - URL, HTML tag, and noise removal
    - Preservation of technical tokens (C++, C#, .NET, Node.js)
    - Stopword removal and lemmatization via spaCy
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Protect technical language terms before stripping punctuation
    for pattern, replacement in SYMBOL_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove special characters, keeping alphanumeric and whitespace
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Collapse extra whitespaces
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # Process text using spaCy
    doc = nlp(text)

    cleaned_words = [
        token.lemma_
        for token in doc
        if token.text not in stop_words and not token.is_punct and len(token.text.strip()) > 1
    ]

    return " ".join(cleaned_words)


if __name__ == "__main__":
    sample_text = """
    I am working as a Senior C# and C++ Developer with .NET, Node.js and Python.
    I have extensive experience in Machine Learning and NLP.
    """
    result = clean_text(sample_text)
    print("Original Text:\n", sample_text)
    print("Cleaned Text:\n", result)
