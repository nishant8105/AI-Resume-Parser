#!/usr/bin/env python3
"""
AI Resume Parser — Standalone CLI
Parses PDF/DOCX resumes and outputs structured JSON with:
  name, companies, skills, predicted_industry, confidence, raw_text_preview

Usage:
    python parse_resume.py --file resume.pdf
    python parse_resume.py --file resume.docx --format json
"""

import argparse
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Lazy imports — give clear errors when a dependency is missing
# ---------------------------------------------------------------------------

def _require(module_name, install_hint=None):
    """Import and return a module, or exit with a helpful message."""
    try:
        return __import__(module_name)
    except ImportError:
        hint = install_hint or f"pip install {module_name}"
        print(
            f"ERROR: Required package '{module_name}' is not installed.\n"
            f"  Install it with: {hint}",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Paths — always resolved relative to *this* file so the script works from
# any working directory.
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"


# ═══════════════════════════════════════════════════════════════════════════
# 1. PDF Extraction
# ═══════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(filepath: Path) -> str:
    """Extract text from a PDF file. Handles encrypted & malformed PDFs."""
    pypdf = _require("pypdf")
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(filepath))

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError(
                    "The PDF is password-protected and cannot be read."
                ) from exc

        pages = []
        for page in reader.pages:
            try:
                text = page.extract_text()
                if text:
                    pages.append(text)
            except Exception:
                continue

        return "\n".join(pages).strip()

    except PdfReadError as exc:
        raise ValueError(f"Corrupted or invalid PDF file: {exc}") from exc


# ═══════════════════════════════════════════════════════════════════════════
# 2. DOCX Extraction
# ═══════════════════════════════════════════════════════════════════════════

def extract_text_from_docx(filepath: Path) -> str:
    """Extract text from a DOCX file (paragraphs + tables)."""
    _require("docx", "pip install python-docx")
    from docx import Document

    try:
        document = Document(str(filepath))
    except Exception as exc:
        raise ValueError(f"Could not open DOCX file: {exc}") from exc

    paragraphs = []

    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    seen_cells = set()
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_id = id(cell._tc)
                if cell_id not in seen_cells:
                    seen_cells.add(cell_id)
                    text = cell.text.strip()
                    if text:
                        paragraphs.append(text)

    return "\n".join(paragraphs).strip()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Named-Entity Recognition (spaCy)
# ═══════════════════════════════════════════════════════════════════════════

def _load_spacy_model(disable=None):
    """Load en_core_web_sm with a friendly error when missing."""
    spacy = _require("spacy")
    try:
        return spacy.load("en_core_web_sm", disable=disable or [])
    except OSError:
        print(
            "ERROR: spaCy model 'en_core_web_sm' is not installed.\n"
            "  Install it with: python -m spacy download en_core_web_sm",
            file=sys.stderr,
        )
        sys.exit(1)


_ORG_BLOCKLIST = {
    # Technology names spaCy commonly misclassifies as ORG
    "aws", "gcp", "azure", "devops", "bigquery", "ci", "cd", "ci/cd",
    "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
    "spark", "hadoop", "docker", "kubernetes", "jenkins", "linux", "git",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "spring", "java", "javascript", "typescript", "python", "ruby", "rust",
    "go", "scala", "php", "html", "css", "sql", "mysql", "postgresql",
    "mongodb", "redis", "oracle", "nosql", "graphql", "jira", "s3",
    "lambda", "ec2", "gke", "agile", "scrum", "agile/scrum",
    # Common false-positive fragments
    "gpa", "hr", "ml", "ai", "nlp", "ehr",
}


def _is_valid_entity(text: str) -> bool:
    """Filter out noisy NER results (bullet fragments, single chars, etc.)."""
    text = text.strip()
    if len(text) < 2:
        return False
    # Reject strings starting with bullet characters or symbols
    if text[0] in "•●○■□▪▸–—-":
        return False
    # Reject if it looks like a sentence fragment (contains newlines or is too long)
    if "\n" in text or len(text) > 80:
        return False
    # Reject known tech-term false positives
    if text.lower() in _ORG_BLOCKLIST:
        return False
    # Reject if it starts with common resume verbs (misidentified ORG)
    lower = text.lower()
    if lower.startswith(("software development", "senior ", "junior ")):
        return False
    # Reject if mostly non-alpha (noise)
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    if alpha_ratio < 0.5:
        return False
    return True


def extract_entities(text: str) -> dict:
    """
    Extract person names and organizations from resume text using spaCy NER.
    Returns {"name": str | None, "companies": list[str]}.
    """
    nlp = _load_spacy_model()
    doc = nlp(text)

    names = []
    organizations = []

    entity_map = {
        "PERSON": names,
        "ORG": organizations,
        "FAC": organizations,
    }

    for ent in doc.ents:
        target = entity_map.get(ent.label_)
        if target is not None:
            value = ent.text.strip()
            if value and value not in target and _is_valid_entity(value):
                target.append(value)

    return {
        "name": names[0] if names else None,
        "companies": organizations,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. Skills Extraction (regex-based)
# ═══════════════════════════════════════════════════════════════════════════

SKILLS = [
    # Software Engineering & IT
    "python", "java", "c++", "c#", "c", "javascript", "typescript", "php",
    "ruby", "rust", "go", "scala", "html", "css", "react", "angular", "vue",
    "node.js", "django", "flask", "fastapi", "spring", "asp.net", "git",
    "linux", "docker", "kubernetes", "aws", "azure", "google cloud", "gcp",
    "devops", "ci/cd", "microservices", "rest api", "graphql", "agile",
    "scrum", "jira",
    # Data Science, ML & AI
    "sql", "mysql", "postgresql", "mongodb", "redis", "oracle", "nosql",
    "machine learning", "deep learning", "natural language processing", "nlp",
    "computer vision", "artificial intelligence", "data science",
    "data analysis", "data visualization", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "keras", "transformers", "bert", "excel",
    "power bi", "tableau", "bigquery", "spark", "hadoop",
    # Finance, Accounting & Banking
    "accounting", "financial analysis", "financial modeling", "auditing",
    "taxation", "budgeting", "quickbooks", "sap", "tally", "risk management",
    "investment banking", "portfolio management", "credit analysis",
    "general ledger", "balance sheet", "reconciliation", "compliance", "aml",
    "kyc",
    # Human Resources & Recruitment
    "recruitment", "human resources", "talent acquisition", "onboarding",
    "employee relations", "payroll", "performance management", "hris",
    "workday", "labor law", "training and development",
    # Sales, Marketing & Business Development
    "sales", "marketing", "business development", "crm", "salesforce",
    "lead generation", "market research", "digital marketing", "seo", "sem",
    "content marketing", "social media marketing", "negotiation",
    "client relations", "cold calling", "brand management",
    # Healthcare & Medical
    "patient care", "clinical research", "nursing", "medical coding", "hipaa",
    "healthcare management", "pharmacology", "triage", "ehr", "vital signs",
    "phlebotomy", "cpr",
    # Legal & Advocate
    "litigation", "legal research", "contract negotiation",
    "intellectual property", "due diligence", "corporate law",
    "legal drafting", "arbitration", "dispute resolution",
    # Engineering & Construction
    "autocad", "solidworks", "catia", "matlab", "mechanical design",
    "electrical engineering", "civil engineering", "structural analysis",
    "hvac", "plc", "scada", "revit", "construction management",
    "safety standards", "qa/qc",
    # Aviation & Automotive
    "flight operations", "avionics", "aerospace", "faa regulations",
    "aircraft maintenance", "automotive engineering", "diagnostics",
    "vehicle dynamics", "powertrain",
    # Culinary & Chef
    "culinary arts", "menu planning", "food safety", "haccp",
    "kitchen management", "inventory management", "pastry", "catering",
    "recipe development",
    # Fitness & Wellness
    "personal training", "nutrition", "strength and conditioning",
    "exercise physiology", "wellness coaching", "kinesiology",
    # Education & Teaching
    "curriculum development", "classroom management", "lesson planning",
    "instructional design", "pedagogy", "educational technology", "tutoring",
    # General & Soft Skills
    "project management", "communication", "leadership", "problem solving",
    "strategic planning", "critical thinking", "team management",
    "customer service",
]


def _build_skill_pattern(skill: str) -> re.Pattern:
    """Compile a word-boundary regex for a skill string."""
    escaped = re.escape(skill.lower())
    if skill.lower() == "c":
        return re.compile(r"(?<![a-z0-9])c(?![a-z0-9+#])", re.IGNORECASE)
    return re.compile(
        r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])", re.IGNORECASE
    )


_COMPILED_SKILLS = [(s, _build_skill_pattern(s)) for s in SKILLS]


def extract_skills(text: str) -> list[str]:
    """Return a sorted, deduplicated list of skills found in *text*."""
    if not text or not isinstance(text, str):
        return []
    text_lower = text.lower()
    found = [skill for skill, pat in _COMPILED_SKILLS if pat.search(text_lower)]
    return sorted(set(found))


# ═══════════════════════════════════════════════════════════════════════════
# 5. Text Cleaning (for the ML classifier)
# ═══════════════════════════════════════════════════════════════════════════

SYMBOL_REPLACEMENTS = [
    (re.compile(r"(?<!\w)c\+\+(?!\w)", re.IGNORECASE), "cplusplus"),
    (re.compile(r"(?<!\w)c\#(?!\w)", re.IGNORECASE), "csharp"),
    (re.compile(r"(?<!\w)\.net(?!\w)", re.IGNORECASE), "dotnet"),
    (re.compile(r"(?<!\w)node\.js(?!\w)", re.IGNORECASE), "nodejs"),
]


def clean_text(text: str) -> str:
    """
    Normalise resume text for ML classification:
    lowercase → protect symbols → strip URLs/HTML/noise → lemmatise.
    """
    if not isinstance(text, str):
        return ""

    nltk = _require("nltk")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    from nltk.corpus import stopwords
    stop_words = set(stopwords.words("english"))

    nlp = _load_spacy_model(disable=["parser", "ner"])

    text = text.lower()
    for pat, repl in SYMBOL_REPLACEMENTS:
        text = pat.sub(repl, text)

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if token.text not in stop_words
        and not token.is_punct
        and len(token.text.strip()) > 1
    ]
    return " ".join(tokens)


# ═══════════════════════════════════════════════════════════════════════════
# 6. Industry Classification (Logistic Regression + TF-IDF)
# ═══════════════════════════════════════════════════════════════════════════

def predict_industry(raw_text: str) -> dict:
    """
    Predict the industry category for the resume text.
    Returns {"predicted_industry": str, "confidence": float}.
    """
    joblib = _require("joblib")
    _require("numpy")
    _require("sklearn", "pip install scikit-learn")

    model_path = MODELS_DIR / "logistic_regression.pkl"
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"

    if not model_path.exists():
        print(
            f"ERROR: Model file not found at {model_path}",
            file=sys.stderr,
        )
        sys.exit(1)
    if not vectorizer_path.exists():
        print(
            f"ERROR: Vectorizer file not found at {vectorizer_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    cleaned = clean_text(raw_text)
    features = vectorizer.transform([cleaned])

    prediction = model.predict(features)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        import numpy as np
        probas = model.predict_proba(features)[0]
        confidence = round(float(np.max(probas)), 4)

    return {
        "predicted_industry": str(prediction),
        "confidence": confidence,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 7. Main CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_resume(filepath: Path) -> dict:
    """Full pipeline: extract text → entities → skills → classify."""
    ext = filepath.suffix.lower()

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(filepath)
    elif ext in (".docx", ".doc"):
        raw_text = extract_text_from_docx(filepath)
    else:
        print(
            f"ERROR: Unsupported file extension '{ext}'. "
            "Only .pdf and .docx are supported.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not raw_text:
        print("ERROR: No text could be extracted from the file.", file=sys.stderr)
        sys.exit(1)

    entities = extract_entities(raw_text)
    skills = extract_skills(raw_text)
    industry = predict_industry(raw_text)

    return {
        "name": entities["name"],
        "companies": entities["companies"],
        "skills": skills,
        "predicted_industry": industry["predicted_industry"],
        "confidence": industry["confidence"],
        "raw_text_preview": raw_text[:300],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Parse a PDF or DOCX resume and output structured JSON.",
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Path to the resume file (PDF or DOCX).",
    )
    parser.add_argument(
        "--format",
        choices=["json"],
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args()

    filepath = Path(args.file).resolve()

    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    result = parse_resume(filepath)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
