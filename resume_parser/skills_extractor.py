import re

# Comprehensive skill dictionary covering all 24 industry categories
SKILLS = [
    # Software Engineering & IT
    "python", "java", "c++", "c#", "c", "javascript", "typescript", "php", "ruby", "rust", "go", "scala",
    "html", "css", "react", "angular", "vue", "node.js", "django", "flask", "fastapi", "spring", "asp.net",
    "git", "linux", "docker", "kubernetes", "aws", "azure", "google cloud", "gcp", "devops", "ci/cd",
    "microservices", "rest api", "graphql", "agile", "scrum", "jira",
    
    # Data Science, ML & AI
    "sql", "mysql", "postgresql", "mongodb", "redis", "oracle", "nosql",
    "machine learning", "deep learning", "natural language processing", "nlp", "computer vision",
    "artificial intelligence", "data science", "data analysis", "data visualization",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "transformers", "bert",
    "excel", "power bi", "tableau", "bigquery", "spark", "hadoop",

    # Finance, Accounting & Banking
    "accounting", "financial analysis", "financial modeling", "auditing", "taxation", "budgeting",
    "quickbooks", "sap", "tally", "risk management", "investment banking", "portfolio management",
    "credit analysis", "general ledger", "balance sheet", "reconciliation", "compliance", "aml", "kyc",

    # Human Resources & Recruitment
    "recruitment", "human resources", "talent acquisition", "onboarding", "employee relations",
    "payroll", "performance management", "hris", "workday", "labor law", "training and development",

    # Sales, Marketing & Business Development
    "sales", "marketing", "business development", "crm", "salesforce", "lead generation",
    "market research", "digital marketing", "seo", "sem", "content marketing", "social media marketing",
    "negotiation", "client relations", "cold calling", "brand management",

    # Healthcare & Medical
    "patient care", "clinical research", "nursing", "medical coding", "hipaa", "healthcare management",
    "pharmacology", "triage", "ehr", "vital signs", "phlebotomy", "cpr",

    # Legal & Advocate
    "litigation", "legal research", "contract negotiation", "intellectual property", "due diligence",
    "corporate law", "legal drafting", "arbitration", "dispute resolution",

    # Engineering & Construction
    "autocad", "solidworks", "catia", "matlab", "mechanical design", "electrical engineering",
    "civil engineering", "structural analysis", "hvac", "plc", "scada", "revit", "construction management",
    "safety standards", "qa/qc",

    # Aviation & Automotive
    "flight operations", "avionics", "aerospace", "faa regulations", "aircraft maintenance",
    "automotive engineering", "diagnostics", "vehicle dynamics", "powertrain",

    # Culinary & Chef
    "culinary arts", "menu planning", "food safety", "haccp", "kitchen management", "inventory management",
    "pastry", "catering", "recipe development",

    # Fitness & Wellness
    "personal training", "nutrition", "strength and conditioning", "exercise physiology",
    "wellness coaching", "kinesiology",

    # Education & Teaching
    "curriculum development", "classroom management", "lesson planning", "instructional design",
    "pedagogy", "educational technology", "tutoring",

    # General & Soft Skills
    "project management", "communication", "leadership", "problem solving", "strategic planning",
    "critical thinking", "team management", "customer service"
]


def _build_skill_pattern(skill):
    """Build a regex pattern that matches the skill as a standalone word or phrase."""
    escaped = re.escape(skill.lower())
    if skill.lower() == "c":
        # Don't match 'c' if it is part of 'c++' or 'c#'
        return re.compile(r"(?<![a-z0-9])c(?![a-z0-9+#])", re.IGNORECASE)
    return re.compile(r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])", re.IGNORECASE)


# Precompile built-in skills once at module load time for blazing-fast lookups
_COMPILED_BUILTIN_SKILLS = [
    (skill, _build_skill_pattern(skill)) for skill in SKILLS
]


def extract_skills(text, skill_list=None):
    """
    Extract skills from text using precompiled regex patterns.
    Returns a sorted list of matched skills.
    """
    if not text or not isinstance(text, str):
        return []

    text_lower = text.lower()
    found_skills = []

    if skill_list is None:
        compiled_list = _COMPILED_BUILTIN_SKILLS
    else:
        compiled_list = [(s, _build_skill_pattern(s)) for s in skill_list]

    for skill, pattern in compiled_list:
        if pattern.search(text_lower):
            found_skills.append(skill)

    return sorted(set(found_skills))
