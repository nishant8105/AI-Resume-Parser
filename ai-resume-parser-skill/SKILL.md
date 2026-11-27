---
name: ai-resume-parser
description: >
  Parse PDF and DOCX resumes to extract the candidate's name, companies,
  technical and soft skills, and predict their industry category across
  24 industries using NLP entity recognition and ML classification.
---

# AI Resume Parser

A lightweight, standalone CLI skill that analyses PDF and DOCX resumes and
returns structured JSON output — ready for agent workflows in Claude Code,
Cursor, Codex, and Agensi.io.

## Purpose & Capabilities

| Extraction         | Method                                            |
|--------------------|---------------------------------------------------|
| **Name**           | spaCy NER (`PERSON` entity, first match)          |
| **Companies**      | spaCy NER (`ORG` / `FAC` entities)                |
| **Skills**         | 120+ precompiled regex patterns across 24 domains |
| **Industry**       | Logistic Regression + TF-IDF (24-class classifier)|
| **Confidence**     | `predict_proba` from the classifier               |
| **Raw text preview** | First 300 characters of extracted text           |

### Supported Industries (24)

`ACCOUNTANT · ADVOCATE · AGRICULTURE · APPAREL · ARTS · AUTOMOBILE · AVIATION
· BANKING · BPO · BUSINESS-DEVELOPMENT · CHEF · CONSTRUCTION · CONSULTANT ·
DESIGNER · DIGITAL-MEDIA · ENGINEERING · FINANCE · FITNESS · HEALTHCARE · HR ·
INFORMATION-TECHNOLOGY · PUBLIC-RELATIONS · SALES · TEACHER`

---

## Prerequisites & Setup

**Python:** 3.9 or later.

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Download the required spaCy language model (~12 MB)
python -m spacy download en_core_web_sm
```

> **Note:** NLTK stopwords are downloaded automatically on first run if missing.

---

## Usage / Execution

```bash
python scripts/parse_resume.py --file "<path_to_resume.pdf_or_docx>"
```

The script outputs clean JSON to `stdout`. Errors go to `stderr` with a
non-zero exit code.

### CLI Arguments

| Flag       | Required | Default | Description                        |
|------------|----------|---------|------------------------------------|
| `--file`   | Yes      | —       | Path to a `.pdf` or `.docx` resume |
| `--format` | No       | `json`  | Output format (currently `json`)   |

### Example

```bash
python scripts/parse_resume.py --file examples/sample_resume.docx
```

---

## Output Schema & Interpretation

The script prints a single JSON object:

```json
{
  "name": "Priya Sharma",
  "companies": ["Google", "Infosys", "TCS"],
  "skills": ["aws", "docker", "java", "python", "react"],
  "predicted_industry": "INFORMATION-TECHNOLOGY",
  "confidence": 0.8742,
  "raw_text_preview": "Priya Sharma  Senior Software Engineer ..."
}
```

| Field                | Type           | Notes                                              |
|----------------------|----------------|----------------------------------------------------|
| `name`               | `string\|null` | First PERSON entity; `null` if none detected        |
| `companies`          | `string[]`     | Unique organisations found by NER                   |
| `skills`             | `string[]`     | Sorted, deduplicated skills matching the skill list |
| `predicted_industry` | `string`       | One of the 24 industry labels                       |
| `confidence`         | `float\|null`  | Classifier probability (0–1); `null` if unavailable |
| `raw_text_preview`   | `string`       | First 300 chars of extracted text for verification  |

### How to present results to the user

1. Lead with **name** and **predicted industry** (with confidence %).
2. List **skills** as comma-separated tags.
3. List **companies** as work-experience highlights.
4. If `confidence < 0.5`, note that the prediction is uncertain and suggest
   the user verify manually.

---

## Error Handling

| Scenario                  | Behaviour                                     | Exit Code |
|---------------------------|-----------------------------------------------|-----------|
| File not found            | Prints clear error to stderr                  | 1         |
| Unsupported extension     | Prints supported formats to stderr            | 1         |
| Encrypted / corrupt PDF   | Raises ValueError with descriptive message    | 1         |
| spaCy model missing       | Prints install command to stderr              | 1         |
| Missing Python dependency | Prints install hint to stderr                 | 1         |
| Successful parse          | Prints JSON to stdout                         | 0         |

---

## Optional: Job-Matching Extension (Agensi Tools)

After parsing a resume, the agent can help the user find matching job
opportunities by combining the extracted `skills` and `predicted_industry`
with live job-search tools.

### Recommended Workflow

1. **Parse the resume** using this skill to obtain `skills` and
   `predicted_industry`.
2. **Build a search query** from the top skills and industry label — for
   example: `"python react aws software engineer"`.
3. **Search live job listings** using Agensi's external job-search tools:
   - **Indeed** — broad job market coverage
   - **Google Jobs** — aggregated listings across sources
   - **Y Combinator / Work at a Startup** — startup-focused roles
4. **Rank and present** the top 5–10 matches, highlighting:
   - Skill overlap (how many of the candidate's skills match the listing)
   - Industry alignment (does the listing match `predicted_industry`?)
   - Location and seniority fit (if available from the resume text)

This extension is optional and depends on the availability of external
job-search tools in the agent's environment.
