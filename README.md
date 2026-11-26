# AI-Powered Resume Parser & Talent Matcher

An end-to-end Machine Learning and Natural Language Processing (NLP) system that parses resume documents (PDF and DOCX), extracts candidate entities and skills, classifies resumes into 24 industry categories using fine-tuned Transformers, and provides semantic candidate search and ranking.

---

## 🌟 Key Features

1. **Multi-Format Document Parsing**
   - Supports both `.pdf` and `.docx` resumes.
   - Robust extraction handling tables, merged layout cells, and unencrypted documents.

2. **Named Entity Recognition (NER) & Skill Extraction**
   - Extracts candidate names, organizations/companies, locations, and dates using spaCy.
   - Pre-compiled, high-performance regex skill extractor covering 100+ domain skills across 24 industry categories.

3. **Multi-Model Job Category Classification**
   - Classical Machine Learning: **Logistic Regression** and **Multinomial Naive Bayes** with TF-IDF.
   - Deep Learning: **Word2Vec + LSTM** and **Word2Vec + GRU**.
   - Transformers: Fine-tuned **DistilBERT**, **BERT**, and **RoBERTa** achieving up to **79.9% accuracy**.

4. **Semantic Candidate Search & Adaptive Ranking**
   - Combines required skill overlap with TF-IDF cosine similarity.
   - **Adaptive Weighting**: Dynamically adjusts when recruiters provide only skills, only a role description query, or both.
   - Pre-indexed candidate features deliver sub-second search results across thousands of resumes.

5. **Interactive Streamlit Web Interface**
   - **Resume Parser Tab**: Upload a resume, view extracted NER entities and skills, and predict category with model selection.
   - **Candidate Search Tab**: Filter and rank candidates with real-time score adjustments and visualization.
   - **Analytics Dashboard**: Overview of industry distribution and model accuracy leaderboards.

6. **Model Explainability**
   - Logistic Regression feature importance plots.
   - t-SNE 2D category clustering visualizations.
   - Transformer self-attention heatmaps.

---

## 📊 Model Performance Comparison

Evaluated on a 20% stratified test set across 24 distinct job categories:

| Model Architecture | Accuracy | Precision (Macro) | Recall (Macro) | F1 Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **DistilBERT** (Transformer) | **79.88%** | **74.03%** | **73.63%** | **73.10%** |
| **BERT** (Transformer) | **79.28%** | **74.37%** | **73.03%** | **72.17%** |
| **RoBERTa** (Transformer) | **77.46%** | **70.94%** | **71.74%** | **70.68%** |
| **Logistic Regression** (TF-IDF) | **66.00%** | **63.06%** | **60.89%** | **59.77%** |
| **Naive Bayes** (TF-IDF) | **55.53%** | **56.38%** | **50.39%** | **47.15%** |
| **Word2Vec + LSTM** | **27.16%** | **22.89%** | **24.50%** | **20.99%** |
| **Word2Vec + GRU** | **24.35%** | **18.11%** | **21.91%** | **18.64%** |

---

## 🛠️ Project Structure

```text
├── app/
│   ├── app.py                      # Main Streamlit web application
│   ├── prediction.py               # Inference service for Classical & Transformer models
│   ├── visualization.py            # Streamlit charts & leaderboards
├── candidate_search/
│   ├── candidate_ranking.py        # Hybrid skill + semantic candidate ranker
│   ├── semantic_search.py          # TF-IDF cosine similarity search
│   ├── skill_matching.py           # Skill overlap and intersection calculator
├── explainability/
│   ├── attention_visualization.py  # Transformer attention heatmaps
│   ├── feature_importance.py       # Logistic Regression coefficient plots
│   ├── model_comparison.py         # Model accuracy comparison bar chart
│   ├── tsne_visualization.py       # t-SNE 2D cluster projection
├── models/
│   ├── classical_ml/               # TF-IDF, Naive Bayes, Logistic Regression trainers
│   ├── deep_learning/              # Word2Vec, LSTM, GRU, BERT, DistilBERT, RoBERTa
│   └── saved_models/               # Serialized weights, tokenizers, checkpoints
├── preprocessing/
│   ├── clean_text.py               # Text cleaning with symbol preservation & lemmatization
│   ├── data_analysis.py            # Dataset exploration & category breakdowns
│   └── data_collection.py          # Raw dataset loaders
├── resume_parser/
│   ├── docx_extractor.py           # DOCX text & deduplicated table extractor
│   ├── ner_extractor.py            # spaCy Named Entity Recognition
│   ├── pdf_extractor.py            # Robust PDF reader with encryption safeguards
│   └── skills_extractor.py         # High-speed precompiled regex skill extractor
├── main.py                         # Pipeline orchestration (Phases 1-4)
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Virtual Environment

Python 3.10 - 3.12 is recommended. Create and activate a virtual environment:

```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Launch the Web Application

Start the interactive Streamlit dashboard:

```bash
streamlit run app/app.py
```

Open your browser to `http://localhost:8501`.

---

## 🔄 Running the Pipeline (`main.py`)

The pipeline in `main.py` is divided into 4 modular phases controlled by configuration flags at the top of the file:

```python
RUN_PHASE1 = False       # Data preprocessing & text cleaning
RUN_PHASE2 = False       # Classical ML models (TF-IDF + Naive Bayes + Logistic Regression)
RUN_PHASE3 = False       # Deep Learning & Transformers (Word2Vec, LSTM, GRU, BERT, etc.)
RUN_PHASE4 = True        # Explainability (Feature Importance, t-SNE, Attention, Comparison)
```

Run the pipeline:

```bash
python main.py
```
