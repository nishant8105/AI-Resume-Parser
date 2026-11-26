from pathlib import Path
import sys
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from resume_parser.pdf_extractor import extract_text_from_pdf
from resume_parser.docx_extractor import extract_text_from_docx
from resume_parser.ner_extractor import extract_entities, load_ner_model
from resume_parser.skills_extractor import extract_skills
from candidate_search.candidate_ranking import rank_candidates
from app.prediction import (
    load_classical_models,
    load_transformer_model,
    predict_resume_category
)
from app.visualization import (
    show_category_chart,
    show_ranking_chart,
    show_model_comparison_chart
)

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_resume.csv"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "saved_models" / "tfidf_vectorizer.pkl"
COMPARISON_CSV_PATH = PROJECT_ROOT / "results" / "evaluation_results" / "all_model_comparison.csv"


# ==========================================
# CACHED RESOURCE LOADERS
# ==========================================

@st.cache_resource
def get_ner_nlp():
    """Load and cache the spaCy NER pipeline."""
    return load_ner_model()


@st.cache_resource
def get_classical_artifacts(model_name="Logistic Regression"):
    """Load and cache classical ML models and vectorizer."""
    return load_classical_models(model_name)


@st.cache_resource
def get_transformer_artifacts(model_name="DistilBERT"):
    """Load and cache transformer models and tokenizer."""
    return load_transformer_model(model_name)


@st.cache_data
def get_candidate_data():
    """Load processed candidate dataset into memory once."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data
def get_resume_vectors(_vectorizer, cleaned_texts):
    """Precompute and cache TF-IDF vectors for candidate resumes."""
    return _vectorizer.transform(cleaned_texts)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Resume Parser & Talent Matcher",
    page_icon="📄",
    layout="wide"
)

st.title("AI-Powered Resume Parser & Talent Matcher")
st.write(
    "Automated resume analysis, job category classification with Deep Learning & Transformers, "
    "and semantic candidate ranking."
)

tab_resume, tab_search, tab_dashboard = st.tabs(
    ["📄 Resume Parser", "🔍 Candidate Search & Ranking", "📊 Analytics Dashboard"]
)


def read_resume(uploaded_file):
    extension = Path(uploaded_file.name).suffix.lower()
    if extension == ".pdf":
        return extract_text_from_pdf(uploaded_file)
    if extension == ".docx":
        return extract_text_from_docx(uploaded_file)
    raise ValueError("Please upload a PDF or DOCX resume.")


# ==========================================
# TAB 1: RESUME PARSER & PREDICTION
# ==========================================

with tab_resume:
    st.subheader("Upload & Analyze Resume")

    col_upload, col_model = st.columns([3, 2])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload a resume file",
            type=["pdf", "docx"],
            help="Supported formats: PDF, DOCX"
        )
    with col_model:
        selected_model = st.selectbox(
            "Classification Model",
            options=[
                "DistilBERT (Transformer - 79.9% Accuracy)",
                "BERT (Transformer - 79.3% Accuracy)",
                "RoBERTa (Transformer - 77.5% Accuracy)",
                "Logistic Regression (Fast Baseline - 66.0%)",
                "Naive Bayes (Baseline - 55.5%)"
            ],
            index=0,
            help="Choose between fine-tuned deep learning transformers and classical ML models."
        )

    if uploaded_file is not None:
        try:
            with st.spinner("Extracting text and identifying entities..."):
                resume_text = read_resume(uploaded_file)

            if not resume_text:
                st.warning(
                    "No readable text was found in the document. "
                    "If this is a scanned document or image PDF, OCR is required."
                )
            else:
                st.markdown("### Extracted Information")

                # Run NER using cached spaCy model
                nlp = get_ner_nlp()
                entities = extract_entities(resume_text, nlp=nlp)
                skills = extract_skills(resume_text)

                col_entities, col_skills = st.columns([1, 1])

                with col_entities:
                    st.markdown("#### Named Entities (NER)")
                    st.markdown(f"**Candidate Names:** {', '.join(entities['names']) or 'Not detected'}")
                    st.markdown(f"**Organizations / Companies:** {', '.join(entities['organizations']) or 'Not detected'}")
                    st.markdown(f"**Locations:** {', '.join(entities['locations']) or 'Not detected'}")
                    st.markdown(f"**Dates & Tenures:** {', '.join(entities['dates']) or 'Not detected'}")

                with col_skills:
                    st.markdown("#### Extracted Technical & Domain Skills")
                    if skills:
                        st.write(", ".join(skills))
                        st.info(f"Total skills detected: **{len(skills)}**")
                    else:
                        st.write("No recognized skills matched the current dictionary.")

                st.markdown("---")
                st.markdown("#### Job Category Prediction")

                if st.button("Predict Job Category", type="primary"):
                    with st.spinner(f"Classifying resume using {selected_model}..."):
                        from preprocessing.clean_text import clean_text

                        cleaned_text = clean_text(resume_text)

                        # Clean model name for prediction backend
                        if "DistilBERT" in selected_model:
                            model_key = "DistilBERT"
                            m, tok = get_transformer_artifacts("DistilBERT")
                            prediction = predict_resume_category(resume_text, model_type=model_key, model=m, vectorizer=tok)
                        elif "RoBERTa" in selected_model:
                            model_key = "RoBERTa"
                            m, tok = get_transformer_artifacts("RoBERTa")
                            prediction = predict_resume_category(resume_text, model_type=model_key, model=m, vectorizer=tok)
                        elif "BERT" in selected_model:
                            model_key = "BERT"
                            m, tok = get_transformer_artifacts("BERT")
                            prediction = predict_resume_category(resume_text, model_type=model_key, model=m, vectorizer=tok)
                        elif "Naive Bayes" in selected_model:
                            m, vec = get_classical_artifacts("Naive Bayes")
                            prediction = predict_resume_category(cleaned_text, model_type="Naive Bayes", model=m, vectorizer=vec)
                        else:
                            m, vec = get_classical_artifacts("Logistic Regression")
                            prediction = predict_resume_category(cleaned_text, model_type="Logistic Regression", model=m, vectorizer=vec)

                        st.success(f"**Predicted Category:** `{prediction['category']}`")
                        if prediction["confidence"] is not None:
                            st.metric("Model Confidence", f"{prediction['confidence'] * 100:.2f}%")

                with st.expander("View Raw Document Text"):
                    st.text_area("Resume Text Content", resume_text, height=220)

        except Exception as error:
            st.error(f"Error processing resume document: {error}")


# ==========================================
# TAB 2: CANDIDATE SEARCH & RANKING
# ==========================================

with tab_search:
    st.subheader("Semantic Candidate Search & Skill Matcher")

    candidate_data = get_candidate_data()

    if candidate_data is None:
        st.warning(
            f"Processed candidate dataset not found at `{DATA_PATH}`. "
            "Please run Phase 1 preprocessing first."
        )
    elif not VECTORIZER_PATH.exists():
        st.warning(
            f"TF-IDF vectorizer not found at `{VECTORIZER_PATH}`. "
            "Please run Phase 2 training first."
        )
    else:
        st.caption(f"Searching across **{len(candidate_data):,}** pre-indexed candidate resumes.")

        col_q1, col_q2 = st.columns(2)
        with col_q1:
            required_skills_text = st.text_input(
                "Required Skills (comma-separated)",
                placeholder="python, sql, machine learning, aws"
            )
        with col_q2:
            search_query = st.text_input(
                "Job Description / Role Query",
                placeholder="Senior Python developer with experience in cloud pipelines and NLP"
            )

        col_w1, col_w2, col_count = st.columns(3)
        with col_w1:
            skill_w = st.slider("Skill Match Weight", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
        with col_w2:
            sem_w = st.slider("Semantic Similarity Weight", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
        with col_count:
            number_of_candidates = st.slider("Number of Candidates to Display", min_value=1, max_value=50, value=10)

        if st.button("Search & Rank Candidates", type="primary"):
            try:
                with st.spinner("Ranking candidates..."):
                    _, vectorizer = get_classical_artifacts("Logistic Regression")

                    # Precompute/cache resume TF-IDF vectors
                    cleaned_texts = candidate_data["Cleaned_Resume"].fillna("").astype(str).tolist()
                    resume_vectors = get_resume_vectors(vectorizer, cleaned_texts)

                    required_skills = [
                        s.strip() for s in required_skills_text.split(",") if s.strip()
                    ]

                    ranked = rank_candidates(
                        candidates=candidate_data,
                        required_skills=required_skills,
                        query=search_query,
                        vectorizer=vectorizer,
                        top_n=number_of_candidates,
                        skill_weight=skill_w,
                        semantic_weight=sem_w,
                        resume_vectors=resume_vectors
                    )

                if ranked.empty:
                    st.info("No candidates matched your search criteria.")
                else:
                    st.markdown("### Top Ranked Candidates")

                    display_cols = [
                        col for col in [
                            "ID", "Category", "Ranking_Score", "Skill_Match",
                            "Semantic_Score", "Matched_Skills"
                        ] if col in ranked.columns
                    ]

                    # Format columns nicely
                    st.dataframe(
                        ranked[display_cols].rename(columns={
                            "Ranking_Score": "Overall Match (%)",
                            "Skill_Match": "Skill Match (%)",
                            "Semantic_Score": "Semantic Match (%)",
                            "Matched_Skills": "Overlapping Skills"
                        }),
                        use_container_width=True
                    )

                    show_ranking_chart(ranked)

            except Exception as error:
                st.error(f"Candidate ranking failed: {error}")


# ==========================================
# TAB 3: ANALYTICS & MODEL BENCHMARKS
# ==========================================

with tab_dashboard:
    st.subheader("Dataset & Model Evaluation Analytics")

    dashboard_data = get_candidate_data()

    if dashboard_data is not None:
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Indexed Resumes", f"{len(dashboard_data):,}")
        metric2.metric("Industry Categories", f"{dashboard_data['Category'].nunique()}")
        if "Skills" in dashboard_data.columns:
            total_skills_detected = dashboard_data["Skills"].dropna().apply(lambda s: len(str(s).split(","))).sum()
            metric3.metric("Total Skills Extracted", f"{total_skills_detected:,}")

        col_chart1, col_chart2 = st.columns([1, 1])

        with col_chart1:
            st.markdown("#### Resume Distribution by Industry")
            show_category_chart(dashboard_data)

        with col_chart2:
            st.markdown("#### Model Comparison & Accuracy")
            show_model_comparison_chart(COMPARISON_CSV_PATH)

    else:
        st.info("Dataset is not loaded yet. Run Phase 1 preprocessing first.")
