import os
from pathlib import Path
import joblib
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Classical ML paths
LOGISTIC_PATH = PROJECT_ROOT / "models" / "saved_models" / "logistic_regression.pkl"
NAIVE_BAYES_PATH = PROJECT_ROOT / "models" / "saved_models" / "naive_bayes.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "saved_models" / "tfidf_vectorizer.pkl"

# Deep Learning paths
DL_DIR = PROJECT_ROOT / "models" / "saved_models" / "deep_learning"
DISTILBERT_DIR = DL_DIR / "distilbert"
BERT_DIR = DL_DIR / "bert"
ROBERTA_DIR = DL_DIR / "roberta"


def load_classical_models(model_name="Logistic Regression"):
    """Load TF-IDF vectorizer and requested classical ML model."""
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found at {VECTORIZER_PATH}. Run Phase 2 first."
        )
    vectorizer = joblib.load(VECTORIZER_PATH)

    if model_name == "Naive Bayes":
        if not NAIVE_BAYES_PATH.exists():
            raise FileNotFoundError(f"Naive Bayes model not found at {NAIVE_BAYES_PATH}.")
        model = joblib.load(NAIVE_BAYES_PATH)
    else:
        if not LOGISTIC_PATH.exists():
            raise FileNotFoundError(f"Logistic Regression model not found at {LOGISTIC_PATH}.")
        model = joblib.load(LOGISTIC_PATH)

    return model, vectorizer


def load_prediction_models(
    model_path=LOGISTIC_PATH,
    vectorizer_path=VECTORIZER_PATH
):
    """Backwards-compatible loader for default Logistic Regression model."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}.")
    if not Path(vectorizer_path).exists():
        raise FileNotFoundError(f"TF-IDF vectorizer not found: {vectorizer_path}.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def load_transformer_model(model_name="DistilBERT"):
    """Load a saved transformer model and its tokenizer."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    folder_map = {
        "DistilBERT": DISTILBERT_DIR,
        "BERT": BERT_DIR,
        "RoBERTa": ROBERTA_DIR,
    }
    target_dir = folder_map.get(model_name, DISTILBERT_DIR)

    if not target_dir.exists():
        raise FileNotFoundError(f"Transformer model directory not found: {target_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(target_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(target_dir))
    model.eval()

    return model, tokenizer


def predict_resume_category(text, model_type="Logistic Regression", model=None, vectorizer=None):
    """
    Predict the job category for resume text using classical ML or Transformers.
    Returns:
        dict: {"category": str, "confidence": float or None, "model": str}
    """
    if not text or not str(text).strip():
        return {"category": "Unknown", "confidence": 0.0, "model": model_type}

    # Transformer models
    if "BERT" in model_type or "RoBERTa" in model_type:
        clean_name = "DistilBERT" if "DistilBERT" in model_type else ("RoBERTa" if "RoBERTa" in model_type else "BERT")
        if model is None or vectorizer is None:
            model, tokenizer = load_transformer_model(clean_name)
        else:
            tokenizer = vectorizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        inputs = tokenizer(
            str(text),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            confidence = float(probs[pred_idx].item())

        id2label = getattr(model.config, "id2label", {})
        category_name = id2label.get(pred_idx, id2label.get(str(pred_idx), f"Class {pred_idx}"))

        return {
            "category": str(category_name),
            "confidence": confidence,
            "model": model_type
        }

    # Classical ML models
    if model is None or vectorizer is None:
        model, vectorizer = load_classical_models(model_type)

    resume_vector = vectorizer.transform([str(text)])
    prediction = model.predict(resume_vector)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(resume_vector)[0]
        confidence = float(max(probabilities))

    return {
        "category": str(prediction),
        "confidence": confidence,
        "model": model_type
    }
