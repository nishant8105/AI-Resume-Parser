import os
import gc
import pandas as pd
import joblib
import torch

# ==========================================
# PROJECT SETTINGS
# ==========================================

RUN_PHASE1 = True
RUN_PHASE2 = True
RUN_PHASE3 = True
RUN_PHASE4 = True

# Change to False if you do not want to train Transformers again.
RUN_TRANSFORMERS = False


# ==========================================
# PHASE 1 IMPORTS
# ==========================================

from preprocessing.data_collection import load_dataset, save_dataset
from preprocessing.data_analysis import analyze_dataset
from preprocessing.clean_text import clean_text


# ==========================================
# PHASE 2 IMPORTS
# ==========================================

from models.classical_ml.tfidf_vectorizer import prepare_tfidf_data

from models.classical_ml.naive_bayes import (
    train_naive_bayes,
    predict_naive_bayes
)

from models.classical_ml.logistic_regression import (
    train_logistic_regression,
    predict_logistic_regression
)

# Give the Phase 2 comparison function a unique name.
from models.classical_ml.evaluate_ml import (
    evaluate_model,
    compare_models as compare_baseline_models
)


# ==========================================
# PHASE 3 IMPORTS
# ==========================================

from models.deep_learning.word2vec_model import prepare_word2vec_data
from models.deep_learning.lstm_model import train_lstm
from models.deep_learning.gru_model import train_gru
from models.deep_learning.bert_model import train_bert
from models.deep_learning.distilbert_model import train_distilbert
from models.deep_learning.roberta_model import train_roberta

from models.deep_learning.evaluate_dl import (
    evaluate_dl,
    compare_dl_models
)


# ==========================================
# PHASE 4 IMPORTS
# ==========================================

from explainability.feature_importance import plot_feature_importance
from explainability.tsne_visualization import plot_tsne

# Give the Phase 4 comparison function a different name.
from explainability.model_comparison import (
    compare_models as compare_all_models
)

# Attention visualization is available when a transformer model
# and its tokenizer have been loaded.
from explainability.attention_visualization import visualize_attention


# ==========================================
# PHASE 4 FUNCTION
# ==========================================

def run_phase4(data):
    """Run feature importance, t-SNE and model comparison."""

    print("\n========== PHASE 4: EXPLAINABILITY ==========")

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/evaluation_results", exist_ok=True)

    vectorizer_path = "models/saved_models/tfidf_vectorizer.pkl"
    logistic_path = "models/saved_models/logistic_regression.pkl"

    # --------------------------------------
    # 1. FEATURE IMPORTANCE
    # --------------------------------------

    if os.path.exists(vectorizer_path) and os.path.exists(logistic_path):

        vectorizer = joblib.load(vectorizer_path)
        logistic_model = joblib.load(logistic_path)

        plot_feature_importance(
            vectorizer,
            logistic_model,
            top_n=20,
            save_path="results/feature_importance.png"
        )

    else:
        print(
            "Skipping feature importance: "
            "TF-IDF vectorizer or Logistic Regression model not found."
        )

    # --------------------------------------
    # 2. t-SNE VISUALIZATION
    # --------------------------------------

    if "Cleaned_Resume" in data.columns and os.path.exists(vectorizer_path):

        sample = data[
            data["Cleaned_Resume"].fillna("").str.strip() != ""
        ].copy()

        # Use a sample to keep t-SNE execution time reasonable.
        if len(sample) > 500:
            sample = sample.sample(n=500, random_state=42)

        if len(sample) >= 3:

            vectorizer = joblib.load(vectorizer_path)

            features = vectorizer.transform(sample["Cleaned_Resume"])
            labels = pd.factorize(sample["Category"])[0]

            plot_tsne(
                features,
                labels,
                save_path="results/tsne_visualization.png"
            )

        else:
            print("Skipping t-SNE: not enough resume records.")

    else:
        print(
            "Skipping t-SNE: cleaned resume column or "
            "TF-IDF vectorizer not found."
        )

    # --------------------------------------
    # 3. MODEL COMPARISON
    # --------------------------------------

    compare_all_models(
        baseline_path=(
            "results/evaluation_results/baseline_comparison.csv"
        ),
        deep_learning_path=(
            "results/evaluation_results/deep_learning_comparison.csv"
        ),
        save_path=(
            "results/evaluation_results/all_model_comparison.csv"
        ),
        chart_path="results/model_comparison.png"
    )

    # --------------------------------------
    # 4. ATTENTION VISUALIZATION
    # --------------------------------------
    transformer_path = "models/saved_models/deep_learning/distilbert"
    if not os.path.exists(transformer_path):
        transformer_path = "models/saved_models/deep_learning/bert"

    if os.path.exists(transformer_path) and "Resume_str" in data.columns:
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tokenizer = AutoTokenizer.from_pretrained(transformer_path)
            transformer_model = AutoModelForSequenceClassification.from_pretrained(
                transformer_path,
                attn_implementation="eager"
            )
            sample_text = str(data["Resume_str"].dropna().iloc[0])[:400]
            visualize_attention(
                transformer_model,
                tokenizer,
                sample_text,
                save_path="results/attention_visualization.png",
                show_plot=False
            )
            print("Attention heatmap generated and saved to results/attention_visualization.png")
        except Exception as err:
            print(f"Skipping attention visualization: {err}")
    else:
        print("Skipping attention visualization: saved transformer model not found.")

    print("\nPhase 4 completed!")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n====================================")
    print(" AI RESUME PARSER PROJECT")
    print("====================================")

    os.makedirs("models/saved_models/deep_learning", exist_ok=True)
    os.makedirs("results/evaluation_results", exist_ok=True)

    data = None

    # ==================================
    # LOAD DATASET
    # ==================================

    print("\nLoading Dataset...")

    if RUN_PHASE1:

        raw_data = load_dataset()

        if raw_data is None:
            return

        analyze_dataset(raw_data)

        data = raw_data.copy()

        data["Cleaned_Resume"] = data["Resume_str"].fillna("").apply(clean_text)

        save_dataset(
            data,
            "data/processed/cleaned_resume.csv"
        )

    else:

        data = pd.read_csv(
            "data/processed/cleaned_resume.csv"
        )

    print("Dataset Ready!")

    # ==================================
    # PHASE 2: BASELINE MODELS
    # ==================================

    if RUN_PHASE2:

        print("\n========== PHASE 2 ==========")

        X_train, X_test, y_train, y_test, tfidf = prepare_tfidf_data(data)

        # Naive Bayes
        nb_model = train_naive_bayes(X_train, y_train)

        nb_predictions = predict_naive_bayes(
            nb_model,
            X_test
        )

        nb_results = evaluate_model(
            "Naive Bayes",
            y_test,
            nb_predictions
        )

        # Logistic Regression
        lr_model = train_logistic_regression(X_train, y_train)

        lr_predictions = predict_logistic_regression(
            lr_model,
            X_test
        )

        lr_results = evaluate_model(
            "Logistic Regression",
            y_test,
            lr_predictions
        )

        # Compare Phase 2 models
        comparison = compare_baseline_models([
            nb_results,
            lr_results
        ])

        # Save models
        joblib.dump(
            tfidf,
            "models/saved_models/tfidf_vectorizer.pkl"
        )

        joblib.dump(
            nb_model,
            "models/saved_models/naive_bayes.pkl"
        )

        joblib.dump(
            lr_model,
            "models/saved_models/logistic_regression.pkl"
        )

        comparison.to_csv(
            "results/evaluation_results/baseline_comparison.csv",
            index=False
        )

    # ==================================
    # PHASE 3: DEEP LEARNING
    # ==================================

    if RUN_PHASE3:

        print("\n========== PHASE 3 ==========")

        # Prepare Word2Vec data
        print("\nPreparing Word2Vec Data...")

        (
            X_train,
            X_test,
            y_train,
            y_test,
            embedding_matrix,
            vocab_size,
            num_classes,
            label_encoder,
            word_to_index
        ) = prepare_word2vec_data(data)

        dl_results = []

        # ==================================
        # LSTM MODEL
        # ==================================

        print("\nTraining LSTM Model...")

        lstm_model, lstm_true, lstm_pred = train_lstm(
            X_train,
            X_test,
            y_train,
            y_test,
            embedding_matrix,
            vocab_size,
            num_classes
        )

        lstm_results = evaluate_dl(
            "Word2Vec + LSTM",
            lstm_true,
            lstm_pred
        )

        dl_results.append(lstm_results)

        del lstm_model
        gc.collect()

        # ==================================
        # GRU MODEL
        # ==================================

        print("\nTraining GRU Model...")

        gru_model, gru_true, gru_pred = train_gru(
            X_train,
            X_test,
            y_train,
            y_test,
            embedding_matrix,
            vocab_size,
            num_classes
        )

        gru_results = evaluate_dl(
            "Word2Vec + GRU",
            gru_true,
            gru_pred
        )

        dl_results.append(gru_results)

        del gru_model
        gc.collect()

        # ==================================
        # TRANSFORMER MODELS
        # ==================================

        if RUN_TRANSFORMERS:

            transformer_models = [
                ("BERT", train_bert),
                ("DistilBERT", train_distilbert),
                ("RoBERTa", train_roberta)
            ]

            for model_name, train_function in transformer_models:

                print("\nTraining", model_name, "...")

                actual, predicted, encoder = train_function(data)

                results = evaluate_dl(
                    model_name,
                    actual,
                    predicted
                )

                dl_results.append(results)

                del actual, predicted, encoder
                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ==================================
        # COMPARE DEEP LEARNING MODELS
        # ==================================

        print("\nDeep Learning Model Comparison")

        dl_comparison = compare_dl_models(dl_results)

        dl_comparison.to_csv(
            "results/evaluation_results/deep_learning_comparison.csv",
            index=False
        )

        print("\nDeep Learning Results Saved!")

        # ==================================
        # COMBINE BASELINE AND DEEP LEARNING
        # ==================================

        baseline_path = (
            "results/evaluation_results/baseline_comparison.csv"
        )

        if os.path.exists(baseline_path):

            baseline = pd.read_csv(baseline_path)

            all_results = pd.concat(
                [baseline, dl_comparison],
                ignore_index=True
            )

            all_results.to_csv(
                "results/evaluation_results/all_model_comparison.csv",
                index=False
            )

            print("\nCombined Model Comparison Saved!")

    # ==================================
    # PHASE 4: EXPLAINABILITY
    # ==================================

    if RUN_PHASE4:
        run_phase4(data)

    # ==================================
    # FINAL OUTPUT
    # ==================================

    print("\n====================================")
    print(" PROJECT EXECUTION COMPLETED")
    print("====================================")


# Execute main function
if __name__ == "__main__":
    main()
