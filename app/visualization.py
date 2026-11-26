from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


def show_category_chart(data, category_column="Category"):
    """Display a bar chart showing the number of resumes in each category."""
    if category_column not in data.columns:
        st.warning(f"Column '{category_column}' is not available.")
        return

    counts = data[category_column].value_counts()

    figure, axis = plt.subplots(figsize=(10, 5))
    counts.plot(kind="bar", ax=axis, color="#1f77b4")
    axis.set_title("Resume Count by Category", fontsize=12, pad=10)
    axis.set_xlabel("Category")
    axis.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()

    st.pyplot(figure)
    plt.close(figure)


def show_ranking_chart(ranked_candidates):
    """Display candidate ranking scores as a horizontal bar chart."""
    if ranked_candidates.empty:
        st.info("No candidates to display.")
        return

    name_column = "ID" if "ID" in ranked_candidates.columns else None
    if name_column:
        labels = [f"ID {cid}" for cid in ranked_candidates[name_column].astype(str)]
    else:
        labels = [f"Candidate {idx}" for idx in range(1, len(ranked_candidates) + 1)]

    scores = ranked_candidates["Ranking_Score"].iloc[::-1]
    labels_rev = labels[::-1]

    figure, axis = plt.subplots(figsize=(9, max(4, len(ranked_candidates) * 0.4)))
    bars = axis.barh(labels_rev, scores, color="#2ca02c")
    axis.set_title("Candidate Match Scores (%)", fontsize=12)
    axis.set_xlabel("Score (%)")
    axis.set_xlim(0, 105)

    for bar in bars:
        width = bar.get_width()
        axis.annotate(
            f"{width:.1f}%",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9
        )

    plt.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def show_model_comparison_chart(comparison_csv_path):
    """Display the trained model comparison table and performance chart in Streamlit."""
    path = Path(comparison_csv_path)
    if not path.exists():
        st.info("Model comparison results not found. Run model training first.")
        return

    df = pd.read_csv(path)
    if df.empty:
        return

    st.markdown("#### Model Performance Leaderboard")
    st.dataframe(df.style.format({
        col: "{:.2%}".format for col in ["Accuracy", "Precision", "Recall", "F1_Score"] if col in df.columns
    }), use_container_width=True)

    if "Model" in df.columns and "Accuracy" in df.columns:
        figure, axis = plt.subplots(figsize=(9, 4))
        df_sorted = df.sort_values(by="Accuracy", ascending=True)
        bars = axis.barh(df_sorted["Model"], df_sorted["Accuracy"] * 100, color="#ff7f0e")
        axis.set_title("Model Accuracy Comparison (%)", fontsize=12)
        axis.set_xlabel("Accuracy (%)")
        axis.set_xlim(0, 100)

        for bar in bars:
            w = bar.get_width()
            axis.annotate(
                f"{w:.1f}%",
                xy=(w, bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9
            )

        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
