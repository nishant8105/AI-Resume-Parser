import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def plot_feature_importance(
    vectorizer,
    model,
    top_n=20,
    save_path="results/feature_importance.png",
    show_plot=False
):
    """Plot and save the strongest TF-IDF features from a trained Logistic Regression model."""
    feature_names = vectorizer.get_feature_names_out()
    importance = np.mean(np.abs(model.coef_), axis=0)
    top_indices = np.argsort(importance)[-top_n:]

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 7))
    plt.barh(feature_names[top_indices], importance[top_indices], color="#1f77b4")
    plt.xlabel("Average absolute coefficient")
    plt.ylabel("TF-IDF word or phrase")
    plt.title("Top Features Used by Logistic Regression")
    plt.tight_layout()
    plt.savefig(save_file, dpi=300)

    if show_plot:
        plt.show()
    plt.close()

    print(f"Feature importance saved: {save_file}")
