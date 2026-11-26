from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def compare_models(
    baseline_path="results/evaluation_results/baseline_comparison.csv",
    deep_learning_path="results/evaluation_results/deep_learning_comparison.csv",
    save_path="results/evaluation_results/all_model_comparison.csv",
    chart_path="results/model_comparison.png",
    show_plot=False
):
    """Combine saved evaluation tables and plot model accuracy."""
    tables = []

    for path in [baseline_path, deep_learning_path]:
        p = Path(path)
        if p.exists():
            tables.append(pd.read_csv(p))

    if not tables:
        print("No evaluation CSV files found. Train models first.")
        return None

    result = pd.concat(tables, ignore_index=True).drop_duplicates(subset=["Model"], keep="last")

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(save_file, index=False)

    print("\nCombined Model Comparison:")
    print(result.to_string(index=False))

    model_col = next(
        (c for c in result.columns if c.lower() in ["model", "model_name", "classifier"]),
        None
    )
    accuracy_col = next(
        (c for c in result.columns if c.lower() == "accuracy"),
        None
    )

    if model_col and accuracy_col:
        chart_file = Path(chart_path)
        chart_file.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(
            result[model_col].astype(str),
            result[accuracy_col].astype(float),
            color="#2ca02c"
        )
        plt.title("Accuracy Comparison Across All Models")
        plt.xlabel("Model")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1.0)
        plt.xticks(rotation=30, ha="right")

        # Add text labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.annotate(
                f"{height:.2%}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9
            )

        plt.tight_layout()
        plt.savefig(chart_file, dpi=300)

        if show_plot:
            plt.show()
        plt.close()
        print(f"Model comparison chart saved: {chart_file}")

    print(f"Combined results saved: {save_file}")
    return result
