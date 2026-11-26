from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def plot_tsne(
    features,
    labels,
    save_path="results/tsne_visualization.png",
    show_plot=False
):
    """Show resume vectors in two dimensions, coloured by category."""
    if features.shape[0] < 3:
        raise ValueError("t-SNE needs at least 3 resume samples.")

    perplexity = min(30, max(5, features.shape[0] - 1))
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca" if features.shape[0] >= 10 else "random",
        learning_rate="auto"
    )

    if hasattr(features, "toarray"):
        features = features.toarray()

    points = tsne.fit_transform(features)

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        points[:, 0],
        points[:, 1],
        c=labels,
        cmap="tab20",
        s=18,
        alpha=0.7
    )
    plt.title("t-SNE View of Resume Categories")
    plt.xlabel("t-SNE component 1")
    plt.ylabel("t-SNE component 2")
    plt.colorbar(scatter, label="Encoded category")
    plt.tight_layout()
    plt.savefig(save_file, dpi=300)

    if show_plot:
        plt.show()
    plt.close()

    print(f"t-SNE plot saved: {save_file}")
