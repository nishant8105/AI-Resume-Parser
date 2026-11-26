from pathlib import Path
import torch
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_attention(
    model,
    tokenizer,
    text,
    layer=-1,
    head=0,
    max_length=128,
    save_path="results/attention_visualization.png",
    show_plot=False
):
    """Plot one attention head from a Hugging Face transformer model."""
    model.eval()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length
    )

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    if outputs.attentions is None:
        raise ValueError("The model did not return attention weights. Ensure output_attentions=True is enabled.")

    weights = outputs.attentions[layer][0, head].detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].detach().cpu())

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 9))
    sns.heatmap(weights, xticklabels=tokens, yticklabels=tokens, cmap="viridis")
    plt.title("Transformer Attention Heatmap")
    plt.xlabel("Tokens receiving attention")
    plt.ylabel("Tokens giving attention")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_file, dpi=300)

    if show_plot:
        plt.show()
    plt.close()

    print(f"Attention heatmap saved: {save_file}")
