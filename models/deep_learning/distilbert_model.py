
from models.deep_learning.bert_model import train_transformer


# Function to train DistilBERT
def train_distilbert(data):

    print("\n========== DISTILBERT MODEL ==========")

    results = train_transformer(
        data,
        model_name="distilbert-base-uncased",
        model_folder="distilbert"
    )

    return results
