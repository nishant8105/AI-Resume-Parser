
from models.deep_learning.bert_model import train_transformer


# Function to train RoBERTa
def train_roberta(data):

    print("\n========== ROBERTA MODEL ==========")

    results = train_transformer(
        data,
        model_name="roberta-base",
        model_folder="roberta"
    )

    return results
