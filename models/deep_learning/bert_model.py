import os
from pathlib import Path
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class ResumeDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def train_transformer(data, model_name, model_folder):
    """
    Reusable transformer training function with:
    - Proper id2label/label2id configuration for inference
    - LabelEncoder persistence
    - Safe CPU/CUDA tensor operations
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device} for {model_name}")

    X = data["Resume_str"].fillna("").astype(str)
    y = data["Category"].fillna("").astype(str)

    valid_rows = (X.str.strip() != "") & (y.str.strip() != "")
    X = X[valid_rows]
    y = y[valid_rows]

    # Encode categories
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)

    # Build id2label and label2id maps
    id2label = {int(i): str(name) for i, name in enumerate(label_encoder.classes_)}
    label2id = {str(name): int(i) for i, name in enumerate(label_encoder.classes_)}

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print(f"\nLoading Tokenizer for: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_encodings = tokenizer(
        X_train.tolist(),
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    test_encodings = tokenizer(
        X_test.tolist(),
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    train_dataset = ResumeDataset(train_encodings, y_train)
    test_dataset = ResumeDataset(test_encodings, y_test)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8)

    print(f"Loading Model for: {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    model.train()
    for epoch in range(2):
        total_loss = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(
            f"{model_name} Epoch: {epoch + 1} | Loss: {total_loss / len(train_loader):.4f}"
        )

    # Evaluation
    model.eval()
    predictions = []
    actual_labels = []

    with torch.no_grad():
        for batch in test_loader:
            labels = batch["labels"].cpu().numpy()
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            outputs = model(**inputs)
            predicted = torch.argmax(outputs.logits, dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels)

    # Save model, tokenizer, and label encoder
    save_path = Path("models/saved_models/deep_learning") / model_folder
    save_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    joblib.dump(label_encoder, save_path / "label_encoder.pkl")

    print(f"\n{model_name} Training Completed & Saved to: {save_path}!")

    return actual_labels, predictions, label_encoder


def train_bert(data):
    print("\n========== BERT MODEL ==========")
    return train_transformer(
        data,
        model_name="bert-base-uncased",
        model_folder="bert"
    )
