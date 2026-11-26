from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_matrix, num_classes):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(embedding_matrix, dtype=torch.float32),
            freeze=False,
            padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=100,
            hidden_size=64,
            batch_first=True
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        output, (hidden, cell) = self.lstm(x)
        output = hidden[-1]
        output = self.fc(output)
        return output


def train_lstm(
    X_train,
    X_test,
    y_train,
    y_test,
    embedding_matrix,
    vocab_size,
    num_classes,
    save_path="models/saved_models/deep_learning/lstm_model.pth"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = torch.tensor(X_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.long)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model = LSTMClassifier(
        vocab_size,
        embedding_matrix,
        num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(5):
        total_loss = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"LSTM Epoch: {epoch + 1} | Loss: {total_loss / len(train_loader):.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        predictions = model(X_test.to(device))
        predictions = torch.argmax(predictions, dim=1)

    y_pred = predictions.cpu().numpy()
    y_true = y_test.cpu().numpy()

    # Save model and metadata checkpoint
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), save_file)
    torch.save({
        "state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "num_classes": num_classes,
        "embedding_dim": 100,
        "hidden_size": 64
    }, save_file.with_name("lstm_checkpoint.pth"))

    print(f"\nLSTM Model Saved Successfully to: {save_file}")
    return model, y_true, y_pred
