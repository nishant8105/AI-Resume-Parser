import os
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Resume" / "Resume.csv"


def load_dataset(file_path=None):
    """Load the raw resume dataset from CSV."""
    path = Path(file_path) if file_path else DEFAULT_RAW_DATA_PATH

    if not path.exists():
        print(f"Dataset file not found at: {path}")
        return None

    data = pd.read_csv(path)
    print("Dataset loaded successfully!")
    return data


def save_dataset(data, file_path):
    """Save a DataFrame to CSV, ensuring parent directories exist."""
    path = Path(file_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    print(f"Dataset saved successfully to: {path}")


if __name__ == "__main__":
    data = load_dataset()
    if data is not None:
        print(data.head())
        print("Dataset Shape:", data.shape)
