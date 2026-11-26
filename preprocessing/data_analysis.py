from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def analyze_dataset(data):
    """Print statistical breakdown, missing values, duplicates, and category distribution."""
    print("\n========== DATASET ANALYSIS ==========")

    print("\nDataset Shape:")
    print(data.shape)

    print("\nColumn Names:")
    print(data.columns.tolist())

    print("\nDataset Information:")
    data.info()

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Records:")
    print(data.duplicated().sum())

    if "Category" in data.columns:
        print("\nTotal Job Categories:")
        print(data["Category"].nunique())

        print("\nResume Count by Category:")
        print(data["Category"].value_counts())

    print("\n=====================================")


if __name__ == "__main__":
    from preprocessing.data_collection import load_dataset

    data = load_dataset()
    if data is not None:
        analyze_dataset(data)
