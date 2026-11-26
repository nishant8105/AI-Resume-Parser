
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


# Function to prepare TF-IDF data
def prepare_tfidf_data(data):

    # Select input and output columns
    X = data["Cleaned_Resume"]
    y = data["Category"]

    # Handle missing values
    X = X.fillna("")
    y = y.fillna("")

    # Remove empty resumes
    valid_rows = (X.str.strip() != "") & (y.str.strip() != "")

    X = X[valid_rows]
    y = y[valid_rows]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create TF-IDF vectorizer
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    # Fit and transform training data
    X_train_tfidf = tfidf.fit_transform(X_train)

    # Transform testing data
    X_test_tfidf = tfidf.transform(X_test)

    print("\nTF-IDF Vectorization Completed!")

    print("Training Shape:", X_train_tfidf.shape)
    print("Testing Shape:", X_test_tfidf.shape)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf
