import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_word2vec_data(data, save_artifacts=True):
    """
    Prepare Word2Vec embeddings and tokenized sequences for LSTM/GRU.
    Saves word_to_index and label_encoder to disk for future inference.
    """
    # Select resume text and categories
    X = data["Cleaned_Resume"].fillna("").astype(str)
    y = data["Category"].fillna("").astype(str)

    # Remove empty records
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

    # Tokenize resume text
    train_tokens = [text.split() for text in X_train]

    # Train Word2Vec only on training data
    word2vec = Word2Vec(
        sentences=train_tokens,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        epochs=10
    )

    # Create word vocabulary
    word_to_index = {}
    for word in word2vec.wv.index_to_key:
        word_to_index[word] = len(word_to_index) + 2

    # Reserve 0 for padding and 1 for unknown words
    vocab_size = len(word_to_index) + 2

    # Create embedding matrix
    embedding_matrix = np.zeros((vocab_size, 100))
    for word, index in word_to_index.items():
        embedding_matrix[index] = word2vec.wv[word]

    # Function to convert text into sequences
    def convert_to_sequence(text):
        words = text.split()
        sequence = [word_to_index.get(word, 1) for word in words]
        sequence = sequence[:300]
        sequence += [0] * (300 - len(sequence))
        return sequence

    X_train_seq = np.array([convert_to_sequence(text) for text in X_train])
    X_test_seq = np.array([convert_to_sequence(text) for text in X_test])

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    # Persist artifacts for inference
    if save_artifacts:
        save_dir = Path("models/saved_models/deep_learning")
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(word_to_index, save_dir / "word_to_index.pkl")
        joblib.dump(label_encoder, save_dir / "label_encoder.pkl")
        np.save(save_dir / "embedding_matrix.npy", embedding_matrix)
        print("Word2Vec artifacts (word_to_index, label_encoder, embedding_matrix) saved to disk.")

    print("\nWord2Vec Preparation Completed!")
    print("Vocabulary Size:", vocab_size)
    print("Training Shape:", X_train_seq.shape)
    print("Testing Shape:", X_test_seq.shape)

    return (
        X_train_seq,
        X_test_seq,
        y_train_encoded,
        y_test_encoded,
        embedding_matrix,
        vocab_size,
        len(label_encoder.classes_),
        label_encoder,
        word_to_index
    )
