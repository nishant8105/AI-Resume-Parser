
from sklearn.naive_bayes import MultinomialNB


# Function to train Naive Bayes model
def train_naive_bayes(X_train, y_train):

    # Create Naive Bayes model
    model = MultinomialNB()

    # Train model
    model.fit(X_train, y_train)

    print("\nNaive Bayes Model Trained Successfully!")

    return model


# Function to predict resume category
def predict_naive_bayes(model, X_test):

    predictions = model.predict(X_test)

    return predictions
