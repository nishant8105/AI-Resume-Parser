
from sklearn.linear_model import LogisticRegression


# Function to train Logistic Regression model
def train_logistic_regression(X_train, y_train):

    # Create Logistic Regression model
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    print("\nLogistic Regression Model Trained Successfully!")

    return model


# Function to predict resume category
def predict_logistic_regression(model, X_test):

    predictions = model.predict(X_test)

    return predictions
