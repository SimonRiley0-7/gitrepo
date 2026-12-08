import pandas as pd  # Reads CSV files as tables.
from sklearn.linear_model import LinearRegression, LogisticRegression  # The two models.
from sklearn.model_selection import train_test_split  # Splits data for training and testing.
from sklearn.metrics import mean_squared_error, r2_score, ConfusionMatrixDisplay  # Checks efficiency predictions.
from sklearn.metrics import accuracy_score, classification_report  # Checks status predictions.

# Both models use this function. Only the file, target column, and model change.
def train(filename, target, model, binary=False):
    X = pd.read_csv(filename, encoding="latin1")  # Read the CSV into a table called X.
    y = X.pop(target)  # Move the answer column into y. X now holds only the sensor readings.

    if binary:  # Run the next line only for machine status.
        y = (y > 0).astype(int)  # Positive status becomes 1 (failed). Zero stays 0 (working).

    # Split 1,000 rows into 800 for learning and 200 for testing.
    # X_train and X_test hold readings. y_train and y_test hold their matching answers.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,            # Keep each row's readings paired with its answer.
        test_size=0.2,   # Use 20% of the rows for testing.
        random_state=42  # Pick the same test rows each time the program runs.
    )

    model.fit(X_train, y_train)  # Teach the model using readings and known answers.
    pred = model.predict(X_test)  # Give it the test readings and ask it to predict the answers.
    return y_test, pred  # Give back the real answers and the model's predictions.


# PART 1 — Predict machine efficiency, such as 85%.
actual, pred = train(  # Store the real efficiencies in actual and the predictions in pred.
    "Regression_Smart_Manufacturing_Machine_Efficiency_Dataset_1000(Sheet).csv",  # File to read.
    "Machine Efficiency (%)",  # Column we want to predict.
    LinearRegression()  # Choose the model that predicts a number.
)

# MSE measures error. Example: actual 86, predicted 84 → error 2 → squared error 4.
print(f"MSE: {mean_squared_error(actual, pred):.4f}")  # Print the average squared error. Lower is better.
print(f"R²: {r2_score(actual, pred):.4f}")  # Print how well the model fits. 1 means perfect.


# PART 2 — Predict machine status: 0 = working, 1 = failed.
actual, pred = train(  # Now actual and pred hold machine statuses.
    "Logistic_Smart_Manufacturing_Machine_Failure_Dataset_1000(MachineFailureDataset).csv",  # File to read.
    "Machine Status",  # Column we want to predict.
    LogisticRegression(max_iter=1000),  # Choose the classifier. Allow up to 1,000 training steps.
    binary=True  # Tell the function to use 0 and 1 as the answers.
)

# Example: 170 correct predictions out of 200 gives an accuracy of 0.85, or 85%.
print(f"Accuracy: {accuracy_score(actual, pred):.4f}")  # Print the fraction of correct predictions.

# The report shows how well the model recognized working machines and failed machines separately.
print(classification_report(actual, pred, zero_division=0))  # Use 0 if a score involves division by zero.
