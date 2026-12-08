import pandas as pd  # Read the CSV and display the comparison table.
from sklearn.model_selection import train_test_split  # Split customers into two groups.
from sklearn.preprocessing import StandardScaler  # Put input values on a common scale.
from sklearn.svm import SVC  # Support Vector Machine classifier.
from sklearn.ensemble import RandomForestClassifier  # Random Forest classifier.
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)  # Evaluate predictions.

# 1. Read and clean the customer data.
file = "Telco Customer Churn Dataset archive/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# 2. Separate the inputs (X) from the answer (y).
X = df.drop(columns=["customerID", "Churn"])  # Keep only customer details.
y = df["Churn"].map({"No": 0, "Yes": 1})     # 0 = stayed, 1 = left.

# 3. Use 70% of customers for training and the same 30% to test both models.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Turn text values such as contract type into numeric columns.
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test).reindex(columns=X_train.columns, fill_value=0)

# Learn the scale from training data, then apply that same scale to test data.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Set up both models so we can train and evaluate them with one loop.
models = {
    "SVM": SVC(kernel="linear"),  # Learn a boundary between customers who stay and leave.
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}
results = {}  # Store each model's scores for the final comparison.

for name, model in models.items():
    model.fit(X_train, y_train)   # Learn from customers whose answers are known.
    pred = model.predict(X_test)  # Predict whether each test customer stayed or left.

    # Rows = actual answers, columns = predictions. Order: stayed (0), left (1).
    print(f"\n{name} confusion matrix:")
    print(confusion_matrix(y_test, pred, labels=[0, 1]))

    # Show precision, recall, F1-score, and customer count for both classes.
    print(classification_report(y_test, pred, zero_division=0))  # Use 0 if a score involves division by zero.

    # Accuracy covers all customers. The other three scores focus on customers who left.
    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0)
    }

# 5. Compare SVM and Random Forest in one table, with one row per model.
print("\nPerformance comparison:")
print(pd.DataFrame(results).T.round(4))