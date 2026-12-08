import pandas as pd  # Read CSV files and work with tables.
from sklearn.preprocessing import StandardScaler  # Put readings on a common scale.
from sklearn.decomposition import PCA, TruncatedSVD  # Reduce data to fewer components.
from sklearn.model_selection import train_test_split  # Split data for training and testing.
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # Build the LDA model.
from sklearn.metrics import accuracy_score, classification_report  # Check LDA predictions.


# 2(a) PCA — Turn five machine readings into two values per machine.
print("\n--- PCA ---")

# Read the machine data and select the five readings used in the experiment.
machines = pd.read_csv("AI4I_Style_Predictive_Maintenance_10000_Records(in).csv")
features = ["Air_temperature_K", "Process_temperature_K",
            "Rotational_speed_rpm", "Torque_Nm", "Tool_wear_min"]

# Scale the readings because temperature, speed, torque, and wear use different units.
scaled = StandardScaler().fit_transform(machines[features])

pca = PCA(n_components=2)            # Ask PCA to keep two components.
components = pca.fit_transform(scaled)  # Calculate PC1 and PC2 for each row.

print("First 5 rows of PC1 and PC2:\n", components[:5].round(2))
print("Variance captured by each component:", pca.explained_variance_ratio_.round(4))


# 2(b) SVD — Find patterns in users' movie ratings.
print("\n--- SVD ---")

ratings = pd.read_csv("MLSC_EXP2(b)/ratings.csv")  # Read user IDs, movie IDs, and ratings.

# Make a table with users as rows and movies as columns. Fill missing ratings with 0.
matrix = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0)

k = min(20, matrix.shape[1] - 1)  # Keep up to 20 patterns, depending on the number of movies.
svd = TruncatedSVD(n_components=k, random_state=42)  # Use the same random seed each run.
users = svd.fit_transform(matrix)  # Each user's score for each pattern.
movies = svd.components_           # Each movie's weight in each pattern.

print("Original table shape:", matrix.shape)  # (number of users, number of movies)
print("User factors shape:", users.shape)     # (users, patterns)
print("Movie factors shape:", movies.shape)   # (patterns, movies)
print("Total variance captured:", round(svd.explained_variance_ratio_.sum(), 4))

# Compare the real and estimated ratings for the first 3 users and first 3 movies.
print("Original ratings:\n", matrix.iloc[:3, :3].to_numpy())
estimated = users[:3] @ movies[:, :3]  # @ multiplies the two smaller matrices.
print("Estimated ratings:\n", estimated.round(2))


# 2(c) LDA — Predict whether a bank customer subscribed: no (0) or yes (1).
print("\n--- LDA ---")

bank = pd.read_csv("Bank+Marketing/bank/bank.csv", sep=";")  # This CSV uses semicolons.
y = bank["y"].map({"no": 0, "yes": 1})  # Convert the known answers into 0 and 1.
X = bank.drop(columns="y")               # Keep only the customer details as inputs.
X = pd.get_dummies(X, drop_first=True)   # Turn categories such as job into yes/no columns.

# Use 70% of customers to train the model and 30% to test it.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

lda = LinearDiscriminantAnalysis()  # Create the model.
lda.fit(X_train, y_train)           # Learn from the training customers and their answers.
pred = lda.predict(X_test)          # Predict an answer for each test customer.

print("Accuracy:", round(accuracy_score(y_test, pred), 4))  # Fraction predicted correctly.
print(classification_report(y_test, pred, zero_division=0))  # Show scores for each class.