import numpy as np  # Works with numbers and calculates distances.
import pandas as pd  # Reads and cleans the CSV.
from sklearn.preprocessing import MinMaxScaler  # Scales readings from 0 to 1.


# 1. Load and clean the air-quality readings.
df = pd.read_csv("AirQualityUCI.csv", sep=None, engine="python", dtype=str)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # Remove spare CSV columns.
df = df.drop(columns=["Date", "Time"], errors="ignore")  # Keep only sensor readings.
df = df.replace(",", ".", regex=True)  # Convert decimal commas, e.g. "2,6" to "2.6".
df = df.apply(pd.to_numeric, errors="coerce")  # Convert the readings to numbers.
df = df.replace(-200, np.nan).dropna()  # In this dataset, -200 means a missing reading.

# Use up to 1,000 complete rows so training finishes faster.
df = df.sample(n=min(1000, len(df)), random_state=42)
data = MinMaxScaler().fit_transform(df)  # Put every sensor on the same 0–1 scale.


# 2. Create a 10 × 10 map.
size = 10
epochs = 50  # One epoch means going through all the selected readings once.
rng = np.random.default_rng(42)  # Makes the run repeatable.
weights = rng.random((size, size, data.shape[1]))  # Each cell starts with one value per sensor.
rows, cols = np.indices((size, size))  # Store the row and column of every cell.


# 3. Find the cell whose values are closest to one air-quality reading.
def find_winner(reading):
    distances = np.linalg.norm(weights - reading, axis=2)  # Distance to each of the 100 cells.
    return np.unravel_index(distances.argmin(), distances.shape)  # Row and column of the closest cell.


# 4. Train the SOM.
for epoch in range(epochs):
    decay = np.exp(-epoch / epochs)  # Gradually reduce how much the map changes.
    rate = 0.5 * decay               # How far a cell moves toward a reading.
    radius = 5 * decay               # How widely the update spreads around the winner.

    for reading in rng.permutation(data):  # Visit the readings in a fresh random order.
        r, c = find_winner(reading)  # Find the best matching cell.

        # Cells near the winner learn more. Cells farther away learn less.
        distance_sq = (rows - r) ** 2 + (cols - c) ** 2
        influence = np.exp(-distance_sq / (2 * radius ** 2))

        # Move each cell's sensor values a little closer to the current reading.
        weights += rate * influence[:, :, None] * (reading - weights)


# 5. Build the U-Matrix: compare each cell with its immediate neighbors.
u_matrix = np.zeros((size, size))  # Store one average distance per cell.

for r, c in np.ndindex(size, size):  # Visit every cell in the grid.
    distances = []
    for nr, nc in [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]:  # Up, down, left, right.
        if 0 <= nr < size and 0 <= nc < size:  # Skip neighbors outside the grid.
            distances.append(np.linalg.norm(weights[r, c] - weights[nr, nc]))
    u_matrix[r, c] = np.mean(distances)  # Average distance to this cell's neighbors.
