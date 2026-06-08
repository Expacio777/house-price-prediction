import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
housing = fetch_california_housing()

# Create dataframe
df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
score = model.score(X_test, y_test)
print("R² Score:", score)

# Predict a sample house price
sample_house = pd.DataFrame(
    [[8.3, 41, 6.9, 1.02, 322, 2.5, 37.88, -122.23]],
    columns=X.columns
)

prediction = model.predict(sample_house)
print("Predicted Price:", prediction[0])

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")