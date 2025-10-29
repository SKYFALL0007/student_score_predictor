import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# ✅ Load dataset
print("✅ Dataset loaded successfully.")
data = pd.read_csv("data/student_scores.csv")
print(data.head())

# ✅ Split dataset into features and target
X = data[["Hours"]]
y = data["Scores"]

# ✅ Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# ✅ Predict on test data
y_pred = model.predict(X_test)

# ✅ Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")

# ✅ Ensure the models folder exists
os.makedirs("models", exist_ok=True)

# ✅ Save the trained model
model_path = "models/student_score_model.pkl"
joblib.dump(model, model_path)
print(f"✅ Model saved successfully at: {model_path}")