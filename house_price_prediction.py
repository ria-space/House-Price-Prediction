# ==========================================
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Step 1: Load Dataset

df = pd.read_csv("data/Housing.csv")

print("First Five Records:")
print(df.head())

# Step 2: Explore Dataset

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Handle Missing Values

for column in df.columns:

    if df[column].dtype == "object":
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

    else:
        df[column] = df[column].fillna(
            df[column].median()
        )

# Step 4: Encode Categorical Variables

df = pd.get_dummies(
    df,
    columns=[
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "prefarea",
        "furnishingstatus"
    ],
    drop_first=True,
    dtype=int
)

print("\nProcessed Dataset:")
print(df.head())

# Step 5: Separate Features and Target

X = df.drop("price", axis=1)

y = df["price"]

# Step 6: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 7: Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# Step 8: Predict House Prices

y_pred = model.predict(X_test)

# Step 9: Evaluate Model

r2 = r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

print("\nMODEL EVALUATION RESULTS")

print("R2 Score:", round(r2, 4))

print("Mean Absolute Error:", round(mae, 2))

print("Mean Squared Error:", round(mse, 2))

print("Root Mean Squared Error:", round(rmse, 2))

# Step 10: Create Prediction Results

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

os.makedirs("output", exist_ok=True)

results.to_csv(
    "output/predictions.csv",
    index=False
)

# Step 11: Visualize Actual vs Predicted Prices

os.makedirs("visualizations", exist_ok=True)

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x=y_test,
    y=y_pred
)

# Reference line for perfect predictions

min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--",
    color="red"
)

plt.title("Actual vs Predicted House Prices")

plt.xlabel("Actual House Prices")

plt.ylabel("Predicted House Prices")

plt.tight_layout()

plt.savefig(
    "visualizations/actual_vs_predicted.png",
    dpi=300
)

plt.show()

# Step 12: Final Results

print("\nPROJECT COMPLETED SUCCESSFULLY!")

print("Predictions saved in output/predictions.csv")

print("Visualization saved in visualizations/actual_vs_predicted.png")
