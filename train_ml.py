import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import joblib


df = pd.read_csv("steady_state_data.csv")

print("Loaded dataset")
print("Shape: ", df.shape)
print(df.head())

X = df[["L", "k", "TL", "TR", "Tinit", "tol"]]
y = df["t_ss"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel evaluation")
print(f"Mean Absolute Error (MAE): {mae:.0f} seconds")
print(f"R^2 score: {r2:.3f}")

print("\nSample predictions (True vs Predicted):")
for i in range(min(10, len(y_test))):
    true_val = y_test.iloc[i]
    pred_val = y_pred[i]
    print(f"True: {true_val:.0f} s | Pred: {pred_val:.0f} s")

print("\nFeature importances:")
for name, importance in zip(X.columns, model.feature_importances_):
    print(f"{name}: {importance:.3f}")

joblib.dump(model, "steady_state_model.pkl")
print("\nSaved model as steady_state_model.pkl")
