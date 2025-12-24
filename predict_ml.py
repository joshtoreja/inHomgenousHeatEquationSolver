import numpy as np
import joblib

from inHomogenousSolver import time_to_steady_state


# -------------------------------
# Load trained ML model
# -------------------------------
model = joblib.load("steady_state_model.pkl")
print("Loaded ML model: steady_state_model.pkl")


# -------------------------------
# Feature importance (global sensitivity)
# -------------------------------
feature_names = ["L", "k", "TL", "TR", "Tinit", "tol"]

print("\nFeature importance (global sensitivity):")
for name, importance in zip(feature_names, model.feature_importances_):
    print(f"{name}: {importance:.3f}")



print(
    "\nSensitivity explanation:\n"
    "Each value represents how important that parameter is for predicting steady-state time.\n"
    "Higher values mean the model relies more strongly on that parameter.\n"
    "Lower values mean the parameter has less influence on the prediction.\n"
    "All values sum to 1 and reflect overall influence across all training cases."
)

print("Parameter guidance (based on training data)")
print("The ML model is most reliable within these ranges:\n")

print("L     : 3.0  – 4.0      meters")
print("k     : 5e-6 – 3e-5     m^2/s   (strongest influence on t_ss)")
print("TL    : 280  – 300      °C")
print("TR    : 300  – 325      °C   (typically TR > TL)")
print("Tinit : between TL and TR (°C)")
print("tol   : 0.5  – 2.0      °C   (smaller tol → longer t_ss)")





# -------------------------------
# Choose parameter input mode
# -------------------------------
use_defaults = input(
    "\nUse default physical parameters? (y/n): "
).strip().lower()


if use_defaults == "y":
    L = 3.8
    k = 1.2e-5
    TL = 285
    TR = 320
    Tinit = 300
    tol = 1.0

    print("\nUsing default parameters:")
    print(f"L = {L}")
    print(f"k = {k}")
    print(f"TL = {TL}")
    print(f"TR = {TR}")
    print(f"Tinit = {Tinit}")
    print(f"tol = {tol}")

else:
    print("\nEnter physical parameters:")

    L = float(input("L (length in m): "))
    k = float(input("k (thermal diffusivity in m^2/s): "))
    TL = float(input("TL (left boundary temperature in C): "))
    TR = float(input("TR (right boundary temperature in C): "))
    Tinit = float(input("Tinit (initial temperature in C): "))
    tol = float(input("tol (steady-state tolerance in C): "))


# -------------------------------
# ML prediction
# -------------------------------
X_new = np.array([[L, k, TL, TR, Tinit, tol]], dtype=float)
t_ss_ml = model.predict(X_new)[0]

print("\nML prediction")
print(f"Predicted steady-state time t_ss ≈ {t_ss_ml:.0f} s")


# -------------------------------
# Physics solver prediction
# -------------------------------
t_ss_phys, diff = time_to_steady_state(
    k=k,
    L=L,
    n_terms=500,
    Tinit=Tinit,
    TL=TL,
    TR=TR,
    tol=tol,
    dt=500
)

print("\nPhysics solver result")
print(f"Physics steady-state time t_ss ≈ {t_ss_phys:.0f} s")
print(f"Final max deviation at stop: {diff:.4f} °C")


# -------------------------------
# Compare ML vs Physics
# -------------------------------
error = abs(t_ss_ml - t_ss_phys)

print("\nComparison")
print(f"Absolute error |ML − Physics| ≈ {error:.0f} s")
print(f"Percent error ≈ {100 * error / t_ss_phys:.2f}%")
