# app.py - Flask Web Application
# ====================================================
# Customer Churn Prediction Web App
# Loads trained Bagging model and serves predictions
# via a simple HTML form.
# ====================================================

from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# ---------------------
# Load model + scaler
# ---------------------
with open("model.pkl", "rb") as f:
    saved = pickle.load(f)

model  = saved["model"]
scaler = saved["scaler"]

# ---------------------
# Home Route
# ---------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            # --- Read form inputs ---
            credit_score     = float(request.form["credit_score"])
            age              = float(request.form["age"])
            tenure           = float(request.form["tenure"])
            balance          = float(request.form["balance"])
            num_products     = float(request.form["num_products"])
            is_active_member = float(request.form["is_active_member"])

            # --- Basic input validation ---
            if not (300 <= credit_score <= 900):
                raise ValueError("Credit Score must be between 300 and 900.")
            if not (18 <= age <= 100):
                raise ValueError("Age must be between 18 and 100.")
            if not (0 <= tenure <= 10):
                raise ValueError("Tenure must be between 0 and 10.")
            if balance < 0:
                raise ValueError("Balance cannot be negative.")
            if not (1 <= num_products <= 4):
                raise ValueError("Number of Products must be between 1 and 4.")
            if is_active_member not in [0, 1]:
                raise ValueError("Is Active Member must be 0 or 1.")

            # --- Prepare input array ---
            features = np.array([[
                credit_score,
                age,
                tenure,
                balance,
                num_products,
                is_active_member
            ]])

            # --- Scale using same scaler from training ---
            features_scaled = scaler.transform(features)

            # --- Predict ---
            pred        = model.predict(features_scaled)[0]
            pred_proba  = model.predict_proba(features_scaled)[0]

            prediction  = "Yes 🚨" if pred == 1 else "No ✅"
            probability = round(pred_proba[1] * 100, 2)   # probability of churn

        except ValueError as ve:
            error = str(ve)
        except Exception as e:
            error = f"Unexpected error: {str(e)}"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error
    )

# ---------------------
# Run App
# ---------------------
if __name__ == "__main__":
    # Debug=False for production; Render uses gunicorn anyway
    app.run(debug=True, host="0.0.0.0", port=5000)
