# train.py - Model Training Script
# ====================================================
# This script generates synthetic customer churn data,
# trains a Bagging Classifier, and saves the model.
# ====================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ---------------------
# 1. Generate Dataset
# ---------------------
np.random.seed(42)
n_samples = 2000

# Simulate realistic bank customer data
data = {
    "CreditScore":     np.random.randint(300, 900, n_samples),
    "Age":             np.random.randint(18, 75, n_samples),
    "Tenure":          np.random.randint(0, 10, n_samples),
    "Balance":         np.round(np.random.uniform(0, 250000, n_samples), 2),
    "NumOfProducts":   np.random.randint(1, 5, n_samples),
    "IsActiveMember":  np.random.randint(0, 2, n_samples),
}
df = pd.DataFrame(data)

# Create churn labels with some logic (higher churn if inactive + low score)
churn_prob = (
    (df["IsActiveMember"] == 0).astype(int) * 0.3
    + (df["CreditScore"] < 500).astype(int) * 0.25
    + (df["Age"] > 55).astype(int) * 0.2
    + (df["NumOfProducts"] >= 3).astype(int) * 0.15
    + np.random.uniform(0, 0.3, n_samples)
)
df["Churn"] = (churn_prob > 0.55).astype(int)

print(f"Dataset shape: {df.shape}")
print(f"Churn distribution:\n{df['Churn'].value_counts()}\n")

# ---------------------
# 2. Prepare Features
# ---------------------
feature_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "IsActiveMember"]

X = df[feature_cols].values
y = df["Churn"].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (important for consistent predictions)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ---------------------
# 3. Train Bagging Model
# ---------------------
# BaggingClassifier: trains multiple Decision Trees on random subsets
# of data (bootstrap samples), then aggregates their predictions.
base_estimator = DecisionTreeClassifier(max_depth=5, random_state=42)

model = BaggingClassifier(
    estimator=base_estimator,
    n_estimators=100,      # number of trees
    max_samples=0.8,       # 80% of data per tree
    max_features=0.8,      # 80% of features per tree
    bootstrap=True,        # sampling with replacement
    random_state=42,
    n_jobs=-1              # use all CPU cores
)

print("Training Bagging Classifier...")
model.fit(X_train_scaled, y_train)

# ---------------------
# 4. Evaluate Model
# ---------------------
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# ---------------------
# 5. Save Model + Scaler
# ---------------------
# We save both model and scaler together as a dict
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler}, f)

print("✅ model.pkl saved successfully!")
