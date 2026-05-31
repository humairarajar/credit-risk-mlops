import pickle
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                             classification_report)

# ============================================
#           Load Dataset
# ============================================
df = pd.read_csv("cs-training.csv")

# ============================================
#           Data Cleaning
# ============================================
# Drop unnecessary column
df.drop('Unnamed: 0', axis=1, inplace=True)

# Fill missing values with median
df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
df['NumberOfDependents'] = df['NumberOfDependents'].fillna(df['NumberOfDependents'].median())

# ============================================
#           Model Development
# ============================================
# Separate input and target
X = df.drop('SeriousDlqin2yrs', axis=1)
y = df['SeriousDlqin2yrs']

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
#           Models To Compare
# ============================================
models = {
    "LogisticRegression": LogisticRegression(
        class_weight='balanced',
        max_iter=1000
    ),
    "RandomForest": RandomForestClassifier(
        class_weight='balanced',
        n_estimators=100,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        scale_pos_weight=10,
        n_estimators=100,
        random_state=42
    )
}

# ============================================
#           MLflow Experiment Tracking
# ============================================
mlflow.set_experiment("Credit Risk Model")

# Track best model using F1 score
best_f1 = 0
best_model = None
best_model_name = ""

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    with mlflow.start_run(run_name=model_name):

        # Train model
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred, output_dict=True)

        # Log in MLflow
        mlflow.log_param("model", model_name)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("risky_recall",
                          report['1']['recall'])
        mlflow.log_metric("risky_f1",
                          report['1']['f1-score'])
        mlflow.log_metric("risky_precision",
                          report['1']['precision'])
        mlflow.sklearn.log_model(model, "model")

        print(f"Accuracy:     {round(acc, 4)}")
        print(f"Risky Recall: {round(report['1']['recall'], 4)}")
        print(f"Risky F1:     {round(report['1']['f1-score'], 4)}")

        # Best model select using F1 score
        if report['1']['f1-score'] > best_f1:
            best_f1 = report['1']['f1-score']
            best_model = model
            best_model_name = model_name

# ============================================
#           Best Model Save Karo
# ============================================
pickle.dump(best_model, open("credit_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print(f"\nBest Model: {best_model_name}")
print(f"Best Risky F1: {round(best_f1, 4)}")
print("\nBest model saved! ✅")
print("All experiments logged in MLflow! ✅")