# Credit Risk Prediction — End-to-End ML Pipeline

A machine learning system that predicts whether a loan applicant will default on their payment, built with a full MLOps pipeline.

---

## Project Overview

Banks need to identify risky loan applicants before approving loans. This project builds an end-to-end ML pipeline that:
- Trains and compares 3 ML models on 150,000 real bank records
- Tracks all experiments using MLflow
- Serves predictions via a REST API built with FastAPI

---

## Results

| Model | Accuracy | Risky Recall | Risky F1 |
|-------|----------|--------------|----------|
| Logistic Regression | 77.4% | 64.8% | 0.272 |
| Random Forest | 93.7% | 16.3% | 0.251 |
| XGBoost ✅ | 85.8% | 64.4% | 0.372 |

**Best Model: XGBoost** — Selected based on highest F1 score

---

## Why XGBoost Won?

Random Forest had the highest accuracy (93%) but only 16% recall on risky borrowers — meaning it missed 84% of defaulters. XGBoost achieved the best balance between accuracy and recall, making it the most suitable model for this business problem.

---

## Tech Stack

- **Python** — Core language
- **Scikit-learn** — ML models and preprocessing
- **XGBoost** — Best performing model
- **MLflow** — Experiment tracking and model registry
- **FastAPI** — Model deployment as REST API
- **Pandas / NumPy** — Data processing

---

## Project Structure

```
credit-risk-mlops/
│
├── train.py                        # ML pipeline — training and MLflow tracking
├── app.py                          # FastAPI REST API
├── credit_model.pkl                # Saved best model
├── scaler.pkl                      # Saved scaler
├── cs-training.csv                 # Dataset
├── requirements.txt                # Dependencies
├── .gitignore                      # Files to ignore
├── mlflow.db                       # MLflow database
├── notebooks/
│   └── credit_risk_model.ipynb     # EDA and experiments
└── README.md                       # Project documentation
```

---

## How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/humairarajar/credit-risk-mlops
cd credit-risk-mlops
```

### 2. Install Dependencies
```
pip install -r requirements.txt
```

### 3. Train the Models
```
python train.py
```
This will train all 3 models, log metrics to MLflow, and save the best model as `credit_model.pkl`.

### 4. View MLflow Experiments
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://127.0.0.1:5000` to compare all experiment runs.

### 5. Start the FastAPI Server
```
uvicorn app:app --reload
```
API will be live at `http://127.0.0.1:8000`.

---

## API Usage

> 💡 **Interactive testing:** `http://127.0.0.1:8000/docs`

**GET** `/`

Response:
```json
{"message": "Credit Risk Model API is running! ✅"}
```

---

**POST** `/predict`

Request:
```json
{
  "RevolvingUtilizationOfUnsecuredLines": 0.5,
  "age": 45,
  "NumberOfTime30_59DaysPastDueNotWorse": 0,
  "DebtRatio": 0.3,
  "MonthlyIncome": 5000.0,
  "NumberOfOpenCreditLinesAndLoans": 6,
  "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 1,
  "NumberOfTime60_89DaysPastDueNotWorse": 0,
  "NumberOfDependents": 2
}
```

Response:
```json
{
  "prediction": 0,
  "result": "Safe ✅",
  "risk_probability": 0.08
}
```

---

## Dataset

- **Source:** [Give Me Some Credit — Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit)
- **Size:** 150,000 records
- **Target:** `SeriousDlqin2yrs` (0 = No Default, 1 = Default)

---

## Author

**Humaira Rajar**  
[GitHub](https://github.com/humairarajar)
