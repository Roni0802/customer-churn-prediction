import pandas as pd
import joblib

# Load model, scaler, and columns
model = joblib.load("customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

# Test inputs (let's pick one set of values)
sample_input = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}

# Create a DataFrame
data = pd.DataFrame([sample_input])

# Apply get_dummies
data_dummies = pd.get_dummies(data)

# Reindex columns
data_features = data_dummies.reindex(columns=model_columns, fill_value=0)

# Scale
data_scaled = scaler.transform(data_features)

# Predict
prediction = model.predict(data_scaled)[0]
prob = model.predict_proba(data_scaled)[0]
print(f"Prediction: {prediction} (Probabilities: {prob})")
