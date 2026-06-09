import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "ChurnShield" in response.text
    print("GET / passed!")

def test_predict():
    # Construct a valid form payload representing a typical high-risk customer
    payload = {
        "gender": "Female",
        "SeniorCitizen": "1",
        "Partner": "No",
        "Dependents": "No",
        "tenure": "2",
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": "95.85",
        "TotalCharges": "191.70"
    }
    
    response = client.post("/predict", data=payload)
    assert response.status_code == 200
    assert "Customer May Leave" in response.text or "Customer Will Stay" in response.text
    assert "Churn Risk" in response.text
    print("POST /predict passed!")

if __name__ == "__main__":
    test_home()
    test_predict()
    print("All automated API tests completed successfully!")
