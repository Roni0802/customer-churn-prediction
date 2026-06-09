from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
import pandas as pd
import joblib
from fastapi.staticfiles import StaticFiles

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

# Load models and pipelines
model = joblib.load("customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

@app.post("/predict")
def predict(
    request: Request,
    gender: str = Form(...),
    SeniorCitizen: int = Form(...),
    Partner: str = Form(...),
    Dependents: str = Form(...),
    tenure: int = Form(...),
    PhoneService: str = Form(...),
    MultipleLines: str = Form(...),
    InternetService: str = Form(...),
    OnlineSecurity: str = Form(...),
    OnlineBackup: str = Form(...),
    DeviceProtection: str = Form(...),
    TechSupport: str = Form(...),
    StreamingTV: str = Form(...),
    StreamingMovies: str = Form(...),
    Contract: str = Form(...),
    PaperlessBilling: str = Form(...),
    PaymentMethod: str = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...)
):
    # 1. Create dictionary of inputs
    input_data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    # 2. Convert to DataFrame
    data_df = pd.DataFrame([input_data])

    # 3. Apply get_dummies
    data_dummies = pd.get_dummies(data_df)

    # 4. Reindex to align columns with training data
    data_features = data_dummies.reindex(columns=model_columns, fill_value=0)

    # 5. Scale features
    data_scaled = scaler.transform(data_features)

    # 6. Prediction and Probabilities
    prediction = model.predict(data_scaled)[0]
    probabilities = model.predict_proba(data_scaled)[0]
    
    # MLP outputs probability of Churn_Yes as the second column
    churn_probability = float(probabilities[1])
    
    result = "Customer May Leave" if prediction else "Customer Will Stay"
    result_class = "churn" if prediction else "stay"
    
    # Save input values so we can pre-populate the form with last submitted data if desired
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": result,
            "result_class": result_class,
            "probability": f"{churn_probability * 100:.1f}%",
            "prob_percent": churn_probability * 100,
            "inputs": input_data
        }
    )