


from fastapi import FastAPI
import pickle
import pandas as pd

from churn_input import churn_input

# Create app
app = FastAPI(
    title="OTT Churn Prediction API",
    version="1.0"
)

# Load model
with open("xg_boost_churn_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/")
def check():
    return {"status": "API is running"}

@app.post("/predict")
def predict_churn(data: churn_input):
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_df)[0]  # 0 or 1

    return {
        "prediction_raw": int(prediction),
        "churn_prediction": "Yes" if prediction == 1 else "No"
    }