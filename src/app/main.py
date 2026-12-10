from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr

from src.serving.inference import predict


app=FastAPI(
    title="Telco Customer churn Prediction API ",
    description="ML API for predicting customer churn in telecom industry"
    )


### @decorator :they tell someone go on this route run this fun.
@app.get("/")
def root():
    return {'status':'ok'}


# === REQUEST DATA SCHEMA ===
# Pydantic model for automatic validation and API documentation

class CustomerData(BaseModel):
        """
        Customer data schema for churn prediction.
        This schema defines the exact 18 features required for churn prediction.
        """
        # Demographics
        gender: str                
        Partner: str               # "Yes" or "No"
        Dependents: str            
        
        # Phone services
        PhoneService: str          
        MultipleLines: str         
        
        # Internet services  
        InternetService: str       
        OnlineSecurity: str        
        OnlineBackup: str          
        DeviceProtection: str      
        TechSupport: str           
        StreamingTV: str           
        StreamingMovies: str       
        
        # Account information
        Contract: str             
        PaperlessBilling: str      
        PaymentMethod: str        
        
        # Numeric features
        tenure: int                
        MonthlyCharges: float   
        TotalCharges: float
     
@app.post("/predict")
def get_prediction(data:CustomerData):
    """
    Main prediction endpoint for customer churn prediction.
    
    This endpoint:
    1. Receives validated customer data via Pydantic model
    2. Calls the inference pipeline to transform features and predict
    3. Returns churn prediction in JSON format
    
    """
    try:
        result=predict(data.model_dump())
        return {"prediction":result}
    except Exception as e:
        return {"status":str(e)}     
    
    
# ============GRADIO UI================

def gradio_interface(
    gender,
    Partner,
    Dependents,
    PhoneService,
    MultipleLines,
    InternetService,
    OnlineSecurity,
    OnlineBackup,
    DeviceProtection,
    TechSupport,
    StreamingTV,
    StreamingMovies,
    Contract,
    PaperlessBilling,
    PaymentMethod,
    tenure,
    MonthlyCharges,
    TotalCharges,
):
    payload = {
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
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
        "tenure": int(tenure) if tenure is not None else 0,
        "MonthlyCharges": float(MonthlyCharges) if MonthlyCharges is not None else 0.0,
        "TotalCharges": float(TotalCharges) if TotalCharges is not None else 0.0,
    }

    try:
        return str(predict(payload))
    except Exception as e:
        return f"Error: {e}"


demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
        gr.Dropdown(["Yes", "No"], label="Partner", value="No"),
        gr.Dropdown(["Yes", "No"], label="Dependents", value="No"),
        gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes"),
        gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines", value="No"),
        gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service", value="Fiber optic"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV", value="Yes"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies", value="Yes"),
        gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract", value="Month-to-month"),
        gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes"),
        gr.Dropdown(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            label="Payment Method",
            value="Electronic check",
        ),
        gr.Number(label="Tenure (months)", value=1, minimum=0, maximum=100),
        gr.Number(label="Monthly Charges ($)", value=85.0, minimum=0, maximum=200),
        gr.Number(label="Total Charges ($)", value=85.0, minimum=0, maximum=10000),
    ],
    outputs=gr.Textbox(label="Churn Prediction", lines=2),
    title="Telco Customer Churn Predictor",
    description=(
        "**Predict customer churn probability using machine learning**\n\n"
        "Fill in the customer details below to get a churn prediction. The model uses LightGBM "
        "trained on historical telecom customer data to identify customers at risk of churning.\n\n"
    ),
    examples=[
        [
            "Female","No","No",  "Yes",
            "No","Fiber optic","No","No","No","No",
            "Yes", "Yes", "Month-to-month", "Yes", "Electronic check",
            1,85.0, 85.0,
        ],
        [
            "Male","Yes","Yes",
            "Yes","Yes","DSL","Yes",
            "Yes","Yes", "Yes","No","No",
            "Two year","No","Credit card (automatic)",
            60, 45.0,2700.0,
        ],
    ],
    
)

app = gr.mount_gradio_app(app, demo, path="/ui")