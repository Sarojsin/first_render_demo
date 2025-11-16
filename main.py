# # main.py
# from fastapi import FastAPI, Request, Form
# from fastapi.responses import HTMLResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# import joblib
# import numpy as np
# import pandas as pd
# from pydantic import BaseModel
# import os

# app = FastAPI(title="Laptop Price Predictor", version="1.0")

# # Mount static files and templates
# app.mount("/static", StaticFiles(directory="static"), name="static")
# templates = Jinja2Templates(directory="templates")

# # Load model and encoders
# try:
#     model = joblib.load('laptop_price_model.joblib')
#     label_encoders = joblib.load('label_encoders.joblib')
#     print("Model and encoders loaded successfully!")
# except Exception as e:
#     print(f"Error loading model: {e}")
#     model = None
#     label_encoders = None

# class LaptopFeatures(BaseModel):
#     brand: str
#     processor: str
#     ram_gb: int
#     storage_gb: int
#     storage_type: str
#     screen_size: float
#     graphics: str
#     condition: str
#     age_years: int

# @app.get("/", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/predict", response_class=HTMLResponse)
# async def predict_price(
#     request: Request,
#     brand: str = Form(...),
#     processor: str = Form(...),
#     ram_gb: int = Form(...),
#     storage_gb: int = Form(...),
#     storage_type: str = Form(...),
#     screen_size: float = Form(...),
#     graphics: str = Form(...),
#     condition: str = Form(...),
#     age_years: int = Form(...)
# ):
#     if model is None:
#         return templates.TemplateResponse("index.html", {
#             "request": request,
#             "error": "Model not loaded properly"
#         })
    
#     try:
#         # Prepare input data
#         input_data = {
#             'brand': brand,
#             'processor': processor,
#             'ram_gb': ram_gb,
#             'storage_gb': storage_gb,
#             'storage_type': storage_type,
#             'screen_size': screen_size,
#             'graphics': graphics,
#             'condition': condition,
#             'age_years': age_years
#         }
        
#         # Convert to DataFrame
#         input_df = pd.DataFrame([input_data])
        
#         # Encode categorical variables
#         for col, encoder in label_encoders.items():
#             if col in input_df.columns:
#                 # Handle unseen labels
#                 input_df[col] = input_df[col].apply(
#                     lambda x: x if x in encoder.classes_ else encoder.classes_[0]
#                 )
#                 input_df[col] = encoder.transform(input_df[col])
        
#         # Ensure correct column order
#         input_df = input_df[list(label_encoders.keys()) + ['ram_gb', 'storage_gb', 'screen_size', 'age_years']]
        
#         # Make prediction
#         prediction = model.predict(input_df)[0]
        
#         return templates.TemplateResponse("index.html", {
#             "request": request,
#             "prediction": f"₹{prediction:,.2f}",
#             "input_data": input_data
#         })
        
#     except Exception as e:
#         return templates.TemplateResponse("index.html", {
#             "request": request,
#             "error": f"Prediction error: {str(e)}"
#         })

# @app.post("/api/predict")
# async def api_predict(features: LaptopFeatures):
#     if model is None:
#         return {"error": "Model not loaded"}
    
#     try:
#         input_data = features.dict()
#         input_df = pd.DataFrame([input_data])
        
#         # Encode categorical variables
#         for col, encoder in label_encoders.items():
#             if col in input_df.columns:
#                 input_df[col] = input_df[col].apply(
#                     lambda x: x if x in encoder.classes_ else encoder.classes_[0]
#                 )
#                 input_df[col] = encoder.transform(input_df[col])
        
#         input_df = input_df[list(label_encoders.keys()) + ['ram_gb', 'storage_gb', 'screen_size', 'age_years']]
        
#         prediction = model.predict(input_df)[0]
        
#         return {
#             "predicted_price": round(float(prediction), 2),
#             "currency": "INR",
#             "features": features.dict()
#         }
        
#     except Exception as e:
#         return {"error": str(e)}

# @app.get("/health")
# async def health_check():
#     return {"status": "healthy", "model_loaded": model is not None}

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# main.py (updated)
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from typing import Optional
import os

app = FastAPI(title="Laptop Price Predictor Pro", version="2.0")

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model
try:
    model_data = joblib.load('laptop_price_model.joblib')
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    feature_names = model_data['feature_names']
    print("✅ Model loaded successfully!")
    print(f"✅ Features: {feature_names}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    label_encoders = None
    feature_names = []

class LaptopFeatures(BaseModel):
    brand: str
    processor: str
    ram_gb: int
    storage_gb: int
    storage_type: str
    screen_size: float
    graphics: str
    condition: str
    age_years: int
    screen_resolution: Optional[str] = "1920x1080"
    screen_technology: Optional[str] = "IPS"
    weight_kg: Optional[float] = 1.8
    battery_life_hrs: Optional[float] = 8.0
    has_touchscreen: Optional[int] = 0
    has_backlit_keyboard: Optional[int] = 0

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict_price(request: Request, brand: str = Form(...), processor: str = Form(...),
                       ram_gb: int = Form(...), storage_gb: int = Form(...),
                       storage_type: str = Form(...), screen_size: float = Form(...),
                       graphics: str = Form(...), condition: str = Form(...),
                       age_years: int = Form(...), screen_resolution: str = Form("1920x1080"),
                       screen_technology: str = Form("IPS"), weight_kg: float = Form(1.8),
                       battery_life_hrs: float = Form(8.0), has_touchscreen: int = Form(0),
                       has_backlit_keyboard: int = Form(0)):
    
    if model is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "Model not loaded properly. Please try again later."
        })
    
    try:
        # Prepare input data
        input_data = {
            'brand': brand,
            'processor': processor,
            'ram_gb': ram_gb,
            'storage_gb': storage_gb,
            'storage_type': storage_type,
            'screen_size': screen_size,
            'graphics': graphics,
            'condition': condition,
            'age_years': age_years,
            'screen_resolution': screen_resolution,
            'screen_technology': screen_technology,
            'weight_kg': weight_kg,
            'battery_life_hrs': battery_life_hrs,
            'has_touchscreen': has_touchscreen,
            'has_backlit_keyboard': has_backlit_keyboard
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col, encoder in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = input_df[col].apply(
                    lambda x: str(x) if str(x) in encoder.classes_ else encoder.classes_[0]
                )
                input_df[col] = encoder.transform(input_df[col])
        
        # Ensure correct column order and handle missing features
        for feature in feature_names:
            if feature not in input_df.columns:
                input_df[feature] = 0  # Default value for missing features
        
        input_df = input_df[feature_names]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Calculate confidence score (simplified)
        confidence = min(95, max(70, 100 - (abs(prediction - 50000) / 50000) * 30))
        
        return templates.TemplateResponse("index.html", {
            "request": request,
            "prediction": f"₹{prediction:,.2f}",
            "confidence": f"{confidence:.1f}%",
            "input_data": input_data
        })
        
    except Exception as e:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": f"Prediction error: {str(e)}"
        })

@app.post("/api/predict")
async def api_predict(features: LaptopFeatures):
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        input_data = features.dict()
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col, encoder in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = input_df[col].apply(
                    lambda x: str(x) if str(x) in encoder.classes_ else encoder.classes_[0]
                )
                input_df[col] = encoder.transform(input_df[col])
        
        # Ensure correct column order
        for feature in feature_names:
            if feature not in input_df.columns:
                input_df[feature] = 0
        
        input_df = input_df[feature_names]
        
        prediction = model.predict(input_df)[0]
        
        return {
            "predicted_price": round(float(prediction), 2),
            "currency": "INR",
            "confidence_score": f"{min(95, max(70, 100 - (abs(prediction - 50000) / 50000) * 30)):.1f}%",
            "features": features.dict()
        }
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "model_loaded": model is not None,
        "features_loaded": len(feature_names) if feature_names else 0
    }

@app.get("/features")
async def get_features():
    return {
        "available_features": feature_names,
        "categorical_encoders": list(label_encoders.keys()) if label_encoders else []
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)