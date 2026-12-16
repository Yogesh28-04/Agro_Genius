"""Enhanced FastAPI server with weather/location integration."""

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import joblib
import os
import json

from weather_api import LocationResolver, AutoFillForm, WeatherDataAPI

MODEL_PATH = 'crop_recommender.pkl'


class LocationInput(BaseModel):
    """Input for location-based auto-fill."""
    latitude: Optional[float] = Field(None, description="Latitude in decimal degrees")
    longitude: Optional[float] = Field(None, description="Longitude in decimal degrees")
    region: Optional[str] = Field(None, description="Region name: tropical, subtropical, temperate, arid, mountain")


class CropInput(BaseModel):
    """Full crop recommendation input."""
    region: str = Field(..., description="Region type: tropical, subtropical, temperate, arid, mountain")
    climate: str = Field(..., description="Climate type: hot_wet, hot_dry, warm_moderate, cool_moist, cold_dry")
    temperature: float = Field(..., ge=-10, le=50, description="Temperature in Celsius")
    rainfall: float = Field(..., ge=0, le=5000, description="Annual rainfall in mm")
    soil_ph: float = Field(..., ge=4.0, le=9.0, description="Soil pH value")
    nitrogen: float = Field(..., ge=0, le=300, description="Nitrogen content in ppm")
    phosphorus: float = Field(..., ge=0, le=200, description="Phosphorus content in ppm")
    potassium: float = Field(..., ge=0, le=300, description="Potassium content in ppm")
    soil_type: str = Field(..., description="Soil type: clay, sandy, loam, silt, peaty")
    season: str = Field(..., description="Season: monsoon, winter, spring, summer, autumn")
    land_area: float = Field(..., ge=0.1, le=100, description="Land area in hectares")

    @validator('region')
    def validate_region(cls, v):
        valid = ['tropical', 'subtropical', 'temperate', 'arid', 'mountain']
        if v not in valid:
            raise ValueError(f"Region must be one of {valid}")
        return v

    @validator('climate')
    def validate_climate(cls, v):
        valid = ['hot_wet', 'hot_dry', 'warm_moderate', 'cool_moist', 'cold_dry']
        if v not in valid:
            raise ValueError(f"Climate must be one of {valid}")
        return v

    @validator('soil_type')
    def validate_soil_type(cls, v):
        valid = ['clay', 'sandy', 'loam', 'silt', 'peaty']
        if v not in valid:
            raise ValueError(f"Soil type must be one of {valid}")
        return v

    @validator('season')
    def validate_season(cls, v):
        valid = ['monsoon', 'winter', 'spring', 'summer', 'autumn']
        if v not in valid:
            raise ValueError(f"Season must be one of {valid}")
        return v


class CropRecommendation(BaseModel):
    crop: str
    probability: float
    ranking: int


class RecommendationResponse(BaseModel):
    recommendations: List[CropRecommendation]
    confidence: float
    top_recommendation: str


app = FastAPI(
    title="Smart Crop Recommendation System",
    description="AI-powered crop recommendation system with auto-fill from location",
    version="2.0.0"
)

recommender = None
fe = None
resolver = None
autofill = None


@app.on_event("startup")
async def startup_event():
    global recommender, fe, resolver, autofill
    if os.path.exists(MODEL_PATH):
        model_data = joblib.load(MODEL_PATH)
        recommender = model_data['rf_model']
        fe = model_data['feature_engineer']
    else:
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Please run training first.")

    resolver = LocationResolver()
    autofill = AutoFillForm(resolver)


@app.get("/")
async def serve_frontend():
    return FileResponse("frontend/index.html")


@app.post("/auto-fill", response_model=dict)
async def get_auto_fill_data(location: LocationInput):
    """Get auto-filled farm data from location or region."""
    if location.latitude is not None and location.longitude is not None:
        data = autofill.auto_fill_from_location(lat=location.latitude, lon=location.longitude)
    elif location.region:
        data = autofill.auto_fill_from_location(region=location.region)
    else:
        raise HTTPException(status_code=400, detail="Provide latitude/longitude or region")

    return data


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendation(input_data: CropInput):
    if recommender is None or fe is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        input_dict = input_data.dict()
        df = pd.DataFrame([input_dict])

        features = fe.transform(df)

        rf_proba = recommender.predict_proba(features)[0]
        top_indices = np.argsort(rf_proba)[::-1][:3]

        recommendations = []
        for rank, idx in enumerate(top_indices, 1):
            crop = fe.decode_label(idx)
            prob = float(rf_proba[idx])
            recommendations.append(CropRecommendation(
                crop=crop,
                probability=prob,
                ranking=rank
            ))

        confidence = float(np.max(rf_proba))
        top_crop = recommendations[0].crop

        return RecommendationResponse(
            recommendations=recommendations,
            confidence=confidence,
            top_recommendation=top_crop
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/crops", response_model=List[str])
async def list_crops():
    if recommender is None or fe is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return fe.get_recommended_crops()


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": recommender is not None}


@app.on_event("shutdown")
async def cleanup():
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)