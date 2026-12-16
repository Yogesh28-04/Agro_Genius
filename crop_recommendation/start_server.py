#!/usr/bin/env python3
"""Start the crop recommendation server."""

import uvicorn
from api_enhanced import app, MODEL_PATH
import joblib
import os

# Load and verify model before starting
print("=" * 60)
print("CROP RECOMMENDATION SERVER STARTUP")
print("=" * 60)

if os.path.exists(MODEL_PATH):
    print(f"Loading model from: {MODEL_PATH}")
    model_data = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully!")
    print(f"  - RF model type: {type(model_data['rf_model'])}")
    print(f"  - Feature engineer type: {type(model_data['feature_engineer'])}")
    print(f"  - Available crops: {model_data['feature_engineer'].get_recommended_crops()}")
else:
    print(f"ERROR: Model file not found at {MODEL_PATH}")

print("=" * 60)
print("Starting server on http://0.0.0.0:8000")
print("Access the frontend at: http://localhost:8081")
print("=" * 60)

uvicorn.run(app, host="0.0.0.0", port=8081)