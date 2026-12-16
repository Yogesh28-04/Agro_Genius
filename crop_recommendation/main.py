"""Main server that serves both API and frontend."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from api_enhanced import app, MODEL_PATH
import joblib

app = FastAPI(title="Smart Crop Recommendation System")


@app.on_event("startup")
async def startup_event():
    if os.path.exists(MODEL_PATH):
        model_data = joblib.load(MODEL_PATH)
        import api_enhanced
        api_enhanced.recommender = model_data['rf_model']
        api_enhanced.fe = model_data['feature_engineer']


@app.get("/")
async def serve_frontend():
    return FileResponse("frontend/index.html")


app.mount("/static", StaticFiles(directory="frontend"), name="static")

app.routes.extend(app.routes)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)