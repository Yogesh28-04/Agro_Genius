"""FastAPI server with rate limiting and version endpoint."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
import time
import os

app = FastAPI(title="Smart Crop System", version="2.1.0")

request_times = {}

@app.middleware("http")
async def rate_limit(request: Request, call_next):
    client_ip = request.client.host
    current_time = time.time()
    if client_ip not in request_times:
        request_times[client_ip] = []
    request_times[client_ip] = [t for t in request_times[client_ip] if current_time - t < 60]
    if len(request_times[client_ip]) >= 60:
        raise HTTPException(429, "Rate limit exceeded")
    request_times[client_ip].append(current_time)
    return await call_next(request)

@app.get("/version")
async def version():
    return {"api_version": "2.1.0", "rate_limit": "60/min"}

@app.get("/")
async def serve():
    return FileResponse("frontend/index.html")