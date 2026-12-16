# Smart Crop Recommendation System

An AI-powered web application that recommends the best crops for a farmer's specific location, soil conditions, and climate.

## Overview

This system helps farmers select suitable crops by analyzing:
- **Live weather data** auto-fetched from Open-Meteo API based on location
- **Soil properties** (sand/silt/clay percentages, pH) from PixelGust SoilGrids API
- **NPK nutrient levels** with adjustable sliders and soil-type presets
- **Geographical region** and **season** calculations

## Features

### 1. Location & Live Weather
- India-only state/city dropdown with 36 states/UTs and 300+ cities
- Auto-fetches temperature, humidity, and annual rainfall (mm/year) from Open-Meteo
- Fallback preset data when network is blocked

### 2. Soil Type & pH
- Auto-estimates sand/silt/clay from SoilGrids for your coordinates
- Classifies soil type (sandy, clay, silt, loam, peaty)
- Manual pH override with slider and dropdown
- Visual soil composition bars

### 3. NPK Nutrients
- Nitrogen, Phosphorus, Potassium sliders (0-300 ppm range)
- Soil-type presets to quickly fill NPK values
- Real-time updates as you adjust

### 4. Crop Recommendations
- **Ensemble scoring model** based on your Python-trained profiles:
  - Temperature: 15% weight
  - Rainfall: 25% weight  
  - pH: 10% weight
  - N: 10% weight
  - P: 10% weight
  - K: 10% weight
  - Region: 15% weight
  - Season: 5% weight × yield factor
- Top 3 recommended crops with suitability % scores
- Market demand classification (High/Medium/Low)
- Detailed factor analysis for each crop

## How to Use

1. **Select your state** from the dropdown
2. **Select your city/district** from the cascading city dropdown
3. **Click "Fetch Live Weather & Soil"** to auto-fill weather and soil data
   - Or press "Recommend Crops" to see results from preset data immediately
4. **Adjust NPK sliders** or use soil-type presets
5. **Press "Recommend Crops"** to see top 3 crop recommendations

## Technical Details

### APIs Used
- **Open-Meteo Geocoding**: `https://geocoding-api.open-meteo.com/v1/search`
- **Open-Meteo Forecast**: `https://api.open-meteo.com/v1/forecast`
- **PixelGust SoilGrids**: `https://pixelgust.com/v1/soil`

### Scoring Formula
```
suitability = (temp_score×0.15 + rain_score×0.25 + ph_score×0.10 
              + N_score×0.10 + P_score×0.10 + K_score×0.10 
              + regionScore×0.15 + seasonScore×0.05) × yieldFactor
```

### India States Covered
36 states/Union Territories including Andhra Pradesh, Maharashtra, Tamil Nadu, Karnataka, Gujarat, Rajasthan, etc.

## File Structure
- `smart_crop_app.html` - Single-file application with HTML, CSS, and JavaScript

## Running Locally
1. Open `smart_crop_app.html` in any modern browser
2. Or start a local server: `python -m http.server 8080` and navigate to `http://localhost:8080`