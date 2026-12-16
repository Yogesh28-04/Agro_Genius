"""Generate synthetic crop dataset for training the recommendation model."""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

CROP_PROFILES = {
    'rice': {'temp_range': (20, 35), 'rainfall_range': (1000, 2000), 'ph_range': (5.5, 7.0), 'nitrogen': (80, 150), 'phosphorus': (40, 80), 'potassium': (40, 120), 'yield_factor': 0.9},
    'wheat': {'temp_range': (10, 25), 'rainfall_range': (500, 1000), 'ph_range': (6.0, 7.5), 'nitrogen': (60, 120), 'phosphorus': (30, 60), 'potassium': (30, 90), 'yield_factor': 0.8},
    'maize': {'temp_range': (18, 30), 'rainfall_range': (500, 1000), 'ph_range': (5.5, 7.0), 'nitrogen': (70, 140), 'phosphorus': (30, 70), 'potassium': (40, 100), 'yield_factor': 0.85},
    'soybean': {'temp_range': (18, 28), 'rainfall_range': (400, 800), 'ph_range': (6.0, 7.0), 'nitrogen': (50, 100), 'phosphorus': (25, 50), 'potassium': (25, 70), 'yield_factor': 0.75},
    'potato': {'temp_range': (15, 25), 'rainfall_range': (400, 600), 'ph_range': (5.0, 6.5), 'nitrogen': (40, 80), 'phosphorus': (30, 60), 'potassium': (50, 100), 'yield_factor': 0.7},
    'cotton': {'temp_range': (20, 30), 'rainfall_range': (500, 1200), 'ph_range': (6.0, 7.5), 'nitrogen': (30, 60), 'phosphorus': (20, 40), 'potassium': (40, 80), 'yield_factor': 0.8},
    'coffee': {'temp_range': (15, 25), 'rainfall_range': (1500, 2500), 'ph_range': (5.5, 6.5), 'nitrogen': (40, 80), 'phosphorus': (30, 60), 'potassium': (30, 60), 'yield_factor': 0.65},
    'tea': {'temp_range': (10, 25), 'rainfall_range': (1500, 3000), 'ph_range': (4.5, 5.5), 'nitrogen': (50, 100), 'phosphorus': (25, 50), 'potassium': (40, 80), 'yield_factor': 0.6},
    'coconut': {'temp_range': (22, 35), 'rainfall_range': (1500, 3000), 'ph_range': (5.0, 6.5), 'nitrogen': (60, 120), 'phosphorus': (40, 80), 'potassium': (80, 150), 'yield_factor': 0.95},
    'jute': {'temp_range': (20, 35), 'rainfall_range': (1000, 2000), 'ph_range': (5.5, 7.0), 'nitrogen': (50, 100), 'phosphorus': (30, 60), 'potassium': (30, 80), 'yield_factor': 0.8},
    'millet': {'temp_range': (20, 35), 'rainfall_range': (300, 800), 'ph_range': (5.5, 7.0), 'nitrogen': (40, 80), 'phosphorus': (20, 40), 'potassium': (20, 60), 'yield_factor': 0.7},
    'sugarcane': {'temp_range': (20, 35), 'rainfall_range': (1200, 2000), 'ph_range': (5.5, 7.0), 'nitrogen': (100, 200), 'phosphorus': (50, 100), 'potassium': (100, 200), 'yield_factor': 0.95},
}

def generate_synthetic_data(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)

    data = []
    for _ in range(n_samples):
        region = np.random.choice(['tropical', 'subtropical', 'temperate', 'arid', 'mountain'])
        climate = np.random.choice(['hot_wet', 'hot_dry', 'warm_moderate', 'cool_moist', 'cold_dry'])

        if climate in ['hot_wet', 'tropical']:
            temp = np.random.uniform(22, 35)
            rainfall = np.random.uniform(1000, 2500)
        elif climate in ['hot_dry', 'arid']:
            temp = np.random.uniform(25, 40)
            rainfall = np.random.uniform(200, 600)
        elif climate in ['warm_moderate']:
            temp = np.random.uniform(20, 30)
            rainfall = np.random.uniform(600, 1200)
        elif climate in ['cool_moist', 'temperate']:
            temp = np.random.uniform(10, 22)
            rainfall = np.random.uniform(600, 1500)
        else:
            temp = np.random.uniform(5, 15)
            rainfall = np.random.uniform(300, 800)

        soil_ph = np.random.uniform(4.5, 8.0)
        nitrogen = np.random.uniform(20, 200)
        phosphorus = np.random.uniform(15, 100)
        potassium = np.random.uniform(15, 200)
        soil_type = np.random.choice(['clay', 'sandy', 'loam', 'silt', 'peaty'])
        season = np.random.choice(['monsoon', 'winter', 'spring', 'summer', 'autumn'])
        land_area = np.random.uniform(0.5, 10.0)

        suitability_scores = {}
        for crop, profile in CROP_PROFILES.items():
            temp_score = max(0, 1 - abs(temp - np.mean(profile['temp_range'])) / (profile['temp_range'][1] - profile['temp_range'][0]) if profile['temp_range'][1] != profile['temp_range'][0] else 1)
            rain_score = max(0, 1 - abs(rainfall - np.mean(profile['rainfall_range'])) / (profile['rainfall_range'][1] - profile['rainfall_range'][0]) if profile['rainfall_range'][1] != profile['rainfall_range'][0] else 1)
            ph_score = max(0, 1 - abs(soil_ph - np.mean(profile['ph_range'])) / (profile['ph_range'][1] - profile['ph_range'][0]) if profile['ph_range'][1] != profile['ph_range'][0] else 1)

            n_score = max(0, 1 - abs(nitrogen - np.mean(profile['nitrogen'])) / (profile['nitrogen'][1] - profile['nitrogen'][0]) if profile['nitrogen'][1] != profile['nitrogen'][0] else 1)
            p_score = max(0, 1 - abs(phosphorus - np.mean(profile['phosphorus'])) / (profile['phosphorus'][1] - profile['phosphorus'][0]) if profile['phosphorus'][1] != profile['phosphorus'][0] else 1)
            k_score = max(0, 1 - abs(potassium - np.mean(profile['potassium'])) / (profile['potassium'][1] - profile['potassium'][0]) if profile['potassium'][1] != profile['potassium'][0] else 1)

            region_score = 0.9 if region in ['tropical', 'subtropical'] and crop in ['rice', 'cotton', 'sugarcane', 'coconut', 'jute'] else \
                          0.9 if region == 'temperate' and crop in ['wheat', 'potato', 'apple'] else \
                          0.9 if region in ['arid', 'mountain'] and crop in ['millet', 'sugarcane', 'date'] else 0.6

            season_score = {'monsoon': 0.9 if crop in ['rice', 'cotton', 'jute'] else 0.7,
                            'winter': 0.9 if crop in ['wheat', 'potato', 'cabbage'] else 0.6,
                            'summer': 0.9 if crop in ['maize', 'sugarcane', 'cotton'] else 0.6,
                            'spring': 0.8 if crop in ['soybean', 'wheat'] else 0.6,
                            'autumn': 0.8 if crop in ['potato', 'cabbage'] else 0.6}.get(season, 0.7)

            overall_score = (temp_score * 0.15 + rain_score * 0.25 + ph_score * 0.1 +
                           n_score * 0.1 + p_score * 0.1 + k_score * 0.1 +
                           region_score * 0.15 + season_score * 0.05) * profile['yield_factor']
            suitability_scores[crop] = overall_score

        crop_idx = np.argmax(list(suitability_scores.values()))
        recommended_crop = list(suitability_scores.keys())[crop_idx]

        data.append({
            'region': region,
            'climate': climate,
            'temperature': round(temp, 2),
            'rainfall': round(rainfall, 2),
            'soil_ph': round(soil_ph, 2),
            'nitrogen': round(nitrogen, 2),
            'phosphorus': round(phosphorus, 2),
            'potassium': round(potassium, 2),
            'soil_type': soil_type,
            'season': season,
            'land_area': round(land_area, 2),
            'recommended_crop': recommended_crop,
            'suitability_score': round(suitability_scores[recommended_crop], 4)
        })

    return pd.DataFrame(data)

if __name__ == '__main__':
    df = generate_synthetic_data()
    df.to_csv('crop_data.csv', index=False)
    print(f"Generated {len(df)} samples")
    print(df.head())