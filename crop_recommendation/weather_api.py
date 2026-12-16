"""Weather and location data integration for crop recommendation system."""

import requests
import json
from typing import Dict, Optional, Tuple
from datetime import datetime
import numpy as np


class WeatherDataAPI:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or "demo"
        self.base_url = "https://api.openweathermap.org/data/2.5"

    def get_weather_by_coords(self, lat: float, lon: float) -> Dict:
        """Get current weather by coordinates."""
        url = f"{self.base_url}/weather"
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric'
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def get_forecast_by_coords(self, lat: float, lon: float) -> Dict:
        """Get 5-day forecast by coordinates."""
        url = f"{self.base_url}/forecast"
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric'
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"error": str(e)}


class LocationService:
    def __init__(self):
        self.countries_regions = {
            'india': {
                'states': {
                    'punjab': {'region': 'temperate', 'climate': 'cool_moist', 'main_crops': ['wheat', 'rice', 'maize']},
                    'harkhana': {'region': 'tropical', 'climate': 'hot_wet', 'main_crops': ['rice', 'cotton', 'wheat']},
                    'west_bengal': {'region': 'tropical', 'climate': 'hot_wet', 'main_crops': ['rice', 'jute']},
                    'maharashtra': {'region': 'subtropical', 'climate': 'warm_moderate', 'main_crops': ['cotton', 'soybean', 'sugarcane']},
                    'tamil_nadu': {'region': 'tropical', 'climate': 'hot_wet', 'main_crops': ['rice', 'cotton']},
                    'karnataka': {'region': 'subtropical', 'climate': 'warm_moderate', 'main_crops': ['coffee', 'sugarcane']},
                    'andhra_pradesh': {'region': 'tropical', 'climate': 'hot_wet', 'main_crops': ['rice', 'cotton']},
                    'telangana': {'region': 'subtropical', 'climate': 'warm_moderate', 'main_crops': ['cotton', 'rice']},
                }
            },
            'usa': {
                'states': {
                    'california': {'region': 'arid', 'climate': 'hot_dry', 'main_crops': ['grapes', 'almonds', 'cotton']},
                    'iowa': {'region': 'temperate', 'climate': 'cool_moist', 'main_crops': ['corn', 'soybean']},
                    'kentucky': {'region': 'temperate', 'climate': 'warm_moderate', 'main_crops': ['tobacco', 'corn']},
                    'texas': {'region': 'arid', 'climate': 'hot_dry', 'main_crops': ['cotton', 'corn', 'wheat']},
                }
            },
            'brazil': {
                'states': {
                    'sao_paulo': {'region': 'temperate', 'climate': 'warm_moderate', 'main_crops': ['soybean', 'coffee']},
                    'mato_grosso': {'region': 'tropical', 'climate': 'hot_wet', 'main_crops': ['soybean', 'corn', 'beans']},
                }
            }
        }

    def determine_region_from_coords(self, lat: float, lon: float) -> Dict:
        """Determine climate and region based on coordinates using climate zones."""

        if lat >= 23.5 or lat <= -23.5:
            region = 'tropical' if abs(lat) < 15 else 'arid'
        elif 10 <= lat <= 23.5:
            region = 'subtropical'
        elif 0 <= lat <= 10:
            region = 'tropical'
        else:
            region = 'temperate'

        if lat >= 35:
            climate = 'cool_moist' if lon < 0 else 'cold_dry' if lon > 100 else 'cool_moist'
        elif lat >= 20:
            climate = 'warm_moderate'
        else:
            climate = 'hot_wet' if lon < 80 else 'hot_dry' if lon > 100 else 'warm_moderate'

        if lat < 0:
            region = 'tropical' if abs(lat) < 15 else 'temperate'

        return {
            'region': region,
            'climate': climate,
            'estimated_temperature': max(10, min(35, 25 + lat * 0.5)),
            'estimated_rainfall': max(300, min(2500, 1200 + abs(lat) * 20))
        }


class SoilDataService:
    """Simulate soil data from location (in production, use soil maps API)."""

    @staticmethod
    def get_soil_type_for_region(region: str, soil_map: Optional[Dict] = None) -> Dict:
        """Get typical soil characteristics for a region."""

        soil_profiles = {
            'tropical': {'soil_type': 'clay', 'soil_ph': 6.5, 'nitrogen_avg': 85, 'phosphorus_avg': 50, 'potassium_avg': 70},
            'subtropical': {'soil_type': 'loam', 'soil_ph': 6.0, 'nitrogen_avg': 70, 'phosphorus_avg': 40, 'potassium_avg': 55},
            'temperate': {'soil_type': 'silt', 'soil_ph': 6.8, 'nitrogen_avg': 60, 'phosphorus_avg': 35, 'potassium_avg': 50},
            'arid': {'soil_type': 'sandy', 'soil_ph': 7.5, 'nitrogen_avg': 45, 'phosphorus_avg': 25, 'potassium_avg': 40},
            'mountain': {'soil_type': 'loam', 'soil_ph': 5.5, 'nitrogen_avg': 55, 'phosphorus_avg': 30, 'potassium_avg': 45},
        }

        return soil_profiles.get(region, soil_profiles['temperate'])

    @staticmethod
    def get_season() -> str:
        """Get current season based on date."""
        month = datetime.now().month

        if month in [6, 7, 8]:
            return 'monsoon'
        elif month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        else:
            return 'summer'


class LocationResolver:
    """Main class to resolve all farm data from minimal inputs."""

    def __init__(self, weather_api: Optional[WeatherDataAPI] = None,
                 location_service: Optional[LocationService] = None,
                 soil_service: Optional[SoilDataService] = None):
        self.weather_api = weather_api or WeatherDataAPI()
        self.location_service = location_service or LocationService()
        self.soil_service = soil_service or SoilDataService()

    def get_farm_data(self, lat: Optional[float] = None, lon: Optional[float] = None,
                      region_override: Optional[str] = None) -> Dict:
        """Get complete farm data from coordinates or region name."""

        result = {}

        if region_override:
            loc_data = {'region': region_override}
            if region_override in ['tropical', 'subtropical', 'temperate', 'arid', 'mountain']:
                climate_zone = self.location_service.determine_region_from_coords(0, 0)
                climate_zone['region'] = region_override
                loc_data = climate_zone
        elif lat is not None and lon is not None:
            weather = self.weather_api.get_weather_by_coords(lat, lon)
            loc_data = self.location_service.determine_region_from_coords(lat, lon)

            if 'error' not in weather:
                result['temperature'] = weather.get('main', {}).get('temp', loc_data['estimated_temperature'])
                result['rainfall'] = self._estimate_rainfall_from_weather(weather, lat, lon)
            else:
                result['temperature'] = loc_data['estimated_temperature']
                result['rainfall'] = loc_data['estimated_rainfall']
        else:
            return {
                'error': 'Please provide either latitude/longitude or region name',
                'requires_manual_input': True
            }

        if 'region' not in result:
            result['region'] = loc_data['region']
            result['climate'] = loc_data['climate']

        soil_data = self.soil_service.get_soil_type_for_region(result['region'])
        result.update(soil_data)

        result['season'] = self.soil_service.get_season()
        result['land_area'] = 2.0

        return result

    def _estimate_rainfall_from_weather(self, weather: Dict, lat: float, lon: float) -> float:
        """Estimate annual rainfall from current weather data."""

        base_rainfall = 1000 if weather.get('weather', [{}])[0].get('main') in ['Rain', 'Drizzle'] else 600

        lat_factor = 1 + (abs(lat) / 30)
        lon_factor = 1.2 if 60 < lon < 100 else 0.8

        return min(3000, max(300, base_rainfall * lat_factor * lon_factor))

    def get_nearby_weather_station(self, lat: float, lon: float) -> Dict:
        """Find the nearest weather station or provide fallback data."""

        return {
            'latitude': lat,
            'longitude': lon,
            'timezone': self._get_timezone(lat, lon),
            'region_climate': self.location_service.determine_region_from_coords(lat, lon)
        }

    def _get_timezone(self, lat: float, lon: float) -> str:
        """Get approximate timezone from coordinates."""
        tz_offset = int(lon / 15)
        sign = '+' if tz_offset >= 0 else ''
        return f"UTC{sign}{abs(tz_offset)}:00"


class AutoFillForm:
    """Generate form data that can be auto-filled for users."""

    def __init__(self, resolver: LocationResolver):
        self.resolver = resolver

    def auto_fill_from_location(self, lat: Optional[float] = None, lon: Optional[float] = None,
                                 region: Optional[str] = None, country: Optional[str] = None) -> Dict:
        """Generate form data with auto-filled values."""

        farm_data = self.resolver.get_farm_data(lat=lat, lon=lon, region_override=region)

        if 'error' in farm_data:
            return farm_data

        form_data = {
            'region': farm_data.get('region', 'tropical'),
            'climate': farm_data.get('climate', 'hot_wet'),
            'temperature': round(farm_data.get('temperature', 25), 1),
            'rainfall': round(farm_data.get('rainfall', 1000), 0),
            'soil_ph': round(farm_data.get('soil_ph', 6.5), 1),
            'nitrogen': round(farm_data.get('nitrogen_avg', 70), 0),
            'phosphorus': round(farm_data.get('phosphorus_avg', 40), 0),
            'potassium': round(farm_data.get('potassium_avg', 55), 0),
            'soil_type': farm_data.get('soil_type', 'loam'),
            'season': farm_data.get('season', 'summer'),
            'land_area': farm_data.get('land_area', 2.0),
            'auto_filled': True
        }

        return form_data

    def get_user_input_prompt(self) -> str:
        """Return instructions for users providing data."""
        return """
        To get crop recommendations, you can either:
        1. Share your location (latitude/longitude) - we'll auto-fill all data
        2. Select your region from the dropdown - we'll estimate weather and soil
        3. Manually enter all values if preferred

        Your privacy is respected - location data is not stored.
        """


if __name__ == '__main__':
    resolver = LocationResolver()
    autofill = AutoFillForm(resolver)

    print("=" * 60)
    print("LOCATION-BASED CROP RECOMMENDATION DEMO")
    print("=" * 60)

    test_locations = [
        {'name': 'Delhi, India', 'lat': 28.6139, 'lon': 77.2090},
        {'name': 'California, USA', 'lat': 36.7783, 'lon': -119.4179},
        {'name': 'São Paulo, Brazil', 'lat': -23.5505, 'lon': -46.6333},
    ]

    for loc in test_locations:
        print(f"\n{loc['name']} (Lat: {loc['lat']}, Lon: {loc['lon']}):")
        data = autofill.auto_fill_from_location(lat=loc['lat'], lon=loc['lon'])
        if 'error' in data:
            print(f"  Error: {data['error']}")
        else:
            print(f"  Region: {data['region']}")
            print(f"  Climate: {data['climate']}")
            print(f"  Auto-filled values:")
            print(f"    Temperature: {data['temperature']}°C")
            print(f"    Rainfall: {data['rainfall']} mm/year")
            print(f"    Soil pH: {data['soil_ph']}")
            print(f"    N: {data['nitrogen']} ppm, P: {data['phosphorus']} ppm, K: {data['potassium']} ppm")
            print(f"    Soil Type: {data['soil_type']}")
            print(f"    Season: {data['season']}")