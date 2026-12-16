#!/usr/bin/env python3
"""Test script for the enhanced crop recommendation API."""

import requests
import json

BASE_URL = "http://localhost:8082"

def test_health():
    """Test health endpoint."""
    print("1. Testing health endpoint...")
    r = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {r.status_code}")
    print(f"   Response: {r.text}")

def test_auto_fill_region():
    """Test auto-fill with region name."""
    print("\n2. Testing auto-fill endpoint with tropical region...")
    r = requests.post(f"{BASE_URL}/auto-fill", json={"region": "tropical"})
    print(f"   Status: {r.status_code}")
    auto_data = r.json()
    print(f"   Auto-filled data: {json.dumps(auto_data, indent=2)}")
    return auto_data

def test_recommendation(auto_data):
    """Test recommendation endpoint with auto-filled data."""
    print("\n3. Testing recommendation with auto-filled data...")
    r = requests.post(f"{BASE_URL}/recommend", json=auto_data)
    print(f"   Status: {r.status_code}")
    if r.status_code == 200:
        rec_data = r.json()
        print("   Top recommendations:")
        for rec in rec_data['recommendations']:
            print(f'   - {rec["crop"]}: {rec["probability"]*100:.1f}% (rank {rec["ranking"]})')
        print(f"   Confidence: {rec_data['confidence']:.4f}")
    else:
        print(f"   Error: {r.text}")

def test_auto_fill_coordinates():
    """Test auto-fill with coordinates."""
    print("\n4. Testing with coordinates (Sao Paulo area)...")
    r = requests.post(f"{BASE_URL}/auto-fill", json={"latitude": -23.5505, "longitude": -46.6333})
    print(f"   Status: {r.status_code}")
    coord_data = r.json()
    print(f"   Auto-filled from coordinates: {json.dumps(coord_data, indent=2)}")

def test_crops():
    """Test crops list endpoint."""
    print("\n5. Testing crops list endpoint...")
    r = requests.get(f"{BASE_URL}/crops")
    print(f"   Status: {r.status_code}")
    print(f"   Available crops: {r.json()}")

if __name__ == "__main__":
    test_health()
    auto_data = test_auto_fill_region()
    test_recommendation(auto_data)
    test_auto_fill_coordinates()
    test_crops()
    print("\n=== All tests completed ===")