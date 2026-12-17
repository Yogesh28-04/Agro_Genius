"""Crop recommendation model with version tracking."""

import joblib
import os
from datetime import datetime

class ModelVersion:
    def __init__(self, version, date, weights):
        self.version = version
        self.date = date
        self.weights = weights

    def to_dict(self):
        return {"version": self.version, "date": self.date.isoformat(), "weights": self.weights}

class CropRecommender:
    def __init__(self, version="2.0.0"):
        self.version = version
        self.date = datetime.now()
        self.weights = {'rf': 0.35, 'gb': 0.35, 'nn': 0.30}
        self.meta = ModelVersion(version, self.date, self.weights)
        self.trained = False

    def update_weights(self, weights):
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        self.weights = weights
        self.meta = ModelVersion(self.version, self.date, self.weights)

    def save(self, path='model.pkl'):
        data = {"version": self.version, "meta": self.meta.to_dict(), "weights": self.weights}
        joblib.dump(data, path)

    @classmethod
    def load(cls, path='model.pkl'):
        if os.path.exists(path):
            data = joblib.load(path)
            inst = cls(version=data.get("version", "2.0.0"))
            inst.weights = data.get("weights", {'rf': 0.35, 'gb': 0.35, 'nn': 0.30})
            inst.meta = ModelVersion(data.get("version", "2.0.0"), data.get("meta", {}).get("date", datetime.now()), inst.weights)
            inst.trained = True
            return inst
        return cls()

    def info(self):
        return {"version": self.version, "weights": self.weights}