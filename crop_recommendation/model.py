"""Crop recommendation model using ensemble of ML algorithms."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
import joblib
from typing import Dict, List, Tuple, Optional
from feature_engineering import FeatureEngineer


class CropRecommender:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight='balanced'
        )
        self.gb_model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state
        )
        self.nn_model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            learning_rate='adaptive',
            max_iter=500,
            random_state=random_state
        )
        self.feature_engineer = FeatureEngineer()
        self.is_fitted = False
        self.model_weights = {'rf': 0.35, 'gb': 0.35, 'nn': 0.30}

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CropRecommender':
        y_train = y

        self.rf_model.fit(X, y_train)
        self.gb_model.fit(X, y_train)
        self.nn_model.fit(X, y_train)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        rf_pred = self.rf_model.predict_proba(X)
        gb_pred = self.gb_model.predict_proba(X)
        nn_pred = self.nn_model.predict_proba(X)

        ensemble_pred = (self.model_weights['rf'] * rf_pred +
                        self.model_weights['gb'] * gb_pred +
                        self.model_weights['nn'] * nn_pred)

        return np.argmax(ensemble_pred, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        rf_pred = self.rf_model.predict_proba(X)
        gb_pred = self.gb_model.predict_proba(X)
        nn_pred = self.nn_model.predict_proba(X)

        ensemble_pred = (self.model_weights['rf'] * rf_pred +
                        self.model_weights['gb'] * gb_pred +
                        self.model_weights['nn'] * nn_pred)

        return ensemble_pred

    def predict_with_confidence(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        confidence = np.max(probabilities, axis=1)

        return predictions, confidence

    def recommend(self, features: np.ndarray, top_k: int = 3) -> List[Dict]:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        probabilities = self.predict_proba(features.reshape(1, -1))[0]
        top_indices = np.argsort(probabilities)[::-1][:top_k]

        recommendations = []
        for idx in top_indices:
            recommendations.append({
                'crop': self.feature_engineer.decode_label(idx),
                'probability': float(probabilities[idx])
            })

        return recommendations

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")

        rf_score = cross_val_score(self.rf_model, X, y, cv=5, scoring='accuracy').mean()
        gb_score = cross_val_score(self.gb_model, X, y, cv=5, scoring='accuracy').mean()
        nn_score = cross_val_score(self.nn_model, X, y, cv=5, scoring='accuracy').mean()

        ensemble_predictions = self.predict(X)
        ensemble_accuracy = np.mean(ensemble_predictions == y)

        return {
            'rf_accuracy': float(rf_score),
            'gb_accuracy': float(gb_score),
            'nn_accuracy': float(nn_score),
            'ensemble_accuracy': float(ensemble_accuracy)
        }

    def save(self, filepath: str):
        model_data = {
            'rf_model': self.rf_model,
            'gb_model': self.gb_model,
            'nn_model': self.nn_model,
            'feature_engineer': self.feature_engineer,
            'is_fitted': self.is_fitted
        }
        joblib.dump(model_data, filepath)

    def load(self, filepath: str) -> 'CropRecommender':
        model_data = joblib.load(filepath)
        self.rf_model = model_data['rf_model']
        self.gb_model = model_data['gb_model']
        self.nn_model = model_data['nn_model']
        self.feature_engineer = model_data['feature_engineer']
        self.is_fitted = model_data['is_fitted']
        return self

    def get_feature_importance(self) -> Dict[str, float]:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        rf_importance = self.rf_model.feature_importances_
        feature_names = self.feature_engineer.get_feature_names()

        return dict(zip(feature_names, rf_importance.tolist()))

    def get_recommended_crops(self) -> List[str]:
        return self.feature_engineer.get_all_crop_labels()