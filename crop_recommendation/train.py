"""Training script for the crop recommendation model."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_synthetic_data
from feature_engineering import FeatureEngineer
from model import CropRecommender


def train_model(n_samples: int = 10000, test_size: float = 0.2, seed: int = 42):
    print("Generating synthetic dataset...")
    df = generate_synthetic_data(n_samples=n_samples, seed=seed)
    print(f"Dataset shape: {df.shape}")
    print(f"Crops available: {df['recommended_crop'].unique()}")

    print("\nSplitting data...")
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=df['recommended_crop'])
    print(f"Training samples: {len(train_df)}, Test samples: {len(test_df)}")

    print("\nFitting feature engineer...")
    fe = FeatureEngineer()
    X_train, y_train = fe.fit_transform(train_df)
    X_test = fe.transform(test_df)
    le = fe.label_encoders['recommended_crop']
    y_test = le.transform(test_df['recommended_crop'].values)

    print(f"Features: {fe.get_feature_names()}")
    print(f"Target classes: {fe.decode_label(0)} to {fe.decode_label(len(fe.get_all_crop_labels())-1)}")

    print("\nTraining crop recommender model...")
    recommender = CropRecommender(random_state=seed)
    recommender.feature_engineer = fe
    recommender.fit(X_train, y_train)

    print("\nEvaluating model...")
    results = recommender.evaluate(X_test, y_test)
    print(f"Performance Results:\n  RF Accuracy: {results['rf_accuracy']:.4f}")
    print(f"  GB Accuracy: {results['gb_accuracy']:.4f}")
    print(f"  NN Accuracy: {results['nn_accuracy']:.4f}")
    print(f"  Ensemble Accuracy: {results['ensemble_accuracy']:.4f}")

    print("\nFeature importance (Random Forest):")
    importance = recommender.get_feature_importance()
    sorted_importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    for feature, score in list(sorted_importance.items())[:10]:
        print(f"  {feature}: {score:.4f}")

    print("\nSaving model...")
    recommender.save('crop_recommender.pkl')

    print("\nModel training complete!")
    print(f"Model saved to: crop_recommender.pkl")

    return recommender, df


if __name__ == '__main__':
    recommender, df = train_model(n_samples=10000)

    print("\n" + "="*60)
    print("SAMPLE RECOMMENDATIONS")
    print("="*60)

    test_sample = df.sample(5, random_state=42).iloc[0]
    print(f"\nTest conditions:")
    print(f"  Temperature: {test_sample['temperature']}°C")
    print(f"  Rainfall: {test_sample['rainfall']} mm")
    print(f"  Soil pH: {test_sample['soil_ph']}")
    print(f"  Nitrogen: {test_sample['nitrogen']} ppm")
    print(f"  Phosphorus: {test_sample['phosphorus']} ppm")
    print(f"  Potassium: {test_sample['potassium']} ppm")

    features = np.zeros(len(recommender.feature_engineer.get_feature_names()))
    numerical_cols = ['temperature', 'rainfall', 'soil_ph', 'nitrogen', 'phosphorus', 'potassium', 'land_area']
    for i, col in enumerate(numerical_cols):
        if col in test_sample.index:
            features[i] = test_sample[col]

    recommendations = recommender.recommend(features)
    print(f"\nTop recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec['crop']} (confidence: {rec['probability']:.2%})")
    print(f"\nActual crop: {test_sample['recommended_crop']} (suitability: {test_sample['suitability_score']:.4f})")