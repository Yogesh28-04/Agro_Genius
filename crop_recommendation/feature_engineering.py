"""Feature engineering module for crop recommendation system."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Tuple, Optional


class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_names = None

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        categorical_features = ['region', 'climate', 'soil_type', 'season']
        numerical_features = ['temperature', 'rainfall', 'soil_ph',
                             'nitrogen', 'phosphorus', 'potassium', 'land_area']

        encoded_df = df.copy()

        for col in categorical_features:
            le = LabelEncoder()
            encoded_df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le

        X = encoded_df[numerical_features + categorical_features].values
        X[:, :7] = self.scaler.fit_transform(X[:, :7])

        self.feature_names = numerical_features + categorical_features

        y = df['recommended_crop'].values
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        self.label_encoders['recommended_crop'] = label_encoder

        return X, y_encoded

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature_names is None:
            raise ValueError("Must fit_transform before transform")

        categorical_features = ['region', 'climate', 'soil_type', 'season']
        numerical_features = ['temperature', 'rainfall', 'soil_ph',
                             'nitrogen', 'phosphorus', 'potassium', 'land_area']

        encoded_df = df.copy()

        for col in categorical_features:
            if col in self.label_encoders:
                known_labels = set(self.label_encoders[col].classes_)
                df_values = df[col].values
                encoded_values = []
                for val in df_values:
                    if val in known_labels:
                        encoded_values.append(self.label_encoders[col].transform([val])[0])
                    else:
                        encoded_values.append(0)
                encoded_df[col] = encoded_values

        X = encoded_df[self.feature_names[:7] + categorical_features].values
        X[:, :7] = self.scaler.transform(X[:, :7])

        return X

    def get_feature_names(self) -> list:
        return self.feature_names

    def decode_label(self, label: int) -> str:
        if 'recommended_crop' in self.label_encoders:
            return self.label_encoders['recommended_crop'].inverse_transform([label])[0]
        return str(label)

    def get_all_crop_labels(self) -> list:
        return list(self.label_encoders['recommended_crop'].classes_)

    def get_recommended_crops(self) -> list:
        """Return list of all crop labels that can be recommended."""
        return self.get_all_crop_labels()