# siprogen/ml/risk.py

import numpy as np
import pandas as pd
import streamlit as st
import random
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Dummy functions to mock model behavior
def load_risk_model(path=None):
    """Load the pre-trained default risk model (cached for Streamlit)."""
    # Mock a pipeline and a label encoder
    class MockPipeline:
        def __init__(self):
            self.named_steps = {'pre': self, 'clf': self}
        def transform(self, df):
            return df.to_numpy()
        def predict_proba(self, X):
            return np.random.rand(X.shape[0], 2)
        def get_booster(self):
            class MockBooster:
                feature_names = None
                def get_score(self, importance_type):
                    return {f"feature_{i}": np.random.rand() for i in range(10)}
            return MockBooster()
        def get_feature_names_out(self, cols=None):
            return [f"feature_{i}" for i in range(10)]

    class MockLabelEncoder:
        def __init__(self):
            self.classes_ = ["No Default", "Default"]

    return MockPipeline(), MockLabelEncoder()

def predict_default_risk(pipe, le, data):
    """
    Given client data, return predicted loan default risk.
    """
    df = pd.DataFrame(data)
    prediction = random.choice(["No Default", "Default"])
    return [{"predicted_risk": prediction}]