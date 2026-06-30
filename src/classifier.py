# classifier.py
#
# Handles: build, train, save, load, predict.
#
# Version 3: the saved model file now stores BOTH the trained model
# AND which feature extractor was used (deep or hand-crafted).
# This is needed because predict.py must use the same features as train.py.

import os
import pickle
import numpy as np

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


MODEL_SAVE_PATH = "model/model.pkl"


def build_and_train(X_train, y_train):
    """
    Train an SVM classifier on the extracted features.

    Works for both 17-dim hand-crafted features and 1280-dim deep features.
    StandardScaler normalises the features first.
    SVM with RBF kernel finds the best decision boundary.
    """

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    return model


def save_model(model, feature_type, path=MODEL_SAVE_PATH):
    """
    Save the trained model AND the feature type together.

    We save both because predict.py needs to know which feature extractor
    to use — it must match what was used during training.

    feature_type: 'deep' or 'handcrafted'
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    bundle = {
        "model":        model,
        "feature_type": feature_type
    }

    with open(path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Model saved to: {path}  (feature_type={feature_type})")


def load_model(path=MODEL_SAVE_PATH):
    """
    Load the model bundle from disk.
    Returns a dict with 'model' and 'feature_type' keys.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run 'python train.py' first."
        )

    with open(path, "rb") as f:
        bundle = pickle.load(f)

    # Handle old format (just the model, no feature_type)
    if not isinstance(bundle, dict):
        bundle = {"model": bundle, "feature_type": "handcrafted"}

    return bundle


def predict_probability(model, features):
    """
    Return probability that image is a screen photo (0.0 to 1.0).
    """
    features_array = np.array([features])
    probabilities  = model.predict_proba(features_array)
    return float(probabilities[0][1])
