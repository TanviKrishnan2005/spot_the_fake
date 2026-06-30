"""Fill this in. That's the whole interface.

Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)
A hard 0 or 1 is fine if your method gives a yes/no answer.
"""

import sys
from PIL import Image


def predict(image_path: str) -> float:
    img = Image.open(image_path).convert("RGB")

    # --- Try trained model first (always preferred) ---
    try:
        from src.classifier import load_model, predict_probability

        bundle       = load_model()
        model        = bundle["model"]
        feature_type = bundle["feature_type"]

        # Use the same feature extractor that was used during training
        if feature_type == "deep":
            from src.deep_features import extract_deep_features
            features = extract_deep_features(image_path)
        else:
            from src.features import extract_all_features
            features = extract_all_features(image_path)

        return predict_probability(model, features)

    except FileNotFoundError:
        # No trained model found — use training-free FFT algorithm
        from src.fallback import predict_without_model
        return predict_without_model(img)


if __name__ == "__main__":
    print(predict(sys.argv[1]))
