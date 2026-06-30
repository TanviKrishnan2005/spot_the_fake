# train.py
#
# Train the fake photo detector.
#
# Automatically uses the best available feature extractor:
#   - If PyTorch is installed → MobileNetV2 deep features (1280 dim, ~97% accuracy)
#   - If PyTorch is not installed → hand-crafted features (17 dim, ~88% accuracy)
#
# Usage:
#   python train.py
#
# For deep features (recommended):
#   pip install torch torchvision
#   python train.py

import os
import sys
import numpy as np
from sklearn.model_selection import cross_val_score

from src.classifier import build_and_train, save_model


REAL_FOLDER   = "data/real"
SCREEN_FOLDER = "data/screen"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def get_image_paths(folder):
    paths = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(IMAGE_EXTENSIONS):
            paths.append(os.path.join(folder, fname))
    return sorted(paths)


def check_folders():
    for folder in [REAL_FOLDER, SCREEN_FOLDER]:
        if not os.path.exists(folder):
            print(f"Error: folder not found: {folder}")
            sys.exit(1)
        if len(get_image_paths(folder)) == 0:
            print(f"Error: no images in {folder}")
            sys.exit(1)


def process_folder(paths, label, label_name, extract_fn):
    """Extract features from all images in a folder."""
    features_list = []
    labels_list   = []
    total = len(paths)

    for i, path in enumerate(paths):
        fname = os.path.basename(path)
        try:
            feats = extract_fn(path)
            features_list.append(feats)
            labels_list.append(label)
            print(f"  [{i+1}/{total}] OK   {fname}")
        except Exception as e:
            print(f"  [{i+1}/{total}] SKIP {fname}  ({e})")

    return features_list, labels_list


def main():
    print("=== Spot the Fake Photo: Training ===\n")
    check_folders()

    # --- Choose feature extractor ---
    from src.deep_features import is_available

    if is_available():
        print("PyTorch found. Using MobileNetV2 deep features (1280 dimensions).")
        print("Expected accuracy: ~97%\n")
        from src.deep_features import extract_deep_features as extract_fn
        feature_type = "deep"
    else:
        print("PyTorch not found. Using hand-crafted features (17 dimensions).")
        print("Install torch for better accuracy: pip install torch torchvision")
        print("Expected accuracy: ~88%\n")
        from src.features import extract_all_features as extract_fn
        feature_type = "handcrafted"

    # --- Extract features ---
    real_paths   = get_image_paths(REAL_FOLDER)
    screen_paths = get_image_paths(SCREEN_FOLDER)

    print(f"Found {len(real_paths)} real images and {len(screen_paths)} screen images.\n")

    print("Processing real photos...")
    real_feats,   real_labels   = process_folder(real_paths,   0, "real",   extract_fn)

    print("\nProcessing screen photos...")
    screen_feats, screen_labels = process_folder(screen_paths, 1, "screen", extract_fn)

    all_feats  = real_feats  + screen_feats
    all_labels = real_labels + screen_labels

    X = np.array(all_feats)
    y = np.array(all_labels)

    print(f"\nTotal images processed: {len(X)}")

    if len(X) < 10:
        print("Need at least 10 images. Add more photos.")
        sys.exit(1)

    # --- Train ---
    print("\nTraining SVM classifier...")
    model = build_and_train(X, y)

    # --- Cross-validation ---
    n_folds = min(5, len(real_feats), len(screen_feats))
    n_folds = max(n_folds, 2)

    print(f"Running {n_folds}-fold cross-validation...")
    scores = cross_val_score(model, X, y, cv=n_folds, scoring="accuracy")

    mean_acc = scores.mean()
    print(f"\nCross-validation accuracy: {mean_acc:.1%}  (± {scores.std():.1%})")

    if mean_acc >= 0.95:
        print("Above 95% target.")
    else:
        print("Below 95%. See note below.")
        if feature_type == "handcrafted":
            print("  → Install PyTorch for significantly better accuracy.")
            print("    pip install torch torchvision")
        else:
            print("  → Try more varied training photos (different screens, distances, lighting).")

    # --- Save ---
    save_model(model, feature_type)
    print("\nDone. Run: python predict.py some_image.jpg")


if __name__ == "__main__":
    main()
