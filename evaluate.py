# evaluate.py
#
# Purpose: Test the trained model on your images and see per-image results.
#
# This is useful to:
#   - Confirm accuracy after training
#   - See which images are being misclassified
#   - Understand how confident the model is on each image
#
# Usage:
#   python evaluate.py
#
# Note: For a truly honest accuracy number, test on images the model
# has never seen. Ideally keep a separate test set when collecting data.

import os
import sys
import numpy as np

from src.features import extract_all_features
from src.classifier import load_model, predict_probability


# Folder paths
REAL_FOLDER   = "data/real"
SCREEN_FOLDER = "data/screen"

# Images with supported extensions
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

# Score threshold: above this = predicted as screen
THRESHOLD = 0.5


def evaluate_folder(model, folder_path, true_label, label_name):
    """
    Run prediction on all images in one folder.
    Print a line per image showing the score and whether it was correct.

    Returns (correct_count, total_count).
    """

    correct = 0
    total   = 0

    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith(IMAGE_EXTENSIONS):
            continue

        image_path = os.path.join(folder_path, filename)

        try:
            features = extract_all_features(image_path)
            score    = predict_probability(model, features)

            # Classify using threshold
            predicted_label = 1 if score >= THRESHOLD else 0
            is_correct      = (predicted_label == true_label)

            status = "OK   " if is_correct else "WRONG"
            print(f"  [{status}] score={score:.2f}  {filename}")

            if is_correct:
                correct += 1
            total += 1

        except Exception as error:
            print(f"  [SKIP ] {filename}  ({error})")

    return correct, total


def main():

    print("=== Spot the Fake Photo: Evaluation ===")

    # Load the trained model
    model = load_model()

    print(f"\nThreshold: {THRESHOLD}  (score >= {THRESHOLD} = screen)")

    print(f"\nReal photos (correct if score < {THRESHOLD}):")
    real_correct, real_total = evaluate_folder(
        model, REAL_FOLDER, true_label=0, label_name="real"
    )

    print(f"\nScreen photos (correct if score >= {THRESHOLD}):")
    screen_correct, screen_total = evaluate_folder(
        model, SCREEN_FOLDER, true_label=1, label_name="screen"
    )

    # Summary
    total_correct = real_correct   + screen_correct
    total_images  = real_total     + screen_total

    if total_images == 0:
        print("\nNo images found to evaluate.")
        return

    accuracy = total_correct / total_images

    print("\n--- Summary ---")
    print(f"Real photos:    {real_correct}/{real_total} correct")
    print(f"Screen photos:  {screen_correct}/{screen_total} correct")
    print(f"Overall:        {accuracy:.1%}  ({total_correct}/{total_images})")


if __name__ == "__main__":
    main()
