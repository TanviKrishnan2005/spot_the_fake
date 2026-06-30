# image_loader.py
#
# Purpose: Load an image from disk and prepare it for analysis.
# We resize every image to the same size (256x256).
# This is important because our FFT analysis is size-sensitive.

import cv2

# All images will be resized to this before analysis
TARGET_SIZE = (256, 256)


def load_image(image_path):
    """
    Read an image from disk and resize it to 256x256 pixels.

    Why 256x256?
    - Small enough to be fast
    - Large enough to capture the pixel grid pattern of a screen
    - Consistent size means all feature calculations are comparable

    Returns a BGR image array (OpenCV's default format).
    Raises an error if the file cannot be found or read.
    """

    img = cv2.imread(str(image_path))

    if img is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}\n"
            f"Check that the file exists and is a valid image (jpg, png)."
        )

    img_resized = cv2.resize(img, TARGET_SIZE)

    return img_resized


def to_grayscale(bgr_image):
    """
    Convert a colour image to grayscale.

    FFT and texture analysis work on single-channel (grayscale) images.
    OpenCV stores colour as BGR (Blue, Green, Red), so we convert accordingly.
    """

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return gray
