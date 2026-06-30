# features.py
#
# Purpose: Extract numerical features from an image.
#
# Version 2: upgraded from 9 features to 17 features.
# Added: gradient, brightness, multi-band FFT, local texture.
# More features = more signal = better accuracy.
#
# Feature groups:
#   1. FFT features         (4 numbers) - screen pixel grid detection
#   2. Colour features      (5 numbers) - screen light emission
#   3. Texture features     (2 numbers) - surface texture
#   4. Gradient features    (2 numbers) - edge strength patterns
#   5. Brightness features  (2 numbers) - screen backlight uniformity
#   6. Local texture        (2 numbers) - patch-level variation
#   Total:                  17 numbers

import cv2
import numpy as np

from src.image_loader import load_image, to_grayscale


# -------------------------------------------------------------------
# FEATURE GROUP 1: FFT Features (4 features, was 2)
# -------------------------------------------------------------------

def get_fft_features(gray_image):
    """
    Detect screen pixel grid using FFT with three frequency bands.

    Why three bands?
      Before we used one cutoff point.
      Now we split the FFT into LOW / MID / HIGH bands.
      The MID band is where screen pixel grids typically appear.
      Measuring all three bands gives more information to the classifier.

    We also keep the peakiness measure from before.

    Returns 4 numbers:
      [low_band_fraction, mid_band_fraction, high_band_fraction, peakiness]
    """

    fft_result = np.fft.fft2(gray_image.astype(float))
    fft_shifted = np.fft.fftshift(fft_result)
    magnitude   = np.abs(fft_shifted)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    # Remove DC component (average brightness) — not useful here
    magnitude[cy, cx] = 0

    total_energy = magnitude.sum()
    if total_energy == 0:
        return [0.0, 0.0, 0.0, 0.0]

    # Distance from centre for every pixel in the FFT
    y_pos, x_pos = np.ogrid[:h, :w]
    dist = np.sqrt((y_pos - cy) ** 2 + (x_pos - cx) ** 2)

    # Three frequency bands
    r_max = min(h, w) / 2.0
    low_mask  = dist < r_max * 0.15                              # DC + very low
    mid_mask  = (dist >= r_max * 0.15) & (dist < r_max * 0.45)  # pixel grid zone
    high_mask = dist >= r_max * 0.45                             # noise zone

    low_frac  = magnitude[low_mask].sum()  / total_energy
    mid_frac  = magnitude[mid_mask].sum()  / total_energy
    high_frac = magnitude[high_mask].sum() / total_energy

    # Peakiness: how concentrated is the energy?
    # Screen pixel grid → sharp spike → high max / mean
    mean_mag  = magnitude.mean()
    peakiness = min(magnitude.max() / (mean_mag + 1e-8), 1000.0)

    return [low_frac, mid_frac, high_frac, peakiness]


# -------------------------------------------------------------------
# FEATURE GROUP 2: Colour Features (5 features, same as before)
# -------------------------------------------------------------------

def get_colour_features(bgr_image):
    """
    Measure inter-channel correlation and saturation.

    Screen pixels emit their own RGB light.
    This makes the colour channels more correlated than in real scenes.

    Returns 5 numbers:
      [RG correlation, RB correlation, GB correlation,
       saturation mean, saturation std]
    """

    blue  = bgr_image[:, :, 0].astype(float).flatten()
    green = bgr_image[:, :, 1].astype(float).flatten()
    red   = bgr_image[:, :, 2].astype(float).flatten()

    def safe_corr(a, b):
        val = np.corrcoef(a, b)[0, 1]
        return 0.0 if np.isnan(val) else float(val)

    rg = safe_corr(red, green)
    rb = safe_corr(red, blue)
    gb = safe_corr(green, blue)

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(float)

    return [rg, rb, gb, sat.mean(), sat.std()]


# -------------------------------------------------------------------
# FEATURE GROUP 3: Texture Features (2 features, same as before)
# -------------------------------------------------------------------

def get_texture_features(gray_image):
    """
    Laplacian variance and local noise.

    Returns 2 numbers:
      [laplacian variance, local noise level]
    """

    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
    laplacian_variance = float(laplacian.var())

    blurred    = cv2.blur(gray_image.astype(float), (5, 5))
    difference = gray_image.astype(float) - blurred
    local_noise = float((difference ** 2).mean())

    return [laplacian_variance, local_noise]


# -------------------------------------------------------------------
# FEATURE GROUP 4: Gradient Features (2 new features)
# -------------------------------------------------------------------

def get_gradient_features(gray_image):
    """
    Edge strength measured by Sobel filter.

    Why this helps:
      Screen photos have a different pattern of edges than real photos.
      A real scene has random, natural edges everywhere.
      A screen photo adds an extra layer of edges from the pixel grid itself.
      Measuring gradient mean and spread captures this difference.

    Returns 2 numbers:
      [gradient magnitude mean, gradient magnitude std]
    """

    sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    return [float(gradient_magnitude.mean()), float(gradient_magnitude.std())]


# -------------------------------------------------------------------
# FEATURE GROUP 5: Brightness Features (2 new features)
# -------------------------------------------------------------------

def get_brightness_features(bgr_image):
    """
    Brightness (Value channel in HSV) statistics.

    Why this helps:
      Screens emit their own light and are uniformly backlit.
      This can make screen photos brighter and more uniform than real photos.
      We measure the average brightness and how uniform it is.

    Returns 2 numbers:
      [brightness mean, brightness std]
    """

    hsv        = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(float)

    return [float(brightness.mean()), float(brightness.std())]


# -------------------------------------------------------------------
# FEATURE GROUP 6: Local Texture Features (2 new features)
# -------------------------------------------------------------------

def get_local_texture_features(gray_image):
    """
    Measure how uniform local patches are across the image.

    Why this helps:
      We divide the image into small 16x16 patches.
      We compute the variance (detail level) of each patch.
      We then look at the 10th and 90th percentile of these patch variances.

      Screen photos often have some very flat patches (uniform background)
      alongside sharp patches (text, edges on screen).
      This creates a wider spread between low and high patch variances.

    Returns 2 numbers:
      [10th percentile of patch variances, 90th percentile of patch variances]
    """

    h, w = gray_image.shape
    patch_size = 16
    step       = 8

    variances = []

    for y in range(0, h - patch_size, step):
        for x in range(0, w - patch_size, step):
            patch = gray_image[y : y + patch_size, x : x + patch_size].astype(float)
            variances.append(patch.var())

    if not variances:
        return [0.0, 0.0]

    variances = np.array(variances)

    return [float(np.percentile(variances, 10)),
            float(np.percentile(variances, 90))]


# -------------------------------------------------------------------
# MAIN FUNCTION: Extract all 17 features
# -------------------------------------------------------------------

def extract_all_features(image_path):
    """
    Load one image and extract all 17 features.

    Feature breakdown:
      FFT features:         4  (low/mid/high band energy, peakiness)
      Colour features:      5  (RG/RB/GB correlation, saturation mean/std)
      Texture features:     2  (Laplacian variance, local noise)
      Gradient features:    2  (gradient mean, gradient std)
      Brightness features:  2  (brightness mean, brightness std)
      Local texture:        2  (patch variance p10, patch variance p90)
      Total:               17

    Returns a list of 17 float values.
    """

    img  = load_image(image_path)
    gray = to_grayscale(img)

    fft_feats       = get_fft_features(gray)
    colour_feats    = get_colour_features(img)
    texture_feats   = get_texture_features(gray)
    gradient_feats  = get_gradient_features(gray)
    brightness_feats = get_brightness_features(img)
    local_tex_feats = get_local_texture_features(gray)

    all_features = (fft_feats + colour_feats + texture_feats +
                    gradient_feats + brightness_feats + local_tex_feats)

    return all_features
