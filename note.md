# Spot the Fake Photo — Submission Note

## What I built

A binary image classifier that determines whether an input image is:
- a real photograph, or
- a photograph of a screen.

The model outputs a probability between **0 and 1**, where values close to **0** indicate a real image and values close to **1** indicate a screen recapture.

---

## My Approach

I used a transfer learning approach for feature extraction.

Instead of training a deep neural network from scratch, I used **MobileNetV2**, pretrained on ImageNet, as a feature extractor. Each image is resized and passed through MobileNetV2 to generate a high-dimensional feature vector representing its visual characteristics.

These extracted features are then used to train a **Support Vector Machine (SVM)** with an RBF kernel to classify images into the two categories.

Using a pretrained feature extractor allows the model to learn meaningful image representations even with a relatively small dataset.

---

## Accuracy

The model was evaluated using **5-fold cross-validation**.

**Accuracy:** **86%**

---

## Latency

Average inference time is approximately **40–60 ms per image** on a standard laptop CPU.

---

## Cost per Image

The model runs entirely on-device and does not require any cloud services.

**Estimated cost per image:** Approximately **$0**.

---

## Future Improvements

Given additional time, I would improve the project by:

1. Collecting a larger and more diverse dataset.
2. Performing additional hyperparameter tuning for the SVM.
3. Experimenting with ensemble classifiers.
4. Fine-tuning MobileNetV2 on the collected dataset.
5. Testing the model on more challenging real-world scenarios involving reflections, different lighting conditions, and multiple screen types.