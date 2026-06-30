# Spot the Fake Photo

A machine learning project that detects whether an input image is:
- 📷 A real photograph
- 🖥️ A photograph of a screen

The project uses **MobileNetV2** as a pretrained feature extractor and an **SVM classifier** for prediction.

---

## Project Structure

```
spot_the_fake/
│
├── predict.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
├── note.md
│
├── model/
│   └── model.pkl
│
└── src/
    ├── classifier.py
    ├── deep_features.py
    ├── image_loader.py
    └── ...
```

---

## Requirements

```bash
pip install -r requirements.txt
```

---

## Train the Model

Place your dataset in:

```
data/
    real/
    screen/
```

Then run:

```bash
python train.py
```

This extracts MobileNetV2 features, trains an SVM classifier, and saves the trained model.

---

## Predict

```bash
python predict.py "image.jpg"
```

Output:

- **0** → Real Photo
- **1** → Screen Photo

Example:

```
0.0007
```

means the image is predicted as a **real photo**.

```
0.9999
```

means the image is predicted as a **screen photo**.

---

## Evaluate

```bash
python evaluate.py
```

Displays the overall model accuracy on the dataset.

---

## Model

- Feature Extractor: MobileNetV2 (Pretrained on ImageNet)
- Classifier: Support Vector Machine (RBF Kernel)
- Accuracy: **86%** (5-fold Cross Validation)

---

## Future Improvements

- Larger and more diverse dataset
- Hyperparameter tuning
- Ensemble models
- Additional deep feature extraction methods